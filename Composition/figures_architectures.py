"""
Figures of the architecture comparison in the style of the final example figures: real windows against
windows produced by each trained generator, one window per panel.

    fig_arch_v2_gan_spikes.png              GAN, Spikes
    fig_arch_v2_gan_bias.png                GAN, Bias
    fig_arch_v2_wgan_bias.png               WGAN-GP, Bias
    fig_arch_v2_vae_bias.png                convolutional VAE, Bias (real, reconstructions, samples)
    fig_arch_v2_timegan_bias.png            TimeGAN, Bias
    fig_arch_v2_timevae_bias.png            TimeVAE, Bias
    fig_arch_v2_diffusion_conv_bias.png     diffusion model with a convolutional denoiser, Bias
    fig_arch_v2_diffusion_unet_bias.png     diffusion model with a U-Net denoiser, Bias
    fig_arch_v2_wholewindow_conditional_bias.png
                                            class-conditional diffusion U-Net on whole windows, Bias

No generator is trained here. The weights are those written by the training scripts with their default output
folders and --fault-class set to the class of the figure:
    GAN, WGAN-GP, VAE          Scripts/GAN, Scripts/VAE
    TimeGAN, TimeVAE           exp1_timeseries (see exp1_eval.py)
    convolutional diffusion    Scripts/Diffusion/Diffusion_Model_Bias.pth (Diffusion_ProofOfConcept.py)
    U-Net diffusion            Scripts/Diffusion/DiffusionUNet_Bias.pth (DiffusionUNet_ProofOfConcept.py); the
                               reference figure uses an earlier version of the U-Net (kernel 5, two residual blocks
                               without attention in the bottleneck, 1000-step schedule), which is recognized from
                               the checkpoint and rebuilt below
    whole-window conditional   ConditionalDiffusionUNet_NASA.pth in the root folder, sampled as in
                               Scripts/Diffusion/EvaluateComparisonModels.py (DDIM, 50 steps, guidance 2)

Generated windows are cached in arch_figs/samples_<name>.npz and the figures are written to figs/final under
the names above.

Usage: python figures_architectures.py [sample|plot|all]
"""
import importlib.util
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(REPO_ROOT, "Scripts")
CACHE = os.path.join(HERE, "arch_figs")
OUT = os.path.join(HERE, "figs", "final")
sys.path.insert(0, os.path.join(SCRIPTS, "Utils"))

import common_utils as cu

REAL_COL, GEN_COL = "#2c3e50", "#c0392b"
ROWS, PER_GROUP = 3, 2
N_SAMPLES = 12
LENGTH, GAN_LATENT, VAE_LATENT = 250, 32, 16


def load_module(name, path):
    """Import a script by path under a unique module name, since several scripts define a class called Generator."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_weights(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


# ------------------------------------------------------------------------------------------------ sampling

def ddpm(model, n, timesteps, device, posterior_sigma):
    """Ancestral DDPM sampling as in the original scripts; returns windows rescaled to [0, 1]."""
    beta = torch.linspace(0.0001, 0.02, timesteps, device=device)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    x = torch.randn((n, 1, LENGTH), device=device)
    with torch.no_grad():
        for t in reversed(range(timesteps)):
            eps = model(x, torch.full((n,), t, dtype=torch.long, device=device))
            mean = (x - (beta[t] / torch.sqrt(1 - alpha_bar[t])) * eps) / torch.sqrt(alpha[t])
            if t == 0:
                x = mean
            elif posterior_sigma:
                x = mean + torch.sqrt(beta[t] * (1 - alpha_bar[t - 1]) / (1 - alpha_bar[t])) * torch.randn_like(x)
            else:
                x = mean + torch.sqrt(beta[t]) * torch.randn_like(x)
    return ((x[:, 0].cpu().numpy() + 1.0) / 2.0).clip(0, 1)


def early_unet(du):
    """U-Net of the earlier version of DiffusionUNet_ProofOfConcept.py: kernel 5 and a bottleneck of two residual
    blocks without self-attention; the remaining layers are those of the current UNet1D."""

    class EarlyUNet1D(du.UNet1D):
        def __init__(self):
            super().__init__(in_channels=1, base_ch=64)
            block = du.ResidualBlock1D
            for stage in list(self.encoders) + list(self.decoders):
                for i, b in enumerate(stage):
                    stage[i] = block(b.conv1.in_channels, b.conv1.out_channels, 128, kernel_size=5)
            ch = self.bottleneck[0].conv1.in_channels
            self.bottleneck = nn.ModuleList([block(ch, ch, 128, kernel_size=5), block(ch, ch, 128, kernel_size=5)])

        def forward(self, x, t):
            t_emb = self.time_embed(t)
            factor = 2 ** len(self.encoders)
            length = x.shape[-1]
            pad = (factor - length % factor) % factor
            if pad:
                x = nn.functional.pad(x, (0, pad))
            skips = []
            for (r1, r2), down in zip(self.encoders, self.downsamples):
                x = r2(r1(x, t_emb), t_emb)
                skips.append(x)
                x = down(x)
            x = self.bottleneck[1](self.bottleneck[0](x, t_emb), t_emb)
            for up, (r1, r2) in zip(self.upsamples, self.decoders):
                x = up(x)
                skip = skips.pop()
                if x.shape[-1] != skip.shape[-1]:
                    x = nn.functional.pad(x, (0, skip.shape[-1] - x.shape[-1]))
                x = r2(r1(torch.cat([x, skip], dim=1), t_emb), t_emb)
            x = self.out_conv(x)
            return x[..., :length] if pad else x

    return EarlyUNet1D()


def unet(du, path, device):
    """U-Net denoiser and its number of diffusion steps: the current UNet1D (500 steps) or, for a checkpoint
    without self-attention in the bottleneck, the earlier version (1000 steps)."""
    state = torch.load(path, map_location=device, weights_only=True)
    current = du.UNet1D(in_channels=1, base_ch=64)
    model, timesteps = (current, 500) if state.keys() == current.state_dict().keys() else (early_unet(du), 1000)
    model.load_state_dict(state)
    return model.to(device).eval(), timesteps


def sample_all(seed=0):
    device = cu.get_device(False)
    os.makedirs(CACHE, exist_ok=True)
    gan = load_module("gan_poc", os.path.join(SCRIPTS, "GAN", "GAN_ProofOfConcept.py"))
    wgan = load_module("wgan_poc", os.path.join(SCRIPTS, "GAN", "WGAN_ProofOfConcept.py"))
    vae = load_module("vae_poc", os.path.join(SCRIPTS, "VAE", "VAE_ProofOfConcept.py"))
    tgan = load_module("timegan_poc", os.path.join(SCRIPTS, "GAN", "TimeGAN_ProofOfConcept.py"))
    tvae = load_module("timevae_poc", os.path.join(SCRIPTS, "VAE", "TimeVAE_ProofOfConcept.py"))
    dconv = load_module("diff_poc", os.path.join(SCRIPTS, "Diffusion", "Diffusion_ProofOfConcept.py"))
    dunet = load_module("diffunet_poc", os.path.join(SCRIPTS, "Diffusion", "DiffusionUNet_ProofOfConcept.py"))
    ts = os.path.join(HERE, "exp1_timeseries")

    def save(name, **arrays):
        np.savez(os.path.join(CACHE, f"samples_{name}.npz"), **arrays)
        print(name, {k: v.shape for k, v in arrays.items()}, flush=True)

    with torch.no_grad():
        for cname in ("Spikes", "Bias"):
            torch.manual_seed(seed)
            g = load_weights(gan.Generator(latent_dim=GAN_LATENT, seq_length=LENGTH),
                             os.path.join(SCRIPTS, "GAN", f"GAN_Generator_{cname}.pth"), device)
            save(f"gan_{cname.lower()}", gen=g(torch.randn(N_SAMPLES, GAN_LATENT, device=device)).cpu().numpy())

        torch.manual_seed(seed)
        w = load_weights(wgan.Generator(latent_dim=GAN_LATENT, seq_length=LENGTH),
                         os.path.join(SCRIPTS, "GAN", "WGAN_Generator_Bias.pth"), device)
        save("wgan_bias", gen=w(torch.randn(N_SAMPLES, GAN_LATENT, device=device)).cpu().numpy())

        # The reconstructions use the posterior mean of the same real windows that are displayed.
        torch.manual_seed(seed)
        v = load_weights(vae.ConvVAE(seq_length=LENGTH, latent_dim=VAE_LATENT),
                         os.path.join(SCRIPTS, "VAE", "VAE_Model_Bias.pth"), device)
        real = cu.load_fault_windows("NASA", "Bias", None)
        ri = real_pick(real)
        mu, _ = v.encode(torch.tensor(real[ri], dtype=torch.float32, device=device))
        save("vae_bias", gen=v.decode(torch.randn(N_SAMPLES, VAE_LATENT, device=device)).cpu().numpy(),
             recon=v.decode(mu).cpu().numpy(), real_idx=ri)

        torch.manual_seed(seed)
        tg = load_weights(tgan.TimeGAN(feature_dim=1, hidden_dim=24, num_layers=3),
                          os.path.join(ts, "TimeGAN_Model_Bias.pth"), device)
        z = torch.rand(N_SAMPLES, LENGTH, tg.z_dim, device=device)
        save("timegan_bias", gen=tg.recovery(tg.supervisor(tg.generator(z))).squeeze(-1).cpu().numpy().clip(0, 1))

        torch.manual_seed(seed)
        tv = load_weights(tvae.TimeVAE(seq_length=LENGTH, latent_dim=16, decoder_type="interpretable",
                                       trend_poly=2, num_seasons=10), os.path.join(ts, "TimeVAE_Model_Bias.pth"), device)
        save("timevae_bias", gen=tv.decode(torch.randn(N_SAMPLES, 16, device=device)).cpu().numpy())

    torch.manual_seed(seed)
    dc = load_weights(dconv.DenoisingNet(), os.path.join(SCRIPTS, "Diffusion", "Diffusion_Model_Bias.pth"), device)
    save("diffusion_conv_bias", gen=ddpm(dc, N_SAMPLES, 100, device, posterior_sigma=False))

    torch.manual_seed(seed)
    du, steps = unet(dunet, os.path.join(SCRIPTS, "Diffusion", "DiffusionUNet_Bias.pth"), device)
    save("diffusion_unet_bias", gen=ddpm(du, N_SAMPLES, steps, device, posterior_sigma=True))

    # Whole-window class-conditional model, with the sampler and settings of EvaluateComparisonModels.py.
    ecm = load_module("ecm", os.path.join(SCRIPTS, "Diffusion", "EvaluateComparisonModels.py"))
    cond = ecm.Diffusion(os.path.join(REPO_ROOT, "ConditionalDiffusionUNet_NASA.pth"),
                         device, timesteps=500, ddim_steps=50, guidance=2.0)
    save("wholewindow_conditional_bias", gen=cond.sampler("Bias")(N_SAMPLES, seed))


# -------------------------------------------------------------------------------------------------- figures

FIGS = {  # name: (title, class)
    "gan_spikes": ("GAN", "Spikes"),
    "gan_bias": ("GAN", "Bias"),
    "wgan_bias": ("WGAN-GP", "Bias"),
    "vae_bias": ("Convolutional VAE", "Bias"),
    "timegan_bias": ("TimeGAN", "Bias"),
    "timevae_bias": ("TimeVAE", "Bias"),
    "diffusion_conv_bias": ("Diffusion, convolutional denoiser", "Bias"),
    "diffusion_unet_bias": ("Diffusion, U-Net denoiser", "Bias"),
    "wholewindow_conditional_bias": ("Class-conditional diffusion U-Net, whole windows", "Bias"),
}


def real_pick(real, seed=3):
    """Displayed real windows; flat windows (range below 0.05) are left out of the display only."""
    rng = np.random.default_rng(seed)
    return rng.choice(np.flatnonzero(np.ptp(real, axis=1) > 0.05), ROWS * PER_GROUP, replace=False)


def fig_arch(name):
    title, cname = FIGS[name]
    d = np.load(os.path.join(CACHE, f"samples_{name}.npz"))
    real = cu.load_fault_windows("NASA", cname, None)
    ri = d["real_idx"] if "real_idx" in d else real_pick(real)
    groups = [("Real", real[ri], REAL_COL)]
    if "recon" in d:
        groups.append(("Reconstruction of the real windows", d["recon"], GEN_COL))
    groups.append(("Generated", d["gen"][:ROWS * PER_GROUP], GEN_COL))

    shown = np.concatenate([g[1].ravel() for g in groups])
    lo, hi = min(-0.05, shown.min() - 0.05), max(1.05, shown.max() + 0.05)
    fig = plt.figure(figsize=(5.2 * len(groups), 4.6))
    subs = fig.subfigures(1, len(groups), wspace=0.04)
    for sub, (label, x, col) in zip(subs, groups):
        axes = sub.subplots(ROWS, PER_GROUP, sharex=True, sharey=True)
        for k, ax in enumerate(axes.ravel()):
            ax.plot(x[k], lw=0.9, color=col)
            ax.set_ylim(lo, hi)
            ax.set_xlim(0, LENGTH - 1)
            ax.tick_params(labelsize=7)
        for ax in axes[-1]:
            ax.set_xlabel("sample", fontsize=8)
        sub.suptitle(label, fontsize=11)
    fig.suptitle(f"{title}, {cname.replace('_', ' ')}", fontsize=13, y=1.06)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"arch_v2_{name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "sample"):
        sample_all()
    if what in ("all", "plot"):
        # The original training scripts change the global rcParams on import.
        matplotlib.rcdefaults()
        for n in FIGS:
            print("written", fig_arch(n), flush=True)
