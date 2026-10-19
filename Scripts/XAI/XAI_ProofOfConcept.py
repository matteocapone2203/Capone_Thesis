"""
Explainability (XAI) toolkit for the fault-telemetry generative models in
this project. Two complementary, dependency-light techniques are provided,
using plain PyTorch autograd only:

1. Discriminator/Critic saliency (GAN, WGAN): Gradient x Input saliency
   showing which time steps of a window most influenced an adversarially
   trained discriminator's or critic's real-vs-fake decision. This answers
   "what does the discriminator think looks fake here?" and is a direct,
   literature-standard (Simonyan et al. 2014) explanation technique for
   adversarially trained models.

2. Diffusion U-Net attention visualization: the trained U-Net's bottleneck
   self-attention block already computes a full attention matrix at every
   denoising step; this captures it at a representative mid-range time step
   and plots it as a heatmap, showing which time steps the model related to
   each other while denoising. A drifting-type fault is expected to show
   attention spread broadly across the sequence (a global trend), while a
   spike-type fault should show sharp, localized attention around the
   spike location.

An interpretable-decoder VAE variant elsewhere in this project provides a
third, architecture-native form of explainability (an explicit
trend/seasonality/level decomposition of each generated window) and is
intentionally not duplicated here.

Given a trained model's saved weights, this script loads the corresponding
real fault-telemetry windows, runs the chosen explainability technique, and
saves the resulting plot to the resolved output directory. Run
`python XAI_ProofOfConcept.py --help` for the full list of command-line
options.
"""
import os
import sys
import argparse

import torch
import numpy as np
import matplotlib.pyplot as plt

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir, "Utils")))
import common_utils as cu


def saliency_discriminator(model_type, dataset, fault_class, dataset_root, weights_path,
                            device, out_dir, n_samples=5):
    """
    Compute and plot Gradient x Input saliency for a trained GAN
    discriminator or WGAN critic: the gradient of the network's output with
    respect to its input, scaled by the input itself, highlights which time
    steps of a real window most influenced the real-vs-fake decision.
    """
    data = cu.load_fault_windows(dataset, fault_class, dataset_root)
    seq_length = data.shape[1]

    # Select and instantiate the matching discriminator/critic architecture
    # for the requested model type.
    if model_type == "gan":
        from GAN_ProofOfConcept import Discriminator
        net = Discriminator(seq_length=seq_length)
        title = "GAN Discriminator"
    elif model_type == "wgan":
        from WGAN_ProofOfConcept import Critic
        net = Critic(seq_length=seq_length)
        title = "WGAN-GP Critic"
    else:
        raise ValueError(f"Unknown model_type '{model_type}' for saliency (expected 'gan' or 'wgan').")

    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Weights file not found: {weights_path}\n"
            f"-> Train {title.split()[0]}_ProofOfConcept.py first for dataset={dataset}, "
            f"fault_class={fault_class} (it now also saves the discriminator/critic weights "
            f"alongside the generator)."
        )
    # Weights are stored as a plain state dict; the network is rebuilt above
    # with the sequence length of the loaded windows, so shapes must agree.
    state_dict = torch.load(weights_path, map_location=device)
    net.load_state_dict(state_dict)
    net.to(device).eval()

    # Run a handful of real windows through the network with gradient
    # tracking enabled on the input itself, then backpropagate the summed
    # output to obtain d(output)/d(input) for each time step.
    n_samples = min(n_samples, len(data))
    x = torch.tensor(data[:n_samples], dtype=torch.float32, device=device, requires_grad=True)
    out = net(x)
    out.sum().backward()
    saliency = (x.grad * x).detach().cpu().numpy()  # Gradient x Input
    x_np = x.detach().cpu().numpy()

    # Plot each sampled window with its saliency overlaid on a secondary axis.
    fig, axes = plt.subplots(n_samples, 1, figsize=(10, 2.5 * n_samples), squeeze=False)
    for i in range(n_samples):
        ax = axes[i, 0]
        ax2 = ax.twinx()
        ax.plot(x_np[i], color="black", linewidth=1.5)
        ax2.fill_between(np.arange(seq_length), saliency[i], color="crimson", alpha=0.4)
        ax.set_ylabel("Value", color="black")
        ax2.set_ylabel("Saliency (grad x input)", color="crimson")
        ax.set_title(f"{title} saliency — real '{fault_class}' window #{i}")
        ax.grid(True)
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"XAI_Saliency_{model_type.upper()}_{fault_class}.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[saliency_discriminator] Saved to {out_path}")
    return out_path


def attention_diffusion_unet(dataset, fault_class, dataset_root, weights_path, device, out_dir,
                              timesteps=500, n_show=3):
    """
    Run a reverse-diffusion generation pass with a trained 1D U-Net
    denoiser and plot the bottleneck self-attention map captured at a
    representative mid-range denoising step, showing which time steps the
    model related to each other while denoising.
    """
    from DiffusionUNet_ProofOfConcept import UNet1D

    data = cu.load_fault_windows(dataset, fault_class, dataset_root)
    seq_length = data.shape[1]

    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Weights file not found: {weights_path}\n"
            f"-> Train DiffusionUNet_ProofOfConcept.py first for dataset={dataset}, fault_class={fault_class}."
        )

    # Architecture hyperparameters must match those used to train the saved weights.
    net = UNet1D(in_channels=1, base_ch=64, ch_mults=(1, 2, 4))
    net.load_state_dict(torch.load(weights_path, map_location=device))
    net.to(device).eval()

    # Same fixed noise schedule used during training.
    T = timesteps
    beta = torch.linspace(0.0001, 0.02, T, device=device)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    mid_step = T // 2
    attn = None

    # Run the full reverse-diffusion process starting from Gaussian noise,
    # capturing the bottleneck attention map only at the chosen mid-range
    # step (attention weights change across steps, so a single
    # representative step is used for the visualization).
    with torch.no_grad():
        x = torch.randn((n_show, 1, seq_length), device=device)
        for t_step in reversed(range(T)):
            t_tensor = torch.full((n_show,), t_step, dtype=torch.long, device=device)
            predicted_noise = net(x, t_tensor)
            if t_step == mid_step:
                attn = net.attention_block.last_attn_weights  # (n_show, L', L') at bottleneck resolution
            alpha_t, alpha_bar_t, beta_t = alpha[t_step], alpha_bar[t_step], beta[t_step]
            # Ancestral DDPM update: posterior mean from the predicted noise,
            # plus fresh Gaussian noise at every step except the last.
            mean = (1 / torch.sqrt(alpha_t)) * (x - (beta_t / torch.sqrt(1 - alpha_bar_t)) * predicted_noise)
            x = mean + torch.sqrt(beta_t) * torch.randn_like(x) if t_step > 0 else mean

    if attn is None:
        raise RuntimeError("Attention weights were not captured — the model may not contain an Attention1D bottleneck.")
    attn_np = attn.cpu().numpy()

    # Plot one attention heatmap per sample.
    fig, axes = plt.subplots(1, n_show, figsize=(5 * n_show, 4.5))
    if n_show == 1:
        axes = [axes]
    for i in range(n_show):
        im = axes[i].imshow(attn_np[i], cmap="viridis", aspect="auto")
        axes[i].set_title(f"Bottleneck attention (t={mid_step}) — sample #{i}")
        axes[i].set_xlabel("Key position (downsampled)")
        axes[i].set_ylabel("Query position (downsampled)")
        plt.colorbar(im, ax=axes[i], fraction=0.046)
    plt.suptitle(f"DiffusionUNet Self-Attention — '{fault_class}'")
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"XAI_Attention_DiffusionUNet_{fault_class}.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[attention_diffusion_unet] Saved to {out_path}")
    return out_path


def main():
    """Parse the options and run the selected explainability technique (discriminator/critic saliency or diffusion U-Net attention) on a trained model."""
    # Build the CLI parser (kept separate from the shared common_utils
    # parser since this script's options revolve around selecting a
    # trained model and an explainability method rather than training).
    parser = argparse.ArgumentParser(description="Explainability (XAI) toolkit for the generative fault models.")
    parser.add_argument("--method", type=str, required=True, choices=["saliency", "attention"],
                         help="'saliency' = GAN/WGAN discriminator gradient saliency; "
                              "'attention' = DiffusionUNet bottleneck attention map.")
    parser.add_argument("--model", type=str, default="gan", choices=["gan", "wgan"],
                         help="Only used with --method saliency.")
    parser.add_argument("--dataset", type=str, default="NASA", choices=["NASA", "ESA"])
    parser.add_argument("--fault-class", type=str, default="Spikes")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--weights", type=str, default=None,
                         help="Path to the .pth weights file. Defaults to the standard filename "
                              "produced by the matching training script in --out-dir.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    cu.set_seed(args.seed)
    device = cu.get_device(args.cpu)
    out_dir = cu.resolve_out_dir(args, __file__)
    print(f"Using device: {device}")

    # Dispatch to the selected explainability technique, resolving the
    # weights path to the standard filename produced by the matching
    # training script unless an explicit path was given.
    if args.method == "saliency":
        prefix = "GAN" if args.model == "gan" else "WGAN"
        role = "Discriminator" if args.model == "gan" else "Critic"
        weights_path = args.weights or os.path.join(out_dir, f"{prefix}_{role}_{args.fault_class}.pth")
        saliency_discriminator(args.model, args.dataset, args.fault_class, args.dataset_root,
                                weights_path, device, out_dir)
    else:
        weights_path = args.weights or os.path.join(out_dir, f"DiffusionUNet_{args.fault_class}.pth")
        attention_diffusion_unet(args.dataset, args.fault_class, args.dataset_root, weights_path,
                                  device, out_dir)


if __name__ == "__main__":
    # Convert expected setup/runtime errors into a clean error message and
    # non-zero exit code instead of a full traceback.
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[XAI_ProofOfConcept] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
