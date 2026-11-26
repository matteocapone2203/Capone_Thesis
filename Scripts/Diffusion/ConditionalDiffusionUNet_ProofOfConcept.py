"""
Class-conditional 1D U-Net DDPM: a single generative model that learns ALL
fault classes of a dataset at once (e.g. Bias/Drifting/Erratic_Behavior/
Spikes for NASA, or Anomalies/Comm_Gaps/Rare_Events for ESA) instead of
training one separate model per class.

Pooling every class into a single conditioned model lets related fault
types share statistical structure, which particularly benefits the
smallest classes, and avoids assuming any one dataset's specific fault
taxonomy: the model simply conditions on whichever label folders are
present for the chosen dataset, rather than hardcoding a fixed set of
fault-mechanism categories.

Architecture: reuses the same U-Net building blocks (residual blocks,
attention bottleneck, sinusoidal time embeddings, an EMA shadow model) as
the unconditional 1D U-Net diffusion model, via a `ConditionalUNet1D`
subclass, adding:
  - a learned class-embedding table summed into the sinusoidal time
    embedding (the standard conditional-diffusion pattern), so every
    residual block's time-conditioning also carries fault-class identity;
  - classifier-free guidance (CFG): the class label is randomly replaced by
    a learned "null" embedding during training (--cfg-dropout), so one
    model learns both a conditional and an unconditional denoiser; at
    generation time the two predictions are blended with --guidance-scale
    to trade off realism vs. diversity;
  - class-balanced resampling of the pooled dataset each epoch, so a
    minority class is not drowned out by a majority one within the single
    shared training run;
  - an optional DDIM sampler (--sampler ddim, default) that reuses the same
    trained noise-predictor to generate in --ddim-steps steps (default 50)
    instead of the full DDPM reverse chain, trading a small amount of
    sample fidelity for substantially lower generation latency.

The script loads and pools real fault-telemetry windows across the selected
classes of a dataset, trains the conditional U-Net denoiser with CFG
dropout, then generates per-class synthetic windows with the trained model.
For each class it saves a real-vs-synthetic comparison plot, a JSON file of
standardized evaluation metrics, and a per-class .mat file of the raw
synthetic windows; it also saves a combined multi-class overview plot, a
single .mat file containing all classes with their integer labels, and the
trained model weights, all under the resolved output directory. Run
`python ConditionalDiffusionUNet_ProofOfConcept.py --help` for the full
list of command-line options.
"""
import os
import sys
import math
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir, "Utils")))
import common_utils as cu
from DiffusionUNet_ProofOfConcept import (
    ResidualBlock1D, SinusoidalPositionEmbeddings, Attention1D, EMA, UNet1D,
)

plt.rcParams.update({
    'font.size': 14, 'axes.labelsize': 16, 'axes.titlesize': 18,
    'axes.linewidth': 2, 'lines.linewidth': 2
})


class ConditionalUNet1D(UNet1D):
    """
    UNet1D with class conditioning added: structurally identical to UNet1D
    (same encoder/bottleneck/decoder, same dynamic length-padding logic);
    only the embedding fed into every residual block changes, from
    time-only to time + class. The `num_classes` real classes occupy
    indices [0, num_classes) of `class_embed`; index `num_classes` is the
    learned "null" embedding used for unconditional denoising, both during
    CFG-dropout training and for the unconditional branch of
    classifier-free guidance at sampling time.
    """
    def __init__(self, num_classes, in_channels=1, base_ch=64, ch_mults=(1, 2, 4), time_dim=128):
        """Build the U-Net with a class embedding and an extra null class for guidance."""
        super().__init__(in_channels=in_channels, base_ch=base_ch, ch_mults=ch_mults, time_dim=time_dim)
        self.num_classes = num_classes
        self.null_class_idx = num_classes
        # One extra row, beyond the real classes, holds the null embedding.
        self.class_embed = nn.Embedding(num_classes + 1, time_dim)

    def forward(self, x, t, y):
        """Predict the noise contained in `x` at diffusion step `t` for the class labels `y` (the null index selects unconditional denoising)."""
        # Combine the time-step and class embeddings into a single
        # conditioning vector fed to every residual block.
        t_emb = self.time_embed(t) + self.class_embed(y)

        # Pad the length to a multiple of 2**depth so every stage halves it exactly.
        depth = len(self.encoders)
        factor = 2 ** depth
        orig_len = x.shape[-1]
        pad_len = (factor - orig_len % factor) % factor
        if pad_len > 0:
            x = nn.functional.pad(x, (0, pad_len))

        # Encoder: two residual blocks per stage, keeping the output as a skip connection.
        skips = []
        for (res1, res2), down in zip(self.encoders, self.downsamples):
            x = res1(x, t_emb)
            x = res2(x, t_emb)
            skips.append(x)
            x = down(x)

        # Bottleneck: residual block, self-attention, residual block.
        x = self.bottleneck[0](x, t_emb)
        x = self.bottleneck[1](x)
        x = self.bottleneck[2](x, t_emb)

        # Decoder: upsample, concatenate the matching skip, apply two residual blocks.
        for up, (res1, res2) in zip(self.upsamples, self.decoders):
            x = up(x)
            skip = skips.pop()
            if x.shape[-1] != skip.shape[-1]:
                x = nn.functional.pad(x, (0, skip.shape[-1] - x.shape[-1]))
            x = torch.cat([x, skip], dim=1)
            x = res1(x, t_emb)
            x = res2(x, t_emb)

        x = self.out_conv(x)
        if pad_len > 0:
            x = x[..., :orig_len]
        return x


def predict_eps_cfg(model, x, t, y, null_idx, guidance_scale):
    """Classifier-free-guidance blend of the conditional and unconditional noise predictions: eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond). guidance_scale=1.0 reduces to the plain conditional prediction, skipping the extra unconditional forward pass."""
    if guidance_scale == 1.0:
        return model(x, t, y)
    y_null = torch.full_like(y, null_idx)
    eps_cond = model(x, t, y)
    eps_uncond = model(x, t, y_null)
    return eps_uncond + guidance_scale * (eps_cond - eps_uncond)


@torch.no_grad()
def sample_ddpm(model, n_samples, seq_length, y, alpha, alpha_bar, beta, T,
                 null_idx, guidance_scale, device, n_channels=1):
    """Generate class-conditioned samples by running the full DDPM reverse process (T steps, one full denoising step per diffusion time step) with classifier-free guidance."""
    x = torch.randn((n_samples, n_channels, seq_length), device=device)
    for t_step in reversed(range(T)):
        t_tensor = torch.full((n_samples,), t_step, dtype=torch.long, device=device)
        eps = predict_eps_cfg(model, x, t_tensor, y, null_idx, guidance_scale)
        alpha_t, alpha_bar_t, beta_t = alpha[t_step], alpha_bar[t_step], beta[t_step]
        # Posterior mean of x_{t-1} given x_t and the predicted noise.
        mean = (1 / torch.sqrt(alpha_t)) * (x - (beta_t / torch.sqrt(1 - alpha_bar_t)) * eps)
        # No noise is injected at the last step.
        if t_step > 0:
            alpha_bar_prev = alpha_bar[t_step - 1]
            sigma = torch.sqrt(beta_t * (1 - alpha_bar_prev) / (1 - alpha_bar_t))
            x = mean + sigma * torch.randn_like(x)
        else:
            x = mean
    return x


@torch.no_grad()
def sample_ddim(model, n_samples, seq_length, y, alpha_bar, T, ddim_steps,
                 null_idx, guidance_scale, device, n_channels=1):
    """
    Deterministic (eta=0) DDIM sampler: reuses the same trained
    noise-predictor as the DDPM sampler but only visits a subsampled subset
    of `ddim_steps` diffusion time steps, estimating the clean sample at
    each visited step and jumping directly to the next one, so far fewer
    forward passes are needed to generate a sample.
    """
    # Evenly spaced subset of the training time steps (duplicates removed after rounding).
    step_indices = torch.linspace(0, T - 1, ddim_steps, device=device).round().long()
    step_indices = torch.unique(step_indices, sorted=True)
    x = torch.randn((n_samples, n_channels, seq_length), device=device)
    for i in reversed(range(len(step_indices))):
        t_step = int(step_indices[i].item())
        t_tensor = torch.full((n_samples,), t_step, dtype=torch.long, device=device)
        eps = predict_eps_cfg(model, x, t_tensor, y, null_idx, guidance_scale)
        a_bar_t = alpha_bar[t_step]
        # Estimate of the clean sample, clamped to the valid data range.
        pred_x0 = (x - torch.sqrt(1 - a_bar_t) * eps) / torch.sqrt(a_bar_t)
        pred_x0 = pred_x0.clamp(-1.0, 1.0)
        # Cumulative signal level at the next visited step (1 after the last step).
        if i > 0:
            t_prev = int(step_indices[i - 1].item())
            a_bar_prev = alpha_bar[t_prev]
        else:
            a_bar_prev = torch.tensor(1.0, device=device)
        x =torch.sqrt(a_bar_prev) * pred_x0 + torch.sqrt(1 - a_bar_prev) * eps
    return x


def build_arg_parser():
    """Build the CLI parser for this script (kept separate from the shared common_utils parser since this script pools multiple classes rather than training on a single fault class)."""
    p = argparse.ArgumentParser(
        description="Class-conditional 1D U-Net DDPM: one robust model for every fault "
                    "class of a dataset, instead of one model per class.")
    p.add_argument("--dataset", type=str, default="NASA", choices=["NASA", "ESA"])
    p.add_argument("--classes", type=str, default=None,
                    help="Comma-separated list of class folders to pool and condition on. "
                         "Default: NASA uses every class folder present; ESA uses "
                         "Anomalies,Comm_Gaps,Rare_Events (excludes Nominal -- see "
                         "--include-nominal).")
    p.add_argument("--include-nominal", action="store_true",
                    help="ESA only: also include the (very large, non-fault) Nominal class.")
    p.add_argument("--dataset-root", type=str, default=None)
    p.add_argument("--epochs", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    p.add_argument("--n-synth", type=int, default=10, help="Synthetic windows to generate PER CLASS.")
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--augment-threshold", type=int, default=500)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--timesteps", type=int, default=500, help="Diffusion steps T used for training/DDPM sampling.")
    p.add_argument("--base-ch", type=int, default=64)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--cfg-dropout", type=float, default=0.1,
                    help="Probability of training a batch unconditionally (classifier-free guidance).")
    p.add_argument("--guidance-scale", type=float, default=2.0,
                    help="CFG blend weight at generation time (1.0 = no guidance).")
    p.add_argument("--sampler", type=str, default="ddim", choices=["ddim", "ddpm"])
    p.add_argument("--ddim-steps", type=int, default=50)
    return p


def main():
    """Pool the classes of the chosen dataset, train the conditional U-Net and generate, evaluate and save the synthetic windows of every class."""
    args = build_arg_parser().parse_args()

    cu.set_seed(args.seed)
    device = cu.get_device(args.cpu)
    out_dir = cu.resolve_out_dir(args, __file__)
    print(f"Using device: {device}")

    if args.classes is not None:
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    elif args.dataset.upper() == "ESA" and not args.include_nominal:
        classes = ["Anomalies", "Comm_Gaps", "Rare_Events"]
        print("[main] ESA: excluding 'Nominal' by default (not a fault; ~35x larger than "
              "the other classes combined). Pass --include-nominal to add it back.")
    else:
        classes = None  # auto-discover every class folder present

    data, labels, class_names = cu.load_all_classes(
        args.dataset, classes=classes, root=args.dataset_root,
        augment_threshold=args.augment_threshold, seed=args.seed,
    )
    num_samples, seq_length = data.shape
    num_classes = len(class_names)
    data_3d = data[:, np.newaxis, :]
    labels_t = torch.tensor(labels, dtype=torch.long)

    tensor_data = cu.prepare_tensor_data(data_3d, device, transform=lambda t: t * 2.0 - 1.0)
    # labels_t stays CPU-resident (tiny) and is moved to `device` per-batch,
    # the same pattern used for the (potentially CPU-resident) data tensor.

    # Class-balanced per-epoch resampling: minority classes get the same
    # expected exposure per epoch as majority ones, on top of the
    # scarce-class augmentation already applied per-class while loading.
    class_counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float()
    sample_weights = (1.0 / class_counts[torch.tensor(labels)]).double()

    # Precompute the fixed forward-process noise schedule: beta is the
    # per-step noise variance, alpha_bar is the cumulative product of
    # (1 - beta), used to directly sample x_t from x_0 at any step.
    T = args.timesteps
    beta = torch.linspace(0.0001, 0.02, T, device=device)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)

    model = ConditionalUNet1D(num_classes=num_classes, base_ch=args.base_ch).to(device)
    ema = EMA(model, decay=args.ema_decay)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * math.ceil(num_samples / args.batch_size)
    )

    use_amp = cu.amp_enabled(device, args.amp)
    scaler = cu.make_grad_scaler(use_amp)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,} | Classes ({num_classes}): {class_names}")
    print(f"Mixed precision (AMP): {'ON' if use_amp else 'OFF'} | CFG dropout: {args.cfg_dropout}")

    print(f"\nStarting Conditional Diffusion U-Net training on {num_samples} windows "
          f"across {num_classes} classes...\n")

    # Epoch loop: each epoch draws a class-balanced resampling of the pooled
    # dataset and iterates over mini-batches, accumulating the total loss as
    # a GPU-resident tensor and converting to a Python scalar only when
    # printed, to avoid a per-batch blocking synchronization.
    for epoch in range(args.epochs):
        model.train()
        indices = torch.multinomial(sample_weights, num_samples, replacement=True)
        epoch_loss = torch.zeros((), device=device)
        num_batches = 0

        for i in range(0, num_samples, args.batch_size):
            batch_idx = indices[i:i + args.batch_size]
            x_0 = cu.to_device(tensor_data[batch_idx], device)
            y = cu.to_device(labels_t[batch_idx], device)
            b_size = x_0.size(0)

            # Classifier-free-guidance dropout: replace the label with the
            # learned "null" class for a random subset of the batch.
            drop_mask = torch.rand(b_size, device=device) < args.cfg_dropout
            y_input = y.clone()
            y_input[drop_mask] = model.null_class_idx

            # Sample a random diffusion step per example and the noise added
            # at that step, then build the noisy input x_t in closed form
            # (the standard DDPM forward-process shortcut).
            t = torch.randint(0, T, (b_size,), device=device)
            noise = torch.randn_like(x_0)
            a_bar_t = alpha_bar[t].view(-1, 1, 1)
            x_t = torch.sqrt(a_bar_t) * x_0 + torch.sqrt(1 - a_bar_t) * noise

            optimizer.zero_grad(set_to_none=True)
            with cu.autocast_ctx(device, use_amp):
                predicted_noise = model(x_t, t, y_input)
                loss = nn.functional.mse_loss(predicted_noise, noise)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

            epoch_loss += loss.detach()
            num_batches += 1

        # Periodically report the average per-batch loss and current
        # learning rate for the epoch; this is the only point where
        # .item() is called.
        if (epoch + 1) % 100 == 0 or epoch == 0:
            avg_loss = (epoch_loss / max(num_batches, 1)).item()
            lr_now = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch+1}/{args.epochs}] | Loss: {avg_loss:.6f} | LR: {lr_now:.2e}")

    print("\nConditional Diffusion U-Net training completed!\n")

    # Per-class generation and evaluation: for each fault class, sample
    # synthetic windows conditioned on that class (with the configured
    # sampler and guidance scale), then compare against the real windows of
    # that class and save per-class outputs.
    ema.shadow.eval()
    all_synth, all_synth_labels = [], []

    for cls_idx, cls_name in enumerate(class_names):
        y = torch.full((args.n_synth,), cls_idx, dtype=torch.long, device=device)
        if args.sampler == "ddim":
            x = sample_ddim(ema.shadow, args.n_synth, seq_length, y, alpha_bar, T,
                             args.ddim_steps, model.null_class_idx, args.guidance_scale, device)
        else:
            x = sample_ddpm(ema.shadow, args.n_synth, seq_length, y, alpha, alpha_bar, beta, T,
                             model.null_class_idx, args.guidance_scale, device)
        synthetic_waves_3d = ((x.cpu().numpy() + 1.0) / 2.0).clip(0, 1)
        synthetic_waves = synthetic_waves_3d[:, 0, :]
        all_synth.append(synthetic_waves)
        all_synth_labels.append(np.full(args.n_synth, cls_idx, dtype=np.int64))

        real_class = data[labels == cls_idx]
        output_img = os.path.join(out_dir, f"ConditionalDiffusionUNet_Results_{cls_name}.png")
        cu.plot_real_vs_synthetic(real_class[:5], synthetic_waves[:5], cls_name, output_img)

        results = cu.evaluate_synthetic_quality(
            real_class, synthetic_waves, label=f"ConditionalDiffusionUNet — {cls_name}", seed=args.seed)
        cu.save_metrics_json(results, os.path.join(out_dir, f"ConditionalDiffusionUNet_Metrics_{cls_name}.json"))

        mat_path = os.path.join(out_dir, f"Synthetic_{cls_name}.mat")
        sio.savemat(mat_path, {'synthetic_data': synthetic_waves_3d, 'time': np.arange(seq_length)})

    # Combined multi-class overview plot: one real vs. synthetic pair per class.
    fig, axes = plt.subplots(num_classes, 2, figsize=(14, 3.2 * num_classes), squeeze=False)
    for cls_idx, cls_name in enumerate(class_names):
        real_class = data[labels == cls_idx]
        axes[cls_idx, 0].set_title(f"Real — {cls_name}")
        axes[cls_idx, 0].plot(real_class[0], color="black")
        axes[cls_idx, 0].grid(True)
        axes[cls_idx, 1].set_title(f"Synthetic — {cls_name} (guidance={args.guidance_scale})")
        axes[cls_idx, 1].plot(all_synth[cls_idx][0], color="crimson", linestyle="--")
        axes[cls_idx, 1].grid(True)
    plt.tight_layout()
    overview_path = os.path.join(out_dir, f"ConditionalDiffusionUNet_Overview_{args.dataset}.png")
    plt.savefig(overview_path, dpi=150)
    plt.close(fig)
    print(f"[main] Combined overview saved to {overview_path}")

    # Single combined .mat for Simulink: all classes + integer label vector,
    # so a fault-type selector signal can drive which class is played back.
    combined_path = os.path.join(out_dir, f"Synthetic_AllClasses_{args.dataset}.mat")
    sio.savemat(combined_path, {
        'synthetic_data': np.concatenate(all_synth, axis=0),
        'labels': np.concatenate(all_synth_labels, axis=0),
        'class_names': np.array(class_names, dtype=object),
        'time': np.arange(seq_length),
    })
    print(f"[main] Combined multi-class synthetic dataset saved to {combined_path}")

    model_path = os.path.join(out_dir, f"ConditionalDiffusionUNet_{args.dataset}.pth")
    torch.save({'state_dict': ema.shadow.state_dict(), 'class_names': class_names,
                'seq_length': seq_length, 'base_ch': args.base_ch}, model_path)
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    # Convert expected setup/runtime errors into a clean error message and
    # non-zero exit code instead of a full traceback.
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[ConditionalDiffusionUNet_ProofOfConcept] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
