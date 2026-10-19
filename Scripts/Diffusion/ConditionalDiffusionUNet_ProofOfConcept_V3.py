"""
Class-conditional 1D U-Net DDPM, segment-and-overlay variant: generates only
the anomalous segment of a fault window, then splices it onto a physically
simulated nominal background, instead of generating the whole window
end-to-end. Under this formulation the generative model's job shrinks to
"what does this fault type look like," while the nominal, physically
grounded background comes from a model-based simulator rather than being
learned by the network.

Pipeline:
  1. Load real pooled windows across the selected classes of a dataset.
  2. Extract each window's anomalous sub-segment with a class-aware
     detector, producing short, fixed-length segments plus per-class
     relative-position statistics (where in the window the anomaly tends to
     start, and how long it tends to be).
  3. Train the same class-conditional U-Net architecture used for whole-window
     generation, but on the short segments instead of full windows, which is
     a substantially easier generative target.
  4. Generate: sample synthetic segments per class with classifier-free
     guidance (DDIM or DDPM sampler), generate a nominal baseline per sample
     from the physical simulator, and splice each synthetic segment into its
     baseline at a position drawn from that class's real relative-position
     statistics, with a short crossfade at each edge to avoid discontinuities.
  5. Evaluate at both levels: the synthetic segments against the real
     extracted segments, and the full composite (post-overlay) windows
     against the real full windows, so both the fault shape in isolation and
     the final full-length telemetry product can be assessed.

For each class the script saves a segment-level and a composite-level
real-vs-synthetic comparison plot, JSON files of standardized evaluation
metrics at both levels, and a per-class .mat file with the synthetic
segments and composites. It also saves a combined multi-class overview
plot, a single .mat file with all classes' composites, segments, and
labels, and the trained model weights (including the per-class position
statistics needed to reproduce the overlay step), all under the resolved
output directory.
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
import common_utils_V3 as cu3
from DiffusionUNet_ProofOfConcept import EMA
from ConditionalDiffusionUNet_ProofOfConcept import (
    ConditionalUNet1D, sample_ddpm, sample_ddim,
)

plt.rcParams.update({
    'font.size': 14, 'axes.labelsize': 16, 'axes.titlesize': 18,
    'axes.linewidth': 2, 'lines.linewidth': 2
})


def build_arg_parser():
    """Build the CLI parser for this script (kept separate from the shared common_utils parser since this script pools multiple classes and adds segment/overlay-specific options)."""
    p = argparse.ArgumentParser(
        description="Segment-and-overlay variant: class-conditional 1D U-Net DDPM trained on anomaly "
                    "segments only, spliced onto a physical-simulator nominal baseline at "
                    "generation time, instead of generating the whole window.")
    p.add_argument("--dataset", type=str, default="NASA", choices=["NASA", "ESA"])
    p.add_argument("--classes", type=str, default=None)
    p.add_argument("--include-nominal", action="store_true")
    p.add_argument("--dataset-root", type=str, default=None)
    p.add_argument("--epochs", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--n-synth", type=int, default=10, help="Synthetic windows to generate PER CLASS.")
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--augment-threshold", type=int, default=500)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--timesteps", type=int, default=500)
    p.add_argument("--base-ch", type=int, default=64)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--cfg-dropout", type=float, default=0.1)
    p.add_argument("--guidance-scale", type=float, default=2.0)
    p.add_argument("--sampler", type=str, default="ddim", choices=["ddim", "ddpm"])
    p.add_argument("--ddim-steps", type=int, default=50)
    p.add_argument("--seg-len", type=int, default=None,
                    help="Fixed anomaly-segment length. Default: per-run median detected length.")
    p.add_argument("--overlay-blend", type=int, default=6,
                    help="Crossfade samples at each edge when splicing a segment onto the baseline.")
    return p


def main():
    """Extract the anomaly segments, train the conditional U-Net on them and generate, overlay, evaluate and save the synthetic composites of every class."""
    args = build_arg_parser().parse_args()

    cu.set_seed(args.seed)
    device = cu.get_device(args.cpu)
    out_dir = cu.resolve_out_dir(args, __file__)
    print(f"Using device: {device}")

    # Class selection: explicit list, otherwise the three ESA fault classes
    # (Nominal excluded unless requested), otherwise every class folder found.
    if args.classes is not None:
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    elif args.dataset.upper() == "ESA" and not args.include_nominal:
        classes = ["Anomalies", "Comm_Gaps", "Rare_Events"]
    else:
        classes = None

    data, labels, class_names = cu.load_all_classes(
        args.dataset, classes=classes, root=args.dataset_root,
        augment_threshold=args.augment_threshold, seed=args.seed,
    )
    num_samples, full_seq_length = data.shape
    num_classes = len(class_names)

    # Extract the anomaly-only segment from each real window using a
    # class-aware detector, plus per-class statistics on where the anomaly
    # tends to sit within the full window (used later for the overlay step).
    segments, seg_labels, seg_len, position_stats = cu3.extract_anomaly_segments(
        data, labels, class_names, seg_len=args.seg_len)
    print(f"[main] Extracted anomaly segments: seg_len={seg_len} (full window={full_seq_length}) "
          f"across {num_classes} classes: {class_names}")
    for cname, stats in position_stats.items():
        print(f"  {cname}: rel_start={stats['rel_start_mean']:.2f}+/-{stats['rel_start_std']:.2f}, "
              f"rel_len={stats['rel_len_mean']:.2f}")

    # Segments are rescaled from [0, 1] to [-1, 1], the range expected by the diffusion process.
    seg_3d = segments[:, np.newaxis, :]
    labels_t = torch.tensor(seg_labels, dtype=torch.long)
    tensor_data = cu.prepare_tensor_data(seg_3d, device, transform=lambda t: t * 2.0 - 1.0)

    # Class-balanced per-epoch resampling over the extracted segments, same
    # rationale as the whole-window conditional model.
    class_counts = torch.bincount(torch.tensor(seg_labels), minlength=num_classes).float()
    sample_weights = (1.0 / class_counts[torch.tensor(seg_labels)]).double()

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
    # A short linear LR warmup precedes the cosine decay: full-LR AMP
    # (float16) training from a freshly initialized network is a known risk
    # factor for early-step gradient overflow, which manifests as a NaN loss
    # that then persists for the rest of the run (there is no recovery path
    # once the weights themselves become NaN).
    total_steps = args.epochs * math.ceil(num_samples / args.batch_size)
    warmup_steps = max(1, min(200, total_steps // 20))
    warmup = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps)
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    # float16 autocast was empirically found to overflow in the very first
    # forward pass on a freshly initialized network for most random seeds,
    # producing an unrecoverable NaN loss from epoch 1. bfloat16 avoids the
    # overflow (same exponent range as float32) but the target GPU (Turing,
    # no bfloat16 tensor-core support) runs it far slower than float16, so
    # mixed precision is disabled outright here rather than traded for a
    # different failure mode (a training run taking days).
    use_amp = False
    scaler = cu.make_grad_scaler(use_amp)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,} | Classes ({num_classes}): {class_names}")
    print(f"Mixed precision (AMP): {'ON' if use_amp else 'OFF (disabled: float16 overflow on fresh init)'} | CFG dropout: {args.cfg_dropout}")
    print(f"\nStarting V3 (segment-only) Conditional Diffusion U-Net training on "
          f"{num_samples} segments across {num_classes} classes...\n")

    # Epoch loop: each epoch draws a class-balanced resampling of the
    # extracted segments and iterates over mini-batches, accumulating the
    # total loss as a GPU-resident tensor and converting to a Python scalar
    # only when printed, to avoid a per-batch blocking synchronization.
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
            # Fail fast on a diverged run instead of training on NaN weights.
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss ({loss.item()}) at epoch {epoch + 1}, batch starting at "
                    f"sample {i}: training diverged. Stopping instead of continuing for the "
                    f"full schedule with an unrecoverable NaN model.")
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

    print("\nV3 segment-only Conditional Diffusion U-Net training completed!\n")

    # Per-class generation: sample a synthetic segment per class, then
    # overlay it onto a freshly generated nominal baseline to produce the
    # full-length composite window.
    ema.shadow.eval()
    all_synth_segments, all_synth_labels = [], []
    all_composite, all_composite_labels = [], []
    rng = np.random.default_rng(args.seed)

    for cls_idx, cls_name in enumerate(class_names):
        y = torch.full((args.n_synth,), cls_idx, dtype=torch.long, device=device)
        if args.sampler == "ddim":
            x = sample_ddim(ema.shadow, args.n_synth, seg_len, y, alpha_bar, T,
                             args.ddim_steps, model.null_class_idx, args.guidance_scale, device)
        else:
            x = sample_ddpm(ema.shadow, args.n_synth, seg_len, y, alpha, alpha_bar, beta, T,
                             model.null_class_idx, args.guidance_scale, device)
        # Map the sampler output from [-1, 1] back to the [0, 1] data range.
        synth_segments = (((x.cpu().numpy() + 1.0) / 2.0).clip(0, 1))[:, 0, :]
        all_synth_segments.append(synth_segments)
        all_synth_labels.append(np.full(args.n_synth, cls_idx, dtype=np.int64))

        # Real segments/full-windows for this class, for evaluation + plots.
        real_seg_class = segments[seg_labels == cls_idx]
        real_full_class = data[labels == cls_idx]

        seg_img = os.path.join(out_dir, f"ConditionalDiffusionUNet_V3_Segments_{cls_name}.png")
        cu.plot_real_vs_synthetic(real_seg_class[:5], synth_segments[:5], f"{cls_name} (segment)", seg_img)

        seg_results = cu.evaluate_synthetic_quality(
            real_seg_class, synth_segments, label=f"V3 segment — {cls_name}", seed=args.seed)
        cu.save_metrics_json(seg_results, os.path.join(out_dir, f"ConditionalDiffusionUNet_V3_SegmentMetrics_{cls_name}.json"))

        # Overlay each synthetic segment onto its own generated nominal
        # baseline: draw an insertion position from this class's real
        # relative-position statistics (clipped so the segment always fits
        # inside the window), then splice with a short crossfade.
        stats = position_stats[cls_name]
        baselines = cu3.generate_nominal_baseline(full_seq_length, args.n_synth, seed=args.seed + cls_idx,
                                                   source=args.dataset)
        composites = np.empty((args.n_synth, full_seq_length), dtype=np.float32)
        for i in range(args.n_synth):
            rel_start = rng.normal(stats['rel_start_mean'], stats['rel_start_std'])
            rel_start = float(np.clip(rel_start, 0.0, 1.0 - seg_len / full_seq_length))
            insert_at = int(round(rel_start * full_seq_length))
            composites[i] = cu3.overlay_segment_on_baseline(
                baselines[i], synth_segments[i], insert_at, blend=args.overlay_blend)
        all_composite.append(composites)
        all_composite_labels.append(np.full(args.n_synth, cls_idx, dtype=np.int64))

        comp_img = os.path.join(out_dir, f"ConditionalDiffusionUNet_V3_Composite_{cls_name}.png")
        cu.plot_real_vs_synthetic(real_full_class[:5], composites[:5], f"{cls_name} (full composite)", comp_img)

        comp_results = cu.evaluate_synthetic_quality(
            real_full_class, composites, label=f"V3 composite — {cls_name}", seed=args.seed)
        cu.save_metrics_json(comp_results, os.path.join(out_dir, f"ConditionalDiffusionUNet_V3_CompositeMetrics_{cls_name}.json"))

        mat_path = os.path.join(out_dir, f"Synthetic_V3_{cls_name}.mat")
        sio.savemat(mat_path, {
            'synthetic_segment': synth_segments[:, np.newaxis, :],
            'synthetic_composite': composites[:, np.newaxis, :],
            'seg_len': seg_len, 'time': np.arange(full_seq_length),
        })

    # Combined multi-class overview: real full window vs. V3 composite, per class.
    fig, axes = plt.subplots(num_classes, 2, figsize=(14, 3.2 * num_classes), squeeze=False)
    for cls_idx, cls_name in enumerate(class_names):
        real_class = data[labels == cls_idx]
        axes[cls_idx, 0].set_title(f"Real — {cls_name}")
        axes[cls_idx, 0].plot(real_class[0], color="black")
        axes[cls_idx, 0].grid(True)
        axes[cls_idx, 1].set_title(f"V3 composite — {cls_name} (segment+baseline)")
        axes[cls_idx, 1].plot(all_composite[cls_idx][0], color="crimson", linestyle="--")
        axes[cls_idx, 1].grid(True)
    plt.tight_layout()
    overview_path = os.path.join(out_dir, f"ConditionalDiffusionUNet_V3_Overview_{args.dataset}.png")
    plt.savefig(overview_path, dpi=150)
    plt.close(fig)
    print(f"[main] V3 combined overview saved to {overview_path}")

    # Single .mat with every class: composites, segments and integer labels.
    combined_path = os.path.join(out_dir, f"Synthetic_V3_AllClasses_{args.dataset}.mat")
    sio.savemat(combined_path, {
        'synthetic_composite': np.concatenate(all_composite, axis=0),
        'synthetic_segment': np.concatenate(all_synth_segments, axis=0),
        'labels': np.concatenate(all_composite_labels, axis=0),
        'class_names': np.array(class_names, dtype=object),
        'seg_len': seg_len,
        'time': np.arange(full_seq_length),
    })
    print(f"[main] V3 combined multi-class synthetic dataset saved to {combined_path}")

    # The checkpoint includes the position statistics needed to reproduce the overlay step.
    model_path = os.path.join(out_dir, f"ConditionalDiffusionUNet_V3_{args.dataset}.pth")
    torch.save({'state_dict': ema.shadow.state_dict(), 'class_names': class_names,
                'seg_len': seg_len, 'full_seq_length': full_seq_length,
                'base_ch': args.base_ch, 'position_stats': position_stats}, model_path)
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    # Convert expected setup/runtime errors into a clean error message and
    # non-zero exit code instead of a full traceback.
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[ConditionalDiffusionUNet_ProofOfConcept_V3] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
