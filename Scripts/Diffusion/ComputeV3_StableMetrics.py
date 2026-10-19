"""
Recomputes the V3 segment-level and composite-level evaluation tables with a
higher synthetic sample count than the reference pipeline, reusing the
already-trained 800-epoch checkpoint instead of retraining.

DiagnoseV3_FDVarianceCheck.py established that the Frechet Distance computed
from n_synth=10 has a seed-to-seed standard deviation of the same order as
the epoch-to-epoch differences previously reported, which makes the earlier
segment-level and composite-level numbers unreliable for comparison. This
script produces a replacement set of numbers using a larger sample count,
averaged over several random seeds, so each reported value comes with an
explicit uncertainty estimate instead of being a single noisy draw.

The composite-level construction here intentionally matches the reference
pipeline (a freshly generated generic parametric nominal baseline), not the
own-window-background construction from the separate composite-construction
diagnostic, so the numbers are a direct like-for-like stability upgrade of
the earlier tables rather than a methodology change.

Outputs: a console summary and StableMetrics_Summary.json (mean, standard
deviation and number of valid repetitions of every metric, per class and per
level), written to the output directory.
"""
import os
import sys
import argparse

import torch
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir, "Utils")))
sys.path.insert(0, os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir, "Simulation")))
import common_utils as cu
import common_utils_V3 as cu3
import PhysicalSimulator_V3 as parametric_baseline
from ConditionalDiffusionUNet_ProofOfConcept import ConditionalUNet1D, sample_ddim


def build_arg_parser():
    """Build the CLI parser (dataset, number of repetitions and synthetic samples, checkpoint and output paths)."""
    p = argparse.ArgumentParser(
        description="Recompute V3 segment-level and composite-level metrics with a "
                    "higher, multi-seed-averaged synthetic sample count, reusing an "
                    "already-trained checkpoint.")
    p.add_argument("--dataset", type=str, default="NASA", choices=["NASA", "ESA"])
    p.add_argument("--dataset-root", type=str, default=None)
    p.add_argument("--augment-threshold", type=int, default=500)
    p.add_argument("--base-seed", type=int, default=42)
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--n-synth", type=int, default=30,
                    help="Synthetic samples per repetition; 3x the reference pipeline's n_synth=10.")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--timesteps", type=int, default=500)
    p.add_argument("--guidance-scale", type=float, default=2.0)
    p.add_argument("--ddim-steps", type=int, default=50)
    p.add_argument("--overlay-blend", type=int, default=6)
    p.add_argument("--out-dir", type=str, default=None)
    return p


def summarize(values):
    """Return mean, standard deviation and count of the non-missing entries of `values` (None entries are skipped)."""
    arr = np.array([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "n": int(arr.size)}


def main():
    """Load the trained checkpoint, repeat segment- and composite-level evaluation over several seeds per class and save the summary."""
    args = build_arg_parser().parse_args()

    device = cu.get_device(args.cpu)
    out_dir = args.out_dir or os.path.join(_SCRIPT_DIR, os.pardir, os.pardir, "V3_StableMetrics")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Using device: {device}")

    # Default checkpoint location: the project root.
    checkpoint_path = args.checkpoint or os.path.abspath(
        os.path.join(_SCRIPT_DIR, os.pardir, os.pardir,
                     f"ConditionalDiffusionUNet_V3_{args.dataset}.pth"))
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = checkpoint['class_names']
    seg_len = checkpoint['seg_len']
    full_seq_length = checkpoint['full_seq_length']
    base_ch = checkpoint['base_ch']
    position_stats = checkpoint['position_stats']
    num_classes = len(class_names)
    print(f"[main] Loaded checkpoint {checkpoint_path} "
          f"(classes={class_names}, seg_len={seg_len}, full_seq_length={full_seq_length})")

    # The real data must be loaded and segmented exactly as at training time,
    # so that class order and segment length agree with the checkpoint.
    data, labels, loaded_class_names = cu.load_all_classes(
        args.dataset, classes=None, root=args.dataset_root,
        augment_threshold=args.augment_threshold, seed=args.base_seed,
    )
    if list(loaded_class_names) != list(class_names):
        raise RuntimeError(
            f"Class order mismatch between checkpoint ({class_names}) and freshly "
            f"loaded data ({loaded_class_names}).")

    real_segments, real_seg_labels, seg_len_check, _ = cu3.extract_anomaly_segments(
        data, labels, class_names, seg_len=seg_len)
    if seg_len_check != seg_len:
        raise RuntimeError(
            f"Segment-length mismatch: checkpoint seg_len={seg_len}, re-extraction gave {seg_len_check}.")

    model = ConditionalUNet1D(num_classes=num_classes, base_ch=base_ch).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    # Noise schedule identical to the one used for training.
    T = args.timesteps
    beta = torch.linspace(0.0001, 0.02, T, device=device)
    alpha_bar = torch.cumprod(1.0 - beta, dim=0)

    metric_keys =["frechet_distance", "acf_mad", "discriminative_score"]
    summary = {}

    for cls_idx, cls_name in enumerate(class_names):
        real_seg_class = real_segments[real_seg_labels == cls_idx]
        real_full_class = data[labels == cls_idx]
        stats = position_stats[cls_name]

        seg_runs = {k: [] for k in metric_keys}
        seg_runs["tstr_trtr_ratio"] = []
        comp_runs = {k: [] for k in metric_keys}
        comp_runs["tstr_trtr_ratio"] = []

        print(f"\n=== {cls_name}: {args.n_seeds} repetitions of n_synth={args.n_synth} ===")
        for k in range(args.n_seeds):
            # Every repetition draws a fresh batch under its own seed.
            seed_k = args.base_seed + k
            cu.set_seed(seed_k)
            rng = np.random.default_rng(seed_k)

            y = torch.full((args.n_synth,), cls_idx, dtype=torch.long, device=device)
            x = sample_ddim(model, args.n_synth, seg_len, y, alpha_bar, T,
                             args.ddim_steps, model.null_class_idx, args.guidance_scale, device)
            # Map the sampler output from [-1, 1] back to the [0, 1] data range.
            synth_segments = (((x.cpu().numpy() + 1.0) / 2.0).clip(0, 1))[:, 0, :]

            # Segment-level metrics.
            seg_results = cu.evaluate_synthetic_quality(
                real_seg_class, synth_segments, label=f"[{cls_name} seed={seed_k}] segment", seed=seed_k)
            for key in metric_keys:
                seg_runs[key].append(seg_results.get(key))
            tstr = seg_results.get("tstr")
            seg_runs["tstr_trtr_ratio"].append(tstr["tstr_trtr_ratio"] if tstr else None)

            # Composite level: insertion points drawn from the class position
            # statistics (clipped so the segment fits), spliced onto generic baselines.
            insert_positions = []
            for i in range(args.n_synth):
                rel_start = rng.normal(stats['rel_start_mean'], stats['rel_start_std'])
                rel_start = float(np.clip(rel_start, 0.0, 1.0 - seg_len / full_seq_length))
                insert_positions.append(int(round(rel_start * full_seq_length)))
            baselines = parametric_baseline.nominal_window(full_seq_length, args.n_synth, seed=seed_k + cls_idx)
            composites = np.empty((args.n_synth, full_seq_length), dtype=np.float32)
            for i in range(args.n_synth):
                composites[i] = cu3.overlay_segment_on_baseline(
                    baselines[i], synth_segments[i], insert_positions[i], blend=args.overlay_blend)

            comp_results = cu.evaluate_synthetic_quality(
                real_full_class, composites, label=f"[{cls_name} seed={seed_k}] composite", seed=seed_k)
            for key in metric_keys:
                comp_runs[key].append(comp_results.get(key))
            tstr_c = comp_results.get("tstr")
            comp_runs["tstr_trtr_ratio"].append(tstr_c["tstr_trtr_ratio"] if tstr_c else None)

        seg_summary = {k: summarize(v) for k, v in seg_runs.items()}
        comp_summary = {k: summarize(v) for k, v in comp_runs.items()}
        summary[cls_name] = {"segment": seg_summary, "composite": comp_summary}

        print(f"  Segment   — FD: {seg_summary['frechet_distance']['mean']:.4f} "
              f"+/- {seg_summary['frechet_distance']['std']:.4f} "
              f"(n={args.n_seeds} reps of {args.n_synth})")
        print(f"  Composite — FD: {comp_summary['frechet_distance']['mean']:.4f} "
              f"+/- {comp_summary['frechet_distance']['std']:.4f} "
              f"(n={args.n_seeds} reps of {args.n_synth})")

    # Console tables: mean +/- standard deviation over the repetitions, per class.
    print("\nStable segment-level Frechet Distance (mean +/- std over "
          f"{args.n_seeds} seeds, n_synth={args.n_synth} per seed):\n")
    print(f"{'Class':<20}{'FD':>10}{'+/-':>8}{'ACF MAD':>10}{'+/-':>8}{'Discr.':>10}{'+/-':>8}")
    for cls_name in class_names:
        s = summary[cls_name]["segment"]
        print(f"{cls_name:<20}"
              f"{s['frechet_distance']['mean']:>10.4f}{s['frechet_distance']['std']:>8.4f}"
              f"{s['acf_mad']['mean']:>10.4f}{s['acf_mad']['std']:>8.4f}"
              f"{s['discriminative_score']['mean']:>10.4f}{s['discriminative_score']['std']:>8.4f}")

    print("\nStable composite-level Frechet Distance (mean +/- std over "
          f"{args.n_seeds} seeds, n_synth={args.n_synth} per seed):\n")
    print(f"{'Class':<20}{'FD':>10}{'+/-':>8}{'ACF MAD':>10}{'+/-':>8}{'Discr.':>10}{'+/-':>8}")
    for cls_name in class_names:
        c = summary[cls_name]["composite"]
        print(f"{cls_name:<20}"
              f"{c['frechet_distance']['mean']:>10.4f}{c['frechet_distance']['std']:>8.4f}"
              f"{c['acf_mad']['mean']:>10.4f}{c['acf_mad']['std']:>8.4f}"
              f"{c['discriminative_score']['mean']:>10.4f}{c['discriminative_score']['std']:>8.4f}")

    cu.save_metrics_json(summary, os.path.join(out_dir, "StableMetrics_Summary.json"))
    print(f"\n[main] All outputs written to {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[ComputeV3_StableMetrics] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
