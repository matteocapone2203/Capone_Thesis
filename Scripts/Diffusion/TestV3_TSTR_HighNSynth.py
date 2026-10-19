"""
Re-evaluates the TSTR/TRTR ratio at a synthetic sample count much larger
than the one used for the fidelity metric tables, reusing the already
trained 800-epoch checkpoint instead of retraining.

The fidelity tables report TSTR/TRTR alongside Frechet Distance and ACF MAD,
all computed at the same synthetic sample count chosen for the fidelity
metrics (n_synth=30, see ComputeV3_StableMetrics.py). TSTR/TRTR measures a
distinct quantity: how well a downstream regressor trained purely on
synthetic data generalizes to real data, which is the property that matters
for using the generator to produce FDIR training data. Because that use
case is not limited to small evaluation samples, this script repeats the
TSTR/TRTR measurement only, at a much larger synthetic sample count, to
check whether the ratio reported in the fidelity tables is representative of
the volume of synthetic data the generator would actually be used to produce.

The mean and standard deviation over the seeds are written to
TSTR_HighNSynth_Summary.json in the output directory, for segments and for
composites.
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
    """Build the CLI parser (dataset, number of repetitions and synthetic samples, checkpoint, sampler and output settings)."""
    p = argparse.ArgumentParser(
        description="Re-evaluate TSTR/TRTR at a much higher synthetic sample count "
                    "than the fidelity metric tables, reusing an already-trained checkpoint.")
    p.add_argument("--dataset", type=str, default="NASA", choices=["NASA", "ESA"])
    p.add_argument("--dataset-root", type=str, default=None)
    p.add_argument("--augment-threshold", type=int, default=500)
    p.add_argument("--base-seed", type=int, default=42)
    p.add_argument("--n-seeds", type=int, default=3)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--n-synth", type=int, default=300,
                    help="Synthetic samples per repetition; 10x the fidelity-table n_synth=30.")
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
    """Generate a large synthetic batch per class and seed, compute TSTR/TRTR at segment and composite level and save the summary."""
    args = build_arg_parser().parse_args()

    device = cu.get_device(args.cpu)
    out_dir = args.out_dir or os.path.join(_SCRIPT_DIR, os.pardir, os.pardir, "V3_TSTR_HighNSynth")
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

    summary = {}

    for cls_idx, cls_name in enumerate(class_names):
        real_seg_class = real_segments[real_seg_labels == cls_idx]
        real_full_class = data[labels == cls_idx]
        stats = position_stats[cls_name]

        seg_ratios, comp_ratios = [], []
        seg_trtr_mae, seg_tstr_mae = [], []
        comp_trtr_mae, comp_tstr_mae = [], []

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

            # Segment level: regressor trained on synthetic, tested on real (and the reverse baseline).
            seg_tstr = cu.tstr_score(real_seg_class, synth_segments, seed=seed_k)
            if seg_tstr is not None:
                seg_ratios.append(seg_tstr["tstr_trtr_ratio"])
                seg_trtr_mae.append(seg_tstr["trtr_mae"])
                seg_tstr_mae.append(seg_tstr["tstr_mae"])
            print(f"  seed={seed_k} segment   TSTR/TRTR: "
                  f"{seg_tstr['tstr_trtr_ratio']:.3f}" if seg_tstr else "  seed={seed_k} segment TSTR/TRTR: N/A")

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

            comp_tstr = cu.tstr_score(real_full_class, composites, seed=seed_k)
            if comp_tstr is not None:
                comp_ratios.append(comp_tstr["tstr_trtr_ratio"])
                comp_trtr_mae.append(comp_tstr["trtr_mae"])
                comp_tstr_mae.append(comp_tstr["tstr_mae"])
            print(f"  seed={seed_k} composite  TSTR/TRTR: "
                  f"{comp_tstr['tstr_trtr_ratio']:.3f}" if comp_tstr else "  seed={seed_k} composite TSTR/TRTR: N/A")

        summary[cls_name] = {
            "n_synth": args.n_synth,
            "n_seeds": args.n_seeds,
            "segment": {
                "tstr_trtr_ratio": summarize(seg_ratios),
                "trtr_mae": summarize(seg_trtr_mae),
                "tstr_mae": summarize(seg_tstr_mae),
            },
            "composite": {
                "tstr_trtr_ratio": summarize(comp_ratios),
                "trtr_mae": summarize(comp_trtr_mae),
                "tstr_mae": summarize(comp_tstr_mae),
            },
        }

    # Console table: mean +/- standard deviation of the ratio over the seeds, per class.
    print(f"\nTSTR/TRTR ratio at n_synth={args.n_synth} "
          f"(mean +/- std over {args.n_seeds} seeds):\n")
    print(f"{'Class':<20}{'Segment':>14}{'+/-':>8}{'Composite':>14}{'+/-':>8}")
    for cls_name in class_names:
        s = summary[cls_name]["segment"]["tstr_trtr_ratio"]
        c = summary[cls_name]["composite"]["tstr_trtr_ratio"]
        print(f"{cls_name:<20}"
              f"{s['mean']:>14.3f}{s['std']:>8.3f}"
              f"{c['mean']:>14.3f}{c['std']:>8.3f}")

    cu.save_metrics_json(summary, os.path.join(out_dir, "TSTR_HighNSynth_Summary.json"))
    print(f"\n[main] All outputs written to {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[TestV3_TSTR_HighNSynth] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
