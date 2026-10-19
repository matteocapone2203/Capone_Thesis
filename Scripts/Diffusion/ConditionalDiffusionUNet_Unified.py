"""
Class-conditional 1D U-Net DDPM trained jointly on NASA (SMAP/MSL) and
ESA-ADB (Missions 1-3) fault windows in a single model, instead of one model
per dataset. Builds on the V3 segment-and-overlay design (train only on the
anomalous sub-segment, splice it onto a physically simulated nominal
background at generation time): the pooling step below is the main new
piece, and segment extraction, model architecture, training loop, sampling
and overlay reuse the V3 components. Two options adapt generation to the
ESA Comm_Gaps class, whose real windows mix constant, stepwise and
oscillating behaviour: --class-guidance (per-class guidance scale) and
--mode-aware-classes (mode-aware composition, see mode_aware_composites).

Pooling NASA and ESA into one label space requires reconciling two
mismatches between the datasets, both handled explicitly rather than
silently:

  - Window length: NASA windows are 250 samples (SMAP_MSL_Pipeline.m),
    ESA windows are 10,000 samples (ESA.m) -- both are arbitrary choices
    made in those two MATLAB scripts, not a property of the underlying
    telemetry. Every window is resampled (linear interpolation) to a
    common target length before pooling. At the default target of 10,000,
    this is an identity operation for ESA (already native resolution) and
    a 40x upsampling for NASA (no new information is added; it only
    aligns sample count so both sources can be batched together).
  - Class taxonomy: NASA's four classes are physical fault mechanisms
    (Bias, Drifting, Erratic_Behavior, Spikes). ESA's three non-nominal
    classes (Anomalies, Comm_Gaps, Rare_Events) are anonymized
    event-routing categories with no recoverable physical meaning. The
    two taxonomies are pooled as seven independent class-conditioning
    labels with no claimed semantic correspondence between them; the
    class-aware segment detectors below still apply their NASA-specific
    logic only to the four NASA class names (dict lookup by name), and
    fall back to the generic detector for all three ESA classes, exactly
    as they would for any class outside the NASA taxonomy.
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

# Class names per source dataset; the pooled label index follows this order
# (NASA classes first, then ESA classes).
NASA_CLASSES = ["Bias", "Drifting", "Erratic_Behavior", "Spikes"]
ESA_CLASSES = ["Anomalies", "Comm_Gaps", "Rare_Events"]


def build_arg_parser():
    """Build the CLI parser for the unified NASA+ESA run (mirrors the V3 script's options, minus --dataset, plus --common-length)."""
    p = argparse.ArgumentParser(
        description="Unified class-conditional 1D U-Net DDPM: trained jointly on NASA and ESA "
                    "fault segments (7 classes total) after resampling both datasets to a common "
                    "window length, using the same segment-and-overlay strategy as the V3 scripts.")
    p.add_argument("--dataset-root", type=str, default=None)
    p.add_argument("--common-length", type=int, default=10000,
                    help="Target window length both datasets are resampled to before pooling.")
    p.add_argument("--epochs", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--n-synth", type=int, default=100,
                    help="Synthetic windows PER CLASS used for metrics/plots. Metrics are computed "
                         "between equal-sized sets (a random subset of the real samples is drawn "
                         "when a class has more real samples than synthetic ones).")
    p.add_argument("--n-validate", type=int, default=20,
                    help="Synthetic windows PER CLASS saved as an individual-window grid for visual validation.")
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
    p.add_argument("--seg-len", type=int, default=250,
                    help="Fixed anomaly-segment length used for the segment-only diffusion model. "
                         "Left at the auto per-run median (pass 0 to enable it), ESA's non-"
                         "pre-cropped windows push the median to ~99%% of the full 10,000-sample "
                         "window (ESA's generic z-score detector flags nearly the whole window as "
                         "anomalous, unlike NASA's windows which are already cropped around a known "
                         "anomaly interval), which both defeats the segment+baseline-overlay design "
                         "and is too slow/VRAM-heavy for this GPU. 250 anchors the segment length to "
                         "NASA's native real window resolution instead.")
    p.add_argument("--overlay-blend", type=int, default=6)
    p.add_argument("--esa-max-per-class", type=int, default=0,
                    help="Upper bound on the number of real ESA windows loaded per class after pooling "
                         "all available missions (Dataset_AI, Dataset_AI_M2, Dataset_AI_M3); the "
                         "subset is drawn uniformly at random with --seed. 0 disables the cap.")
    p.add_argument("--class-guidance", nargs="*", default=[], metavar="CLASS=VALUE",
                    help="Per-class override of --guidance-scale at sampling time, e.g. Comm_Gaps=1.0.")
    p.add_argument("--mode-aware-classes", nargs="*", default=[], metavar="CLASS",
                    help="Classes generated mode-aware: the constant/non-constant share of the real "
                         "segments is restored after sampling, constant outputs are snapped to an "
                         "exact constant, and each composite uses the background and the duration "
                         "that match the mode of its segment (see mode_aware_composites).")
    return p


def parse_class_values(entries) -> dict:
    """Parse ['Class=1.0', ...] into {'Class': 1.0}."""
    values = {}
    for entry in entries or []:
        name, sep, value = entry.partition("=")
        if not sep:
            raise ValueError(f"Expected CLASS=VALUE, got '{entry}'.")
        values[name] = float(value)
    return values


# Standard deviation below which a segment is treated as exactly constant.
CONSTANT_TOL = 1e-3
# Behavioural modes of an anomaly segment, as returned by segment_modes.
MODE_CONSTANT, MODE_STEPWISE, MODE_OSCILLATING = 0, 1, 2


def segment_modes(segments: np.ndarray, plateau_tol: float = 0.02, plateau_min: float = 0.9) -> np.ndarray:
    """
    Label each segment as constant (std below CONSTANT_TOL), stepwise
    (non-constant but made almost entirely of plateaus) or oscillating.
    """
    std = segments.std(axis=1)
    # Fraction of consecutive-sample steps smaller than the plateau tolerance.
    plateau = (np.abs(np.diff(segments, axis=1)) < plateau_tol).mean(axis=1)
    return np.where(std < CONSTANT_TOL, MODE_CONSTANT,
                    np.where(plateau > plateau_min, MODE_STEPWISE, MODE_OSCILLATING))


def _mode_buckets(segments: np.ndarray) -> np.ndarray:
    """Finer grouping used to pair a generated segment with real windows: constant segments are split by level (low/high)."""
    modes = segment_modes(segments)
    return np.where(modes == MODE_CONSTANT, (segments.mean(axis=1) >= 0.5).astype(int), modes + 1)


def snap_constant_segments(segments: np.ndarray, edge: float = 0.02) -> np.ndarray:
    """Replace the (numerically noisy) output of the sampler on constant segments by an exact constant, snapped to 0 or 1 when within `edge` of them."""
    out = segments.copy()
    for i in np.where(segments.std(axis=1) < CONSTANT_TOL)[0]:
        level = float(segments[i].mean())
        out[i] = 0.0 if level < edge else (1.0 if level > 1.0 - edge else level)
    return out


def match_constant_fraction(pool: np.ndarray, n: int, fraction: float, rng) -> np.ndarray:
    """
    Draw `n` segments from `pool` such that a share `fraction` of them is
    constant. Classifier-free sampling does not preserve the mass of a
    degenerate (constant) mode, so the share seen in the training data is
    restored by resampling the sampler output within each mode.
    """
    constant = pool.std(axis=1) < CONSTANT_TOL
    n_const = int(round(fraction * n))
    const_idx, other_idx = np.where(constant)[0], np.where(~constant)[0]
    # With only one mode present in the pool there is nothing to rebalance.
    if len(const_idx) == 0 or len(other_idx) == 0:
        return pool[:n]
    # Sample with replacement only when a mode has fewer members than requested.
    picked = np.concatenate([
        rng.choice(const_idx, n_const, replace=len(const_idx) < n_const),
        rng.choice(other_idx, n - n_const, replace=len(other_idx) < n - n_const)])
    rng.shuffle(picked)
    return pool[picked]


def stretch_segment(segment: np.ndarray, length: int, nearest: bool = False) -> np.ndarray:
    """Resample `segment` to `length` samples, linearly or (to keep plateau edges sharp) by nearest neighbour."""
    if nearest:
        index = np.minimum((np.arange(length) * len(segment) / length).astype(int), len(segment) - 1)
        return segment[index].astype(np.float32)
    return np.interp(np.linspace(0.0, 1.0, length), np.linspace(0.0, 1.0, len(segment)), segment).astype(np.float32)


def match_window_normalization(composites: np.ndarray, real_windows: np.ndarray, rng, range_tol: float = 0.02) -> np.ndarray:
    """
    Reproduce the per-window normalization of the real data on the
    composites. Windows whose range exceeds `range_tol` are rescaled to unit
    range, as the dataset preprocessing does; oscillating windows are then
    scaled to a range drawn from the real oscillating windows, because those
    are low-amplitude channels divided by the preprocessing floor and
    therefore do not span the whole [0, 1] interval.
    """
    out = composites.copy()
    low, high = out.min(axis=1), out.max(axis=1)
    span = high - low
    # Nearly flat windows are left untouched to avoid amplifying numerical noise.
    scalable = span >= range_tol
    out[scalable] = (out[scalable] - low[scalable, None]) / span[scalable, None]
    # Empirical distribution of the value range of the real oscillating windows.
    real_ranges = np.ptp(real_windows[segment_modes(real_windows, plateau_tol=1e-3) == MODE_OSCILLATING], axis=1)
    if len(real_ranges):
        for i in np.where(segment_modes(out, plateau_tol=1e-3) == MODE_OSCILLATING)[0]:
            out[i] = out[i] * rng.choice(real_ranges)
    return out


def mode_aware_composites(segments: np.ndarray, real_windows: np.ndarray, class_name: str, source: str,
                          seed: int, rng, blend: int, stretch_modes=(MODE_CONSTANT, MODE_STEPWISE)) -> np.ndarray:
    """
    Build full-length composites for a class whose real windows mix
    qualitatively different modes (constant, stepwise, oscillating).

    The mode of each generated segment selects the background it is spliced
    onto: oscillating segments use the usual nominal baseline, constant and
    stepwise ones a zero background (those real windows contain no nominal
    oscillation outside the detected interval). Position and duration are
    taken from a real window whose detected segment belongs to the same
    group, and constant/stepwise segments are stretched back to that duration
    (the model works on a fixed-length resampling of the segment). The
    composites finally go through match_window_normalization.
    """
    full_len = real_windows.shape[1]
    seg_len = segments.shape[1]
    # Detected interval and mode bucket of every real window, used below as the
    # source of positions and durations for the generated segments.
    intervals = np.array([cu3.detect_anomaly_segment(w, class_name) for w in real_windows])
    real_buckets = np.array([
        _mode_buckets(cu3.extract_anomaly_segments(w[None, :], np.zeros(1, dtype=int), [class_name], seg_len=seg_len)[0])[0]
        for w in real_windows])
    modes = segment_modes(segments)
    buckets = _mode_buckets(segments)
    # The nominal baseline is generated only for the oscillating segments, since
    # the other modes are placed on a zero background.
    n_osc = int((modes == MODE_OSCILLATING).sum())
    nominal = (cu3.generate_nominal_baseline(full_len, n_osc, seed=seed, source=source)
               if n_osc else np.empty((0, full_len), dtype=np.float32))
    out = np.empty((len(segments), full_len), dtype=np.float32)
    k = 0
    for i, segment in enumerate(segments):
        if modes[i] == MODE_OSCILLATING:
            baseline, k = nominal[k], k + 1
        else:
            baseline = np.zeros(full_len, dtype=np.float32)
        candidates = np.where(real_buckets == buckets[i])[0]
        # Fall back to all real windows when no window shares the segment's bucket.
        if len(candidates) == 0:
            candidates = np.arange(len(real_windows))
        lo, hi = intervals[rng.choice(candidates)]
        if modes[i] in stretch_modes:
            segment = stretch_segment(segment, int(hi - lo + 1), nearest=modes[i] != MODE_OSCILLATING)
        out[i] = cu3.overlay_segment_on_baseline(baseline, segment, int(lo), blend=blend)
    return match_window_normalization(out, real_windows, rng)


def _resample_windows(data: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample every row of `data` (N, native_len) to (N, target_len). Identity if already at target_len."""
    n, native_len = data.shape
    if native_len == target_len:
        return data.astype(np.float32)
    xp = np.linspace(0.0, 1.0, native_len)
    xq = np.linspace(0.0, 1.0, target_len)
    out = np.empty((n, target_len), dtype=np.float32)
    for i in range(n):
        out[i] = np.interp(xq, xp, data[i]).astype(np.float32)
    return out


def load_unified_pool(common_length: int, seed: int, root: str, min_samples: int = 4,
                      esa_max_windows: int = None):
    """
    Load every NASA and ESA fault class and resample each to `common_length`,
    then pool everything into one (N, common_length) array of genuinely real
    windows with a matching integer label array (no synthetic/augmented
    copies mixed in here: scarce-class augmentation is applied later, to the
    much shorter extracted segments, not to full windows -- see
    `augment_segments_if_scarce` below). Returns the pooled real data/labels
    plus, in step, the class name and its source dataset ('NASA' or 'ESA')
    for every label index.
    """
    all_data, all_labels, class_names, class_sources = [], [], [], []
    label_idx = 0
    for dataset_name, classes in (("NASA", NASA_CLASSES), ("ESA", ESA_CLASSES)):
        for cls in classes:
            cap = esa_max_windows if dataset_name == "ESA" else None
            try:
                data = cu.load_fault_windows(dataset_name, cls, root, min_samples=min_samples,
                                             max_windows=cap, seed=seed)
            except (FileNotFoundError, RuntimeError) as exc:
                print(f"[load_unified_pool] Skipping {dataset_name}/{cls}: {exc}")
                continue
            native_len = data.shape[1]
            data = _resample_windows(data, common_length)
            all_data.append(data)
            all_labels.append(np.full(data.shape[0], label_idx, dtype=np.int64))
            class_names.append(cls)
            class_sources.append(dataset_name)
            print(f"[load_unified_pool] {dataset_name}/{cls}: native_len={native_len} -> "
                  f"resampled to {common_length}, {data.shape[0]} real windows.")
            label_idx += 1

    if not class_names:
        raise RuntimeError("No usable classes found across NASA and ESA datasets.")

    pooled_data = np.concatenate(all_data, axis=0)
    pooled_labels = np.concatenate(all_labels, axis=0)
    summary = ", ".join(
        f"{c}[{s}]={int((pooled_labels == i).sum())}"
        for i, (c, s) in enumerate(zip(class_names, class_sources))
    )
    print(f"[load_unified_pool] Pooled {pooled_data.shape[0]} real windows across "
          f"{len(class_names)} classes (common_length={common_length}): {summary}")
    return pooled_data, pooled_labels, class_names, class_sources


def augment_segments_if_scarce(segments: np.ndarray, seg_labels: np.ndarray, num_classes: int,
                                threshold: int, seed: int):
    """
    Apply `cu.augment_if_scarce` per class to already-extracted anomaly
    segments, rather than to full-length windows. Segment detection
    (`extract_anomaly_segments`) is run once per genuinely real window only;
    jittering happens afterwards, on the short segment, which is both far
    cheaper (a rolling-window detector over a ~10,000-sample array would
    otherwise be re-run on every near-duplicate jittered copy for no
    benefit, since jitter does not move the detected segment) and keeps the
    real-window arrays used elsewhere for evaluation/plotting free of
    synthetic copies.
    """
    out_segments, out_labels = [], []
    for cls_idx in range(num_classes):
        cls_segments = segments[seg_labels == cls_idx]
        cls_segments = cu.augment_if_scarce(cls_segments, threshold=threshold, seed=seed)
        out_segments.append(cls_segments)
        out_labels.append(np.full(cls_segments.shape[0], cls_idx, dtype=np.int64))
    return np.concatenate(out_segments, axis=0), np.concatenate(out_labels, axis=0)


def plot_window_grid(windows: np.ndarray, title: str, out_path: str, n_cols: int = 5) -> None:
    """Save a grid of individually-plotted windows (one subplot per window), for eyeballing many generated samples at once instead of an overlaid comparison."""
    n = len(windows)
    n_rows = max(1, math.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.2 * n_rows), squeeze=False)
    for i in range(n_rows * n_cols):
        ax = axes[i // n_cols][i % n_cols]
        if i < n:
            ax.plot(windows[i], linewidth=1.1, color="crimson")
            ax.set_title(f"#{i}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(True, alpha=0.3)
    fig.suptitle(title, fontsize=15)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=130)
    plt.close(fig)


def balanced_pick(n_real: int, n_synth: int, rng) -> np.ndarray:
    """Indices of an equal-sized random subset of the real windows, so that real and synthetic sets entering a metric have the same size."""
    n_eval = min(n_real, n_synth)
    return np.sort(rng.choice(n_real, size=n_eval, replace=False))


def generate_outputs(net, args, out_dir, device, data, labels, class_names, class_sources,
                     segments, seg_labels, seg_len, position_stats):
    """
    Sample every class from a trained network and write the per-class
    outputs: segment and composite plots, metric JSON files (computed between
    equal-sized sets of real and synthetic samples), per-class and combined
    .mat files, the visual-validation grids and the overview plot.

    The real examples shown in the plots are drawn at random (seeded) rather
    than taken from the start of the class, so the figures are not biased by
    the order in which the windows were loaded.
    """
    validate_dir = os.path.join(out_dir, "VisualValidation_Unified")
    os.makedirs(validate_dir, exist_ok=True)
    full_seq_length = data.shape[1]
    num_classes = len(class_names)

    # Linear noise schedule, identical to the one used during training.
    T = args.timesteps
    beta = torch.linspace(0.0001, 0.02, T, device=device)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)

    net.eval()
    all_synth_segments, all_synth_labels = [], []
    all_composite, all_composite_labels = [], []
    overview_real = []
    rng = np.random.default_rng(args.seed)
    # Enough windows for both the metrics and the visual-validation grids.
    n_gen = max(args.n_synth, args.n_validate)
    class_guidance = parse_class_values(args.class_guidance)

    for cls_idx, cls_name in enumerate(class_names):
        cls_source = class_sources[cls_idx]
        mode_aware = cls_name in args.mode_aware_classes
        # Mode-aware classes oversample the sampler output so that the
        # constant/non-constant share can be restored by resampling.
        n_draw = 3 * n_gen if mode_aware else n_gen
        guidance = class_guidance.get(cls_name, args.guidance_scale)
        drawn = []
        # Sample in chunks of at most 400 segments to bound GPU memory use.
        for start in range(0, n_draw, 400):
            m = min(400, n_draw - start)
            y = torch.full((m,), cls_idx, dtype=torch.long, device=device)
            if args.sampler == "ddim":
                x = sample_ddim(net, m, seg_len, y, alpha_bar, T,
                                 args.ddim_steps, net.null_class_idx, guidance, device)
            else:
                x = sample_ddpm(net, m, seg_len, y, alpha, alpha_bar, beta, T,
                                 net.null_class_idx, guidance, device)
            # Map the sampler output from [-1, 1] back to the [0, 1] data range.
            drawn.append((((x.cpu().numpy() + 1.0) / 2.0).clip(0, 1))[:, 0, :])
        synth_segments_all = np.concatenate(drawn)

        real_seg_class = segments[seg_labels == cls_idx]
        real_full_class = data[labels == cls_idx]
        # Random real subset (same size as the synthetic set) for the metrics,
        # and a separate random subset of real windows for the plots.
        pick = balanced_pick(len(real_full_class), args.n_synth, rng)
        n_show = min(5, len(real_full_class))
        show_idx = np.sort(rng.choice(len(real_full_class), size=n_show, replace=False))

        if mode_aware:
            constant_share = float((real_seg_class.std(axis=1) < CONSTANT_TOL).mean())
            synth_segments_all = snap_constant_segments(
                match_constant_fraction(synth_segments_all, n_gen, constant_share, rng))
            print(f"[generate_outputs] {cls_name}: mode-aware generation, constant share {constant_share:.3f}.")
        synth_segments = synth_segments_all[:args.n_synth]
        all_synth_segments.append(synth_segments)
        all_synth_labels.append(np.full(args.n_synth, cls_idx, dtype=np.int64))

        seg_img = os.path.join(out_dir, f"ConditionalDiffusionUNet_Unified_Segments_{cls_name}.png")
        cu.plot_real_vs_synthetic(real_seg_class[show_idx], synth_segments[:5], f"{cls_name} [{cls_source}] (segment)", seg_img)

        seg_results = cu.evaluate_synthetic_quality(
            real_seg_class[pick], synth_segments[:len(pick)],
            label=f"Unified segment — {cls_name} [{cls_source}]", seed=args.seed)
        cu.save_metrics_json(seg_results, os.path.join(out_dir, f"ConditionalDiffusionUNet_Unified_SegmentMetrics_{cls_name}.json"))

        # Full-length composites: the generated segment is spliced onto a nominal
        # baseline. Standard classes draw the insertion point from a normal
        # distribution fitted on the real windows of the class; mode-aware
        # classes copy position and duration from a real window instead.
        stats = position_stats[cls_name]
        if mode_aware:
            composites_all = mode_aware_composites(
                synth_segments_all, real_full_class, cls_name, cls_source, args.seed + cls_idx, rng, args.overlay_blend)
        else:
            baselines = cu3.generate_nominal_baseline(full_seq_length, n_gen, seed=args.seed + cls_idx, source=cls_source)
            composites_all = np.empty((n_gen, full_seq_length), dtype=np.float32)
            for i in range(n_gen):
                # Clip so that the segment always fits inside the window.
                rel_start = rng.normal(stats['rel_start_mean'], stats['rel_start_std'])
                rel_start = float(np.clip(rel_start, 0.0, 1.0 - seg_len / full_seq_length))
                insert_at = int(round(rel_start * full_seq_length))
                composites_all[i] = cu3.overlay_segment_on_baseline(
                    baselines[i], synth_segments_all[i], insert_at, blend=args.overlay_blend)
        composites = composites_all[:args.n_synth]
        all_composite.append(composites)
        all_composite_labels.append(np.full(args.n_synth, cls_idx, dtype=np.int64))
        overview_real.append(real_full_class[rng.integers(len(real_full_class))])

        comp_img = os.path.join(out_dir, f"ConditionalDiffusionUNet_Unified_Composite_{cls_name}.png")
        cu.plot_real_vs_synthetic(real_full_class[show_idx], composites[:5], f"{cls_name} [{cls_source}] (full composite)", comp_img)

        comp_results = cu.evaluate_synthetic_quality(
            real_full_class[pick], composites[:len(pick)],
            label=f"Unified composite — {cls_name} [{cls_source}]", seed=args.seed)
        cu.save_metrics_json(comp_results, os.path.join(out_dir, f"ConditionalDiffusionUNet_Unified_CompositeMetrics_{cls_name}.json"))

        mat_path = os.path.join(out_dir, f"Synthetic_Unified_{cls_name}.mat")
        sio.savemat(mat_path, {
            'synthetic_segment': synth_segments[:, np.newaxis, :],
            'synthetic_composite': composites[:, np.newaxis, :],
            'seg_len': seg_len, 'time': np.arange(full_seq_length),
        })

        n_real_show = min(args.n_validate, len(real_full_class))
        real_idx = rng.choice(len(real_full_class), size=n_real_show, replace=False)
        plot_window_grid(
            real_full_class[real_idx], f"REAL — {cls_name} [{cls_source}]",
            os.path.join(validate_dir, f"{cls_name}_real.png"))
        plot_window_grid(
            composites_all[:args.n_validate], f"SYNTHETIC (composite) — {cls_name} [{cls_source}]",
            os.path.join(validate_dir, f"{cls_name}_synthetic.png"))

        fd_val = comp_results.get('frechet_distance')
        fd_str = f"{fd_val:.4f}" if fd_val is not None else "N/A"
        print(f"[generate_outputs] {cls_name}: {len(pick)} real vs {len(pick)} synthetic samples, composite Frechet distance {fd_str}.")

    # Overview figure: one randomly drawn real window and the first synthetic
    # composite for every class.
    fig, axes = plt.subplots(num_classes, 2, figsize=(14, 3.2 * num_classes), squeeze=False)
    for cls_idx, cls_name in enumerate(class_names):
        axes[cls_idx, 0].set_title(f"Real — {cls_name} [{class_sources[cls_idx]}]")
        axes[cls_idx, 0].plot(overview_real[cls_idx], color="black")
        axes[cls_idx, 0].grid(True)
        axes[cls_idx, 1].set_title(f"Unified composite — {cls_name} (segment+baseline)")
        axes[cls_idx, 1].plot(all_composite[cls_idx][0], color="crimson", linestyle="--")
        axes[cls_idx, 1].grid(True)
    plt.tight_layout()
    overview_path = os.path.join(out_dir, "ConditionalDiffusionUNet_Unified_Overview.png")
    plt.savefig(overview_path, dpi=150)
    plt.close(fig)
    print(f"[generate_outputs] Unified combined overview saved to {overview_path}")

    combined_path = os.path.join(out_dir, "Synthetic_Unified_AllClasses.mat")
    sio.savemat(combined_path, {
        'synthetic_composite': np.concatenate(all_composite, axis=0),
        'synthetic_segment': np.concatenate(all_synth_segments, axis=0),
        'labels': np.concatenate(all_composite_labels, axis=0),
        'class_names': np.array(class_names, dtype=object),
        'class_sources': np.array(class_sources, dtype=object),
        'seg_len': seg_len,
        'time': np.arange(full_seq_length),
    })
    print(f"[generate_outputs] Unified combined multi-class synthetic dataset saved to {combined_path}")
    print(f"[generate_outputs] Visual validation grids saved to: {validate_dir}")


def main():
    """Pool the NASA and ESA windows, train the unified segment model and generate all per-class outputs."""
    args = build_arg_parser().parse_args()

    cu.set_seed(args.seed)
    device = cu.get_device(args.cpu)
    out_dir = cu.resolve_out_dir(args, __file__)
    print(f"Using device: {device}")

    # Pool the real NASA and ESA windows into one array at the common length.
    data, labels, class_names, class_sources = load_unified_pool(
        args.common_length, args.seed, args.dataset_root,
        esa_max_windows=args.esa_max_per_class or None)
    _, full_seq_length = data.shape
    num_classes = len(class_names)

    # Segment detection runs once per genuinely real window only (no
    # augmented copies mixed in yet), so both the detected segments and the
    # rel_start/rel_len position statistics used for overlay placement are
    # derived purely from real data.
    seg_len_arg = None if args.seg_len == 0 else args.seg_len
    segments, seg_labels, seg_len, position_stats = cu3.extract_anomaly_segments(
        data, labels, class_names, seg_len=seg_len_arg)
    print(f"[main] Extracted anomaly segments: seg_len={seg_len} (full window={full_seq_length}) "
          f"across {num_classes} classes: {list(zip(class_names, class_sources))}")
    for cname, stats in position_stats.items():
        print(f"  {cname}: rel_start={stats['rel_start_mean']:.2f}+/-{stats['rel_start_std']:.2f}, "
              f"rel_len={stats['rel_len_mean']:.2f}")

    # Scarce-class augmentation is applied here, to the short extracted
    # segments, rather than earlier to the full-length windows: cheaper, and
    # keeps `segments`/`data` (used below for real-vs-synthetic comparisons)
    # free of synthetic copies.
    train_segments, train_seg_labels = augment_segments_if_scarce(
        segments, seg_labels, num_classes, args.augment_threshold, args.seed)
    num_samples = train_segments.shape[0]
    print(f"[main] Training set after scarce-class augmentation: {num_samples} segments "
          f"(from {segments.shape[0]} real segments).")

    # Segments are rescaled from [0, 1] to [-1, 1], the range expected by the diffusion process.
    seg_3d = train_segments[:, np.newaxis, :]
    labels_t = torch.tensor(train_seg_labels, dtype=torch.long)
    tensor_data = cu.prepare_tensor_data(seg_3d, device, transform=lambda t: t * 2.0 - 1.0)

    # Inverse-frequency sampling weights so that every class is seen equally
    # often in each epoch, regardless of its number of training segments.
    class_counts = torch.bincount(torch.tensor(train_seg_labels), minlength=num_classes).float()
    sample_weights = (1.0 / class_counts[torch.tensor(train_seg_labels)]).double()

    # Linear noise schedule.
    T = args.timesteps
    beta = torch.linspace(0.0001, 0.02, T, device=device)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)

    # The model, its EMA shadow copy and the optimizer.
    model = ConditionalUNet1D(num_classes=num_classes, base_ch=args.base_ch).to(device)
    ema = EMA(model, decay=args.ema_decay)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Linear warm-up (at most 200 steps, about 5% of training) followed by cosine decay of the learning rate.
    total_steps = args.epochs * math.ceil(num_samples / args.batch_size)
    warmup_steps = max(1, min(200, total_steps // 20))
    warmup = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps)
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    # Mixed precision is disabled outright: float16 autocast overflows on a
    # freshly initialized network for most seeds, and the target GPU has no
    # bfloat16 tensor-core support.
    use_amp = False
    scaler = cu.make_grad_scaler(use_amp)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,} | Classes ({num_classes}): {class_names}")
    print(f"Sources: {class_sources}")
    print(f"\nStarting unified (NASA+ESA) segment-only Conditional Diffusion U-Net training on "
          f"{num_samples} segments across {num_classes} classes...\n")

    for epoch in range(args.epochs):
        model.train()
        # Class-balanced epoch: segments are drawn with replacement according to the inverse-frequency weights.
        indices = torch.multinomial(sample_weights, num_samples, replacement=True)
        epoch_loss = torch.zeros((), device=device)
        num_batches = 0

        for i in range(0, num_samples, args.batch_size):
            batch_idx = indices[i:i + args.batch_size]
            x_0 = cu.to_device(tensor_data[batch_idx], device)
            y = cu.to_device(labels_t[batch_idx], device)
            b_size = x_0.size(0)

            # Classifier-free guidance: the class label is replaced by the
            # null label for a random fraction of the batch.
            drop_mask = torch.rand(b_size, device=device) < args.cfg_dropout
            y_input = y.clone()
            y_input[drop_mask] = model.null_class_idx

            # Forward diffusion: x_t = sqrt(a_bar_t) * x_0 + sqrt(1 - a_bar_t) * noise.
            t = torch.randint(0, T, (b_size,), device=device)
            noise = torch.randn_like(x_0)
            a_bar_t = alpha_bar[t].view(-1, 1, 1)
            x_t = torch.sqrt(a_bar_t) * x_0 + torch.sqrt(1 - a_bar_t) * noise

            optimizer.zero_grad(set_to_none=True)
            with cu.autocast_ctx(device, use_amp):
                predicted_noise = model(x_t, t, y_input)
                loss = nn.functional.mse_loss(predicted_noise, noise)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss ({loss.item()}) at epoch {epoch + 1}, batch starting at "
                    f"sample {i}: training diverged. Stopping instead of continuing for the "
                    f"full schedule with an unrecoverable NaN model.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # Gradient clipping for stability; the EMA copy of the weights is the one saved and sampled.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

            # The loss is accumulated on the device to avoid a host synchronization at every step.
            epoch_loss += loss.detach()
            num_batches += 1

        if (epoch + 1) % 100 == 0 or epoch == 0:
            avg_loss = (epoch_loss / max(num_batches, 1)).item()
            lr_now = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch+1}/{args.epochs}] | Loss: {avg_loss:.6f} | LR: {lr_now:.2e}")

    print("\nUnified segment-only Conditional Diffusion U-Net training completed!\n")

    # The checkpoint stores everything needed to regenerate samples without retraining.
    model_path = os.path.join(out_dir, "ConditionalDiffusionUNet_Unified.pth")
    torch.save({'state_dict': ema.shadow.state_dict(), 'class_names': class_names,
                'class_sources': class_sources, 'seg_len': seg_len,
                'full_seq_length': full_seq_length, 'base_ch': args.base_ch,
                'position_stats': position_stats}, model_path)
    print(f"Model saved to: {model_path}")

    generate_outputs(ema.shadow, args, out_dir, device, data, labels, class_names, class_sources,
                     segments, seg_labels, seg_len, position_stats)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[ConditionalDiffusionUNet_Unified] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
