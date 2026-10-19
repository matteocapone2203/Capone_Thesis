"""
Anomaly-segment extraction and nominal-baseline overlay utilities.

This module supports an alternative generation strategy in which only the
*anomalous* portion of a telemetry window is produced by a generative model,
which is then spliced onto a nominal (fault-free) baseline produced by the
physical simulator, rather than generating an entire window from scratch.
It builds on top of common_utils.py and PhysicalSimulator_V3.py without
modifying either.

Anomaly-segment detection is class-aware because the fault taxonomy classes
correspond to qualitatively different signal shapes:
  - Spikes: isolated impulsive point(s), detected via a robust z-score (MAD)
    on raw values.
  - Erratic_Behavior: a burst of high local variance, detected via a
    rolling-variance test.
  - Bias: a sustained level shift over part of the window, detected via
    rolling-mean deviation from the window's own median.
  - Drifting: a gradual ramp with no discrete outliers, detected via a
    rolling-derivative (slope) test, since flat/nominal segments have
    near-zero slope while a drift does not.
A single fixed-threshold rule applied uniformly across all classes does not
work well: it fails on Drifting (no hard excursions from a smooth ramp) and
over- or under-triggers on Bias. Each per-class detector below returns None
if it finds nothing, and callers fall back first to a generic detector and
then to the whole window, so detection never fails outright on unexpected
input.
"""
import os
import sys

import numpy as np

import common_utils as cu  # noqa: F401  (re-exported for convenience: cu.* still available)

# PhysicalSimulator_V3 lives under Scripts/Simulation/ rather than beside this
# file; registered here (at module-import time) so the deferred import in
# generate_nominal_baseline below resolves regardless of the current working
# directory.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "Simulation"))

MIN_SEGMENT_LEN = 8  # smallest allowed length for a detected "anomaly segment"


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    """Apply a centered moving-average filter of width `win` to `x`, padding the edges by repeating the boundary values."""
    win = max(1, int(win))
    if win == 1:
        return x.copy()
    kernel = np.ones(win) / win
    padded = np.pad(x, (win // 2, win - 1 - win // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(x)]


def _detect_spikes(w: np.ndarray, z_thresh: float = 2.5, pad: int = 3):
    """Detect isolated impulsive outliers using a robust (median/MAD-based) z-score, padded by `pad` samples on each side."""
    med = np.median(w)
    mad = np.median(np.abs(w - med)) + 1e-6
    z = np.abs(w - med) / mad
    idx = np.where(z > z_thresh)[0]
    if len(idx) == 0:
        return None
    return max(0, idx.min() - pad), min(len(w) - 1, idx.max() + pad)


def _detect_bias(w: np.ndarray, win_frac: float = 0.08, thresh_frac: float = 0.20):
    """Detect a sustained level shift: the rolling mean deviates from the window's own median by more than `thresh_frac` of the window's value range."""
    n = len(w)
    win = max(3, int(n * win_frac))
    rm = _smooth(w, win)
    base = np.median(w)
    span = np.ptp(w) + 1e-6
    dev = np.abs(rm - base) / span
    idx = np.where(dev > thresh_frac)[0]
    if len(idx) == 0:
        return None
    return int(idx.min()), int(idx.max())


def _detect_drift(w: np.ndarray, win: int = 15, slope_factor: float = 1.5):
    """Detect a gradual ramp by thresholding the smoothed signal's local derivative against a multiple of its own standard deviation."""
    n = len(w)
    sm = _smooth(w, win)
    deriv = np.gradient(sm)
    thresh = np.std(deriv) * slope_factor + 1e-8
    idx = np.where(np.abs(deriv) > thresh)[0]
    if len(idx) == 0:
        return None
    return int(idx.min()), int(idx.max())


def _detect_erratic(w: np.ndarray, win: int = 15, thresh_factor: float = 1.6):
    """Detect a burst of high local variance via a rolling-variance test against a multiple of the median rolling variance."""
    n = len(w)
    sq = (w - np.mean(w)) ** 2
    rv = _smooth(sq, win)
    base = np.median(rv) + 1e-8
    idx = np.where(rv > base * thresh_factor)[0]
    if len(idx) == 0:
        return None
    return int(idx.min()), int(idx.max())


def _detect_generic(w: np.ndarray, z_thresh: float = 2.0):
    """Fallback detector used when no class-specific detector applies or finds anything: a plain robust z-score outlier test."""
    med = np.median(w)
    mad = np.median(np.abs(w - med)) + 1e-6
    z = np.abs(w - med) / mad
    idx = np.where(z > z_thresh)[0]
    if len(idx) == 0:
        return None
    return int(idx.min()), int(idx.max())


# Registry mapping each fault class to its dedicated detector; any class not
# listed here is handled by the generic detector in detect_anomaly_segment.
_DETECTORS = {
    "Spikes": _detect_spikes,
    "Bias": _detect_bias,
    "Drifting": _detect_drift,
    "Erratic_Behavior": _detect_erratic,
}


def detect_anomaly_segment(window: np.ndarray, fault_class: str, min_len: int = MIN_SEGMENT_LEN):
    """
    Return the (lo, hi) inclusive index bounds of the anomalous sub-interval
    of `window`. Dispatches to the detector registered for `fault_class`,
    falls back to the generic detector if that finds nothing, and finally
    falls back to the whole window if even the generic detector fails.
    The interval is expanded around its center to at least `min_len` samples
    if it would otherwise be too short to be useful.
    """
    w = np.asarray(window, dtype=np.float64).squeeze()
    n = len(w)
    fn = _DETECTORS.get(fault_class, _detect_generic)
    result = fn(w)
    if result is None:
        result = _detect_generic(w)
    if result is None:
        return 0, n - 1
    lo, hi = result
    lo = max(0, int(lo))
    hi = min(n - 1, int(hi))
    if hi - lo + 1 < min_len:
        # Interval too short: re-center it and widen to min_len, clamped to
        # the window bounds.
        center = (lo + hi) // 2
        lo = max(0, center - min_len // 2)
        hi = min(n - 1, lo + min_len - 1)
        lo = max(0, hi - min_len + 1)
    return lo, hi


def extract_anomaly_segments(data: np.ndarray, labels: np.ndarray, class_names: list,
                              seg_len: int = None, min_len: int = MIN_SEGMENT_LEN):
    """
    Detect and extract the anomalous interval of every window in `data`,
    resampled to a common length so the segments can be batched together.

    Arguments:
      data: (N, L) pooled real windows (e.g. from cu.load_all_classes).
      labels: (N,) integer class index into class_names.

    Returns:
      segments: (N, seg_len) float32 array of each window's detected
                anomalous interval, linearly resampled to a common length.
      labels: passed through unchanged.
      seg_len: the common length used (median detected length if not given).
      position_stats: dict mapping class_name to {rel_start_mean,
                       rel_start_std, rel_len_mean} (all expressed as
                       fractions of L), used at generation time to choose
                       where to splice a synthesized segment back into a
                       nominal baseline.
    """
    data = np.asarray(data)
    labels = np.asarray(labels)
    N, L = data.shape

    # Detect the anomalous interval of every window individually.
    intervals = [detect_anomaly_segment(data[i], class_names[labels[i]], min_len=min_len)
                 for i in range(N)]

    if seg_len is None:
        lens = [hi - lo + 1 for lo, hi in intervals]
        seg_len = max(int(np.median(lens)), min_len)

    # Resample each detected interval (which may vary in length) to the
    # common seg_len via linear interpolation, so all segments can be
    # stacked into a single fixed-shape batch.
    segments = np.empty((N, seg_len), dtype=np.float32)
    for i, (lo, hi) in enumerate(intervals):
        seg = data[i, lo:hi + 1]
        if len(seg) == seg_len:
            segments[i] = seg
        else:
            xp = np.linspace(0.0, 1.0, len(seg))
            xq = np.linspace(0.0, 1.0, seg_len)
            segments[i] = np.interp(xq, xp, seg).astype(np.float32)

    # Per-class statistics on where the anomaly tends to start and how long
    # it tends to be, relative to the full window length; used later to
    # place a synthesized segment realistically within a nominal baseline.
    position_stats = {}
    for ci, cname in enumerate(class_names):
        mask = labels == ci
        if not np.any(mask):
            continue
        rel_starts = np.array([intervals[i][0] / L for i in range(N) if mask[i]])
        rel_lens = np.array([(intervals[i][1] - intervals[i][0] + 1) / L for i in range(N) if mask[i]])
        position_stats[cname] = dict(
            rel_start_mean=float(rel_starts.mean()),
            rel_start_std=float(rel_starts.std() + 1e-6),
            rel_len_mean=float(rel_lens.mean()),
        )
    return segments, labels, seg_len, position_stats


def overlay_segment_on_baseline(baseline: np.ndarray, segment: np.ndarray, insert_at: int, blend: int = 6) -> np.ndarray:
    """Splice `segment` into `baseline` at index `insert_at`, linearly crossfading `blend` samples at each edge to avoid a discontinuity."""
    n = len(baseline)
    m = len(segment)
    insert_at = int(np.clip(insert_at, 0, max(0, n - m)))
    out = baseline.copy().astype(np.float32)
    out[insert_at:insert_at + m] = segment

    # Crossfade the boundaries between baseline and segment over `b` samples
    # (bounded by the segment half-length and by the available room on
    # either side) so the splice does not introduce a visible jump.
    b = max(0, min(blend, m // 2, insert_at, n - (insert_at + m)))
    if b > 0:
        ramp = np.linspace(0.0, 1.0, b, dtype=np.float32)
        out[insert_at:insert_at + b] = (1 - ramp) * baseline[insert_at:insert_at + b] + ramp * segment[:b]
        rr = ramp[::-1]
        out[insert_at + m - b:insert_at + m] = rr * baseline[insert_at + m - b:insert_at + m] + (1 - rr) * segment[-b:]
    return out


def generate_nominal_baseline(seq_length: int, n: int, seed: int = 42, value_range=(0.0, 1.0),
                               source: str = None) -> np.ndarray:
    """
    Nominal-baseline source, kept behind this single function so call sites
    never need to know which implementation backs it.

    When `source` ('NASA' or 'ESA') is given, the baseline is built from the
    literal MATLAB/Simulink export reshaped through that source's fitted
    structured-noise regime mixture (StructuredNominalBaseline_V3): each
    window is a resampled chunk of the simulated trajectory passed through a
    mixture of quantization/smoothing/noise regimes fitted to reproduce the
    plateau fraction, run-length, diff-std and spectral structure of real
    Nominal telemetry, so a NASA fault class gets a NASA-shaped background
    and an ESA fault class an ESA-shaped one. If the .mat export is not
    available, falls back to that source's own real Nominal-class windows on
    disk (RealNominalBaseline_V3). With no `source`, or if neither of the
    above applies, falls back to the literal MATLAB/Simulink export without
    source-specific shaping (MatlabBaselineLoader_V3), and finally to the
    Python-parametric approximation (PhysicalSimulator_V3), e.g. on a machine
    without either.
    """
    if source is not None:
        import StructuredNominalBaseline_V3 as structured_baseline
        if structured_baseline.is_available(source):
            return structured_baseline.nominal_window(source, seq_length=seq_length, n_windows=n, seed=seed,
                                                        value_range=value_range)
        import RealNominalBaseline_V3 as real_nominal
        if real_nominal.is_available(source):
            return real_nominal.nominal_window(source, seq_length=seq_length, n_windows=n, seed=seed,
                                                value_range=value_range)
    import MatlabBaselineLoader_V3 as matlab_baseline
    if matlab_baseline.is_available():
        return matlab_baseline.nominal_window(seq_length=seq_length, n_windows=n, seed=seed, value_range=value_range)
    import PhysicalSimulator_V3 as sim
    return sim.nominal_window(seq_length=seq_length, n_windows=n, seed=seed, value_range=value_range)
