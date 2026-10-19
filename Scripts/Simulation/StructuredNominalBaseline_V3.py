"""
Structured-noise nominal-baseline generator built on top of the literal
MATLAB/Simulink export (see MatlabBaselineLoader_V3).

Real Nominal telemetry from both datasets is not simple smooth noise: it
alternates between long flat plateaus (ADC quantization staircases, dead or
saturated channels) and bursts of higher-frequency activity, with the
relative frequency and character of these regimes differing from window to
window. A single homogeneous noise model cannot reproduce this
population-level structure. This module instead draws each window from one
of a small number of qualitatively distinct regimes, applied on top of a
resampled chunk of the Simulink w_est signal: for NASA a "regular"
quantization-staircase regime, a coarser/heavier-smoothed "calm" variant, a
finely-quantized "ramp" regime, a long-plateau "frozen" regime with rare
sparse spikes, and a periodic relaxation-oscillator "sawtooth" regime; for
ESA a wide organic-band "typical" regime, a coarsely-quantized "chaotic"
regime (narrow band with sparse extreme excursions), and a long-plateau
"frozen" regime with a small amount of dither noise reproducing the brief
threshold-crossing bursts seen in real dead/saturated channels. Per-regime
and per-source parameters were fit by matching plateau fraction, mean run
length, normalized diff std and a high/low-band spectral power ratio
against real Nominal windows, both at the population level and by visual
comparison against real samples.
"""
import os

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter1d
from scipy.signal import sawtooth

# The export file sits two levels above this script, in the project root.
_MAT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir,
    "MatlabBaseline_Pointing_V3.mat",
)

# First axis of the estimated angular velocity, loaded once per process.
_cache = None


def _load_w_est():
    """Return the cached w_est signal (first axis, float64), reading the .mat file on first use."""
    global _cache
    if _cache is None:
        data = loadmat(_MAT_PATH)
        _cache = data["w_est"][:, 0].astype(np.float64)
    return _cache


def is_available(source: str = None) -> bool:
    """
    Return True if the literal MATLAB/Simulink export file exists on disk
    and, when `source` is given, a regime mixture is defined for it.
    """
    if not os.path.isfile(_MAT_PATH):
        return False
    if source is not None and source.upper() not in _SOURCE_CONFIG:
        return False
    return True


def _resample(x, target_len):
    """Linearly resample a 1D signal to `target_len` points over the same normalized time axis."""
    xp = np.linspace(0.0, 1.0, len(x))
    xq = np.linspace(0.0, 1.0, target_len)
    return np.interp(xq, xp, x)


def _quantize(x, n_levels):
    """Snap `x` onto `n_levels` equally spaced levels in [0, 1] (the ADC staircase effect); a constant input is returned unchanged."""
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return x.copy()
    q = np.round((x - lo) / (hi - lo) * (n_levels - 1))
    return q / (n_levels - 1)


def _make_continuous(w_est, length, smooth_sigma, extra_noise_std, rng,
                      blue_noise_std=0.0, blue_order=1, spike_prob=0.0, spike_scale=5.0):
    """
    Build a continuous trajectory of the requested length by resampling a
    random contiguous chunk of the Simulink w_est signal, then layering
    optional smoothing, additive Gaussian noise, differenced ("blue"/"violet")
    noise and sparse amplitude spikes on top.
    """
    n_total = len(w_est)
    # Pick a random contiguous chunk (up to 1.5x the requested length, capped
    # by the signal length) and resample it to the target length, then
    # rescale it to [0, 1].
    span = min(n_total, max(length, int(length * 1.5)))
    start = rng.integers(0, n_total - span + 1) if n_total > span else 0
    chunk = w_est[start:start + span]
    sig = _resample(chunk, length)
    sig = (sig - sig.min()) / (sig.max() - sig.min() + 1e-12)
    if smooth_sigma > 0:
        sig = gaussian_filter1d(sig, sigma=smooth_sigma, mode="nearest")
    if extra_noise_std > 0:
        sig = sig + rng.normal(0.0, extra_noise_std, size=length)
    if blue_noise_std > 0:
        # Differencing white noise `blue_order` times shifts its power towards
        # high frequencies; the result is rescaled to the requested std.
        white = rng.normal(0.0, 1.0, size=length + blue_order)
        blue = np.diff(white, n=blue_order)
        blue = blue / (blue.std() + 1e-12) * blue_noise_std
        sig = sig + blue
    if spike_prob > 0:
        # Sparse excursions: each sample is hit independently with probability `spike_prob`.
        mask = rng.random(length) < spike_prob
        if mask.any():
            sig = sig.copy()
            sig[mask] = sig[mask] + rng.normal(0.0, spike_scale, size=int(mask.sum()))
    return sig


def _make_sawtooth(length, period, width, rng, period_jitter=0.1, extra_noise_std=0.0,
                    smooth_sigma=0.0):
    """
    Periodic fast-rise/slow-decay relaxation-oscillator waveform, matching
    the repeating ramp pattern seen in a subset of real NASA Nominal windows
    that a quantized-noise regime alone cannot reproduce.
    """
    # Draw jittered cycle lengths (clipped to +/-50% of the nominal period) and
    # turn them into cycle boundaries, then map every sample to its phase
    # within the cycle it falls in.
    n_cycles = int(np.ceil(length / period)) + 2
    cycle_lengths = period * (1.0 + rng.normal(0.0, period_jitter, size=n_cycles))
    cycle_lengths = np.clip(cycle_lengths, period * 0.5, period * 1.5)
    boundaries = np.concatenate([[0.0], np.cumsum(cycle_lengths)])
    t = np.arange(length, dtype=np.float64)
    phase = np.zeros(length, dtype=np.float64)
    cyc_idx = 0
    for i in range(length):
        while cyc_idx < len(boundaries) - 2 and t[i] >= boundaries[cyc_idx + 1]:
            cyc_idx += 1
        frac = (t[i] - boundaries[cyc_idx]) / (boundaries[cyc_idx + 1] - boundaries[cyc_idx])
        phase[i] = frac * 2 * np.pi
    sig = sawtooth(phase, width=width)
    sig = (sig + 1.0) / 2.0
    if smooth_sigma > 0:
        sig = gaussian_filter1d(sig, sigma=smooth_sigma, mode="nearest")
    if extra_noise_std > 0:
        sig = sig + rng.normal(0.0, extra_noise_std, size=length)
    return sig


def _generate_mixed(w_est, n_windows, length, regimes, weights, rng):
    """
    Population of windows drawn from a mixture of distinct regimes, each
    window independently assigned to one regime according to `weights`, then
    quantized and independently min-max rescaled to [0, 1].
    """
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    windows = np.empty((n_windows, length), dtype=np.float64)
    for i in range(n_windows):
        idx = rng.choice(len(regimes), p=weights)
        cfg = regimes[idx]
        if cfg.get("waveform") == "sawtooth":
            cont = _make_sawtooth(length, cfg.get("period", 200), cfg.get("width", 0.1), rng,
                                   period_jitter=cfg.get("period_jitter", 0.1),
                                   extra_noise_std=cfg.get("extra_noise_std", 0.0),
                                   smooth_sigma=cfg.get("smooth_sigma", 0.0))
        else:
            cont = _make_continuous(w_est, length, cfg.get("smooth_sigma", 0.0),
                                     cfg.get("extra_noise_std", 0.0), rng,
                                     blue_noise_std=cfg.get("blue_noise_std", 0.0),
                                     blue_order=cfg.get("blue_order", 1),
                                     spike_prob=cfg.get("spike_prob", 0.0),
                                     spike_scale=cfg.get("spike_scale", 5.0))
        q = _quantize(cont, cfg["n_levels"])
        dither_std = cfg.get("dither_std", 0.0)
        if dither_std > 0:
            q = q + rng.normal(0.0, dither_std, size=length)
        lo, hi = q.min(), q.max()
        if hi - lo > 1e-9:
            q = (q - lo) / (hi - lo)
        windows[i] = q
    return windows


# NASA regimes, in order: regular quantization staircase, coarse/heavily
# smoothed "calm", finely quantized ramp, long-plateau "frozen" with rare
# spikes, and periodic sawtooth. Smoothing sigmas are in native samples.
NASA_REGIMES = [
    dict(n_levels=8, smooth_sigma=3, blue_noise_std=0.005, blue_order=1),
    dict(n_levels=2, smooth_sigma=30, blue_noise_std=0.005, blue_order=1),
    dict(n_levels=60, smooth_sigma=15, blue_noise_std=0.0),
    dict(n_levels=3, smooth_sigma=60, blue_noise_std=0.0, spike_prob=0.012, spike_scale=3.0),
    dict(waveform="sawtooth", period=55, width=0.1, n_levels=6, smooth_sigma=2.0, extra_noise_std=0.03),
]
# Mixture weights of the NASA regimes (same order; normalized when used).
NASA_WEIGHTS = [0.05, 0.50, 0.33, 0.05, 0.07]

# ESA regimes, in order: wide organic band ("typical"), coarsely quantized
# narrow band with sparse extreme excursions ("chaotic"), and long-plateau
# "frozen" with a small dither.
ESA_REGIMES = [
    dict(n_levels=10, smooth_sigma=150, blue_noise_std=1.3, blue_order=1),
    dict(n_levels=4, smooth_sigma=0, blue_noise_std=1.5, blue_order=2),
    dict(n_levels=3, smooth_sigma=1500, extra_noise_std=0.0005),
]
# Mixture weights of the ESA regimes (same order).
ESA_WEIGHTS = [0.5, 0.25, 0.25]

_SOURCE_CONFIG = {
    "NASA": (NASA_REGIMES, NASA_WEIGHTS),
    "ESA": (ESA_REGIMES, ESA_WEIGHTS),
}

# Window length (samples) at which each source's regime parameters were calibrated.
_NATIVE_LENGTH = {
    "NASA": 250,
    "ESA": 10000,
}


def nominal_window(source: str, seq_length: int, n_windows: int, seed: int = 42,
                    value_range=(0.0, 1.0)) -> np.ndarray:
    """
    Generate `n_windows` nominal telemetry windows of length `seq_length` for
    the given source ('NASA' or 'ESA') using that source's regime mixture,
    each window built by resampling a random chunk of the literal Simulink
    w_est signal and layering the assigned regime's quantization/noise
    parameters on top.

    Every regime's time-scale parameters (smoothing sigma, sawtooth period,
    ...) were fit and validated against real Nominal telemetry at that
    source's native window length, so the mixture is always generated at the
    native length first and only resampled to `seq_length` afterwards if it
    differs (mirroring how real NASA windows are upsampled elsewhere in the
    pipeline to match ESA's common length): generating directly at a much
    larger `seq_length` would make a smoothing sigma expressed in native
    samples negligible relative to the window, turning a calibrated staircase
    regime into near-unstructured high-frequency noise.

    Returns an (n_windows, seq_length) float32 array, min-max normalized per
    window to value_range.
    """
    source = source.upper()
    if source not in _SOURCE_CONFIG:
        raise ValueError(f"Unknown source '{source}'. Expected 'NASA' or 'ESA'.")
    regimes, weights = _SOURCE_CONFIG[source]
    w_est = _load_w_est()
    rng = np.random.default_rng(seed)
    native_length = _NATIVE_LENGTH[source]
    out = _generate_mixed(w_est, n_windows, native_length, regimes, weights, rng)
    if native_length != seq_length:
        resampled = np.empty((n_windows, seq_length), dtype=np.float64)
        for i in range(n_windows):
            resampled[i] = _resample(out[i], seq_length)
        out = resampled
    lo, hi = value_range
    out = out * (hi - lo) + lo
    return out.astype(np.float32)


if __name__ == "__main__":
    # Quick standalone preview: generate a handful of nominal windows per
    # source from the real MATLAB export and plot them to visually check the
    # shape.
    import matplotlib.pyplot as plt
    if not is_available():
        raise SystemExit(f"MATLAB export not found at {_MAT_PATH}; run ExportBaseline_V3.m first.")
    for source, length in [("NASA", 250), ("ESA", 10000)]:
        windows = nominal_window(source, seq_length=length, n_windows=4, seed=0)
        fig, axes = plt.subplots(2, 2, figsize=(10, 6))
        for i, ax in enumerate(axes.flat):
            ax.plot(windows[i])
            ax.set_title(f"{source} structured nominal baseline sample {i}")
            ax.grid(True)
        plt.tight_layout()
        out_path = f"StructuredNominalBaseline_V3_Preview_{source}.png"
        plt.savefig(out_path, dpi=150)
        print(f"Saved preview to {out_path}")
