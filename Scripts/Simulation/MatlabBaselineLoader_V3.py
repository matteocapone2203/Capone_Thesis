"""
Loader for the literal MATLAB/Simulink nominal-baseline export.

Reads MatlabBaseline_Pointing_V3.mat (produced by ExportBaseline_V3.m,
which runs the "Simulation Pointing" configuration of provapertesi.slx over
one full orbital period with no fault injected) and exposes a
nominal_window() function with the same interface as
PhysicalSimulator_V3.nominal_window, so it acts as a drop-in replacement
for the Python-parametric approximation once the export file is present.

The estimated angular velocity w_est (rather than the noiseless true
angular velocity w) is used as the nominal-telemetry analogue, since it
already includes the same representative sensor bias and noise that the
Python-parametric approximation added synthetically on top of a
closed-form signal.

The exported .mat covers exactly one orbital period. Windows requesting
more than one period's worth of samples (cycles_per_window > 1) are drawn
from a tiled (repeated) copy of the signal rather than by wrapping indices
modulo the array length, since the tracking response is only genuinely
periodic once past its initial transient near t=0; concatenation keeps
that transient at just one point in the tiled signal instead of
reintroducing it at every wrap boundary.
"""
import os
import numpy as np
from scipy.io import loadmat

# The export file sits two levels above this script, in the project root.
_MAT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir,
    "MatlabBaseline_Pointing_V3.mat",
)

# Lazily loaded contents of the .mat file, so the file is read at most once per process.
_cache = None


def _load():
    """Return the cached export contents, reading the .mat file on first use."""
    global _cache
    if _cache is None:
        data = loadmat(_MAT_PATH)
        _cache = {"w_est": data["w_est"]}
    return _cache


def is_available() -> bool:
    """Return True if the literal MATLAB/Simulink export file exists on disk."""
    return os.path.isfile(_MAT_PATH)


def nominal_window(seq_length: int, n_windows: int, cycles_per_window: float = 1.5,
                    axis: int = 0, seed: int = 42, value_range=(0.0, 1.0)) -> np.ndarray:
    """
    Generate `n_windows` nominal telemetry windows of length `seq_length` by
    resampling `cycles_per_window` orbital periods' worth of consecutive
    samples (starting at a random offset per window) from the literal
    MATLAB/Simulink w_est signal, matching the interface and
    cycles_per_window convention of PhysicalSimulator_V3.nominal_window.

    Returns an (n_windows, seq_length) float32 array, min-max normalized
    per window to value_range.
    """
    signal = _load()["w_est"][:, axis % 3]
    n_total = len(signal)

    n_reps = int(np.ceil(cycles_per_window)) + 1
    tiled = np.tile(signal, n_reps)
    n_slice = max(2, int(round(cycles_per_window * n_total)))
    max_start = len(tiled) - n_slice

    rng = np.random.default_rng(seed)
    xq = np.linspace(0.0, 1.0, seq_length)

    out = np.empty((n_windows, seq_length), dtype=np.float32)
    for i in range(n_windows):
        start = rng.integers(0, max_start + 1)
        window = tiled[start:start + n_slice]
        xp = np.linspace(0.0, 1.0, n_slice)
        out[i] = np.interp(xq, xp, window).astype(np.float32)

    lo, hi = value_range
    w_min = out.min(axis=1, keepdims=True)
    w_max = out.max(axis=1, keepdims=True)
    span = np.clip(w_max - w_min, 1e-8, None)
    out = (out - w_min) / span * (hi - lo) + lo
    return out.astype(np.float32)


if __name__ == "__main__":
    # Quick standalone preview: generate a handful of nominal windows from
    # the real MATLAB export and plot them to visually check the shape.
    import matplotlib.pyplot as plt
    if not is_available():
        raise SystemExit(f"MATLAB export not found at {_MAT_PATH}; run ExportBaseline_V3.m first.")
    windows = nominal_window(seq_length=250, n_windows=4, seed=0)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for i, ax in enumerate(axes.flat):
        ax.plot(windows[i])
        ax.set_title(f"MATLAB nominal baseline sample {i}")
        ax.grid(True)
    plt.tight_layout()
    out_path = "MatlabBaselineLoader_V3_Preview.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved preview to {out_path}")
