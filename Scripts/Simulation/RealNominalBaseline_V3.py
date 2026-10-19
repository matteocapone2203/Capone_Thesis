"""
Loader for real Nominal-class telemetry windows, used as a dataset-source-
matched nominal baseline instead of a single universal synthetic trace.

Both datasets have real Nominal-class windows on disk that the overlay
pipeline never used: Dataset_SMAP_MSL/Nominal for NASA (250 samples
native) and Dataset_AI/Nominal for ESA (10000 samples native, an exact
match for the common sequence length). A NASA fault class therefore gets
a NASA-shaped background and an ESA fault class an ESA-shaped one, instead
of both sharing one Simulink-derived trace regardless of origin.

Every saved window was already independently min-max normalized to
[0, 1] by the MATLAB export pipeline before being written to disk, so a
window's own local min/max carries no relation to any other window's.
nominal_window() therefore draws exactly one real window per output
baseline and resamples it whole to seq_length, rather than concatenating
several distinct windows end to end: splicing independently-normalized
windows together would join unrelated local ranges and introduce an
arbitrary level jump at every seam, which does not occur in genuine
telemetry.
"""
import glob
import os
import numpy as np

import common_utils as cu

# Folder of real Nominal-class windows for each dataset source.
_NOMINAL_DIRS = {
    "NASA": os.path.join(cu.DEFAULT_DATASET_ROOT, "Dataset_SMAP_MSL", "Nominal"),
    "ESA": os.path.join(cu.DEFAULT_DATASET_ROOT, "Dataset_AI", "Nominal"),
}

# Sorted list of .npy paths per source, filled on first use to avoid repeated directory scans.
_cache = {}


def is_available(source: str) -> bool:
    """Return True if real Nominal-class windows exist on disk for `source` ('NASA' or 'ESA')."""
    d = _NOMINAL_DIRS.get(source.upper())
    return d is not None and os.path.isdir(d) and bool(glob.glob(os.path.join(d, "*.npy")))


def _paths(source: str) -> list:
    """Return the sorted list of Nominal-window files for `source`, scanning the folder only once."""
    source = source.upper()
    if source not in _cache:
        d = _NOMINAL_DIRS[source]
        _cache[source] = sorted(glob.glob(os.path.join(d, "*.npy")))
    return _cache[source]


def nominal_window(source: str, seq_length: int, n_windows: int, seed: int = 42,
                    value_range=(0.0, 1.0)) -> np.ndarray:
    """
    Generate `n_windows` nominal telemetry windows of length `seq_length`
    by drawing one real Nominal-class window per output window (with
    replacement) from the given dataset `source` and resampling it to
    seq_length, matching the interface of MatlabBaselineLoader_V3.nominal_window
    and PhysicalSimulator_V3.nominal_window.

    Returns an (n_windows, seq_length) float32 array, rescaled per window
    to value_range (the source windows are already saved in [0, 1] by the
    MATLAB export, so this is a no-op when value_range is left at its
    default).
    """
    source = source.upper()
    paths = _paths(source)
    if not paths:
        raise FileNotFoundError(
            f"No real Nominal windows found for {source} at {_NOMINAL_DIRS[source]}")

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(paths), size=n_windows, replace=len(paths) < n_windows)

    xq = np.linspace(0.0, 1.0, seq_length)
    out = np.empty((n_windows, seq_length), dtype=np.float32)
    for i, idx in enumerate(chosen):
        raw = np.load(paths[idx]).squeeze().astype(np.float32)
        if len(raw) != seq_length:
            xp = np.linspace(0.0, 1.0, len(raw))
            raw = np.interp(xq, xp, raw).astype(np.float32)
        out[i] = raw

    lo, hi = value_range
    w_min = out.min(axis=1, keepdims=True)
    w_max = out.max(axis=1, keepdims=True)
    span = np.clip(w_max - w_min, 1e-8, None)
    out = (out - w_min) / span * (hi - lo) + lo
    return out.astype(np.float32)


if __name__ == "__main__":
    # Quick standalone preview: generate a handful of nominal windows from
    # real telemetry for both sources and plot them to visually check the shape.
    import matplotlib.pyplot as plt
    for source in ("NASA", "ESA"):
        if not is_available(source):
            print(f"Skipping {source}: no real Nominal windows found at {_NOMINAL_DIRS[source]}")
            continue
        windows = nominal_window(source, seq_length=10000, n_windows=4, seed=0)
        fig, axes = plt.subplots(2, 2, figsize=(10, 6))
        for i, ax in enumerate(axes.flat):
            ax.plot(windows[i])
            ax.set_title(f"{source} real nominal baseline sample {i}")
            ax.grid(True)
        plt.tight_layout()
        out_path = f"RealNominalBaseline_V3_Preview_{source}.png"
        plt.savefig(out_path, dpi=150)
        print(f"Saved preview to {out_path}")
