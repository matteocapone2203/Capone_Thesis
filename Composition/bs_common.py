"""Shared helpers of the background study: cached data, evaluation protocol and plotting."""
import contextlib
import io
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TESI = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TESI, "Scripts", "Diffusion"))
sys.path.insert(0, os.path.join(TESI, "Scripts", "Utils"))
sys.path.insert(0, os.path.join(TESI, "Scripts", "Simulation"))
sys.path.insert(0, os.path.join(TESI, "Archive", "Diagnostica", "PrimitiveFaults"))
import common_utils as cu  # noqa: E402

CLASSES = ["Bias", "Drifting", "Erratic_Behavior", "Spikes", "Anomalies", "Comm_Gaps", "Rare_Events"]
SOURCE = {c: ("NASA" if i < 4 else "ESA") for i, c in enumerate(CLASSES)}
SEEDS = tuple(range(6))
N_MAX = 400
L = 10000

_pool = None


def pool():
    """Cached pool (N, 10000) and its metadata table."""
    global _pool
    if _pool is None:
        _pool = (np.load(os.path.join(HERE, "cache", "pool.npy"), mmap_mode="r"),
                 pd.read_csv(os.path.join(HERE, "cache", "pool_meta.csv")))
    return _pool


def real_class(cname):
    """Real windows of a class and their metadata rows."""
    data, meta = pool()
    idx = np.where(meta.cls.values == cname)[0]
    return np.asarray(data[idx]), meta.iloc[idx].reset_index(drop=True)


def nominal(source):
    """Real Nominal windows of a source at native length and their metadata."""
    return (np.load(os.path.join(HERE, "cache", f"nominal_{source}.npy")),
            pd.read_csv(os.path.join(HERE, "cache", f"nominal_{source}.csv")))


def metrics(real, synth, seed):
    """[Frechet distance, ACF MAD, discriminative score, TSTR MAE] of the standard evaluation, console output silenced."""
    with contextlib.redirect_stdout(io.StringIO()):
        r = cu.evaluate_synthetic_quality(real, synth, label="x", seed=seed)
    fd = r["frechet_distance"] if r["frechet_distance"] is not None else float("nan")
    ds = r["discriminative_score"] if r["discriminative_score"] is not None else float("nan")
    ts = r["tstr"]["tstr_mae"] if r["tstr"] is not None else float("nan")
    return [fd, r["acf_mad"], ds, ts]


def evaluate(real, synth_fn, seeds=SEEDS):
    """
    Standard protocol: for every seed, n = min(N, 400) synthetic windows from
    synth_fn(n, seed) against n real windows drawn with that seed. Returns
    mean and standard deviation over the seeds of the four metrics.
    """
    vals = []
    for s in seeds:
        n = min(len(real), N_MAX)
        rng = np.random.default_rng(s)
        r = real[np.sort(rng.choice(len(real), n, replace=False))] if len(real) > n else real
        vals.append(metrics(r, synth_fn(n, s), s))
    v = np.array(vals, dtype=float)
    return np.nanmean(v, axis=0), np.nanstd(v, axis=0)


def grid(windows, title, path, n_cols=6, color="#2c3e50", spans=None, sub=None):
    """Grid of individually plotted windows, optionally with a shaded interval per window."""
    n = len(windows)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 1.55 * n_rows), squeeze=False)
    for i in range(n_rows * n_cols):
        ax = axes[i // n_cols][i % n_cols]
        ax.set_xticks([])
        ax.tick_params(labelsize=6)
        if i >= n:
            ax.axis("off")
            continue
        ax.plot(windows[i], lw=0.6, color=color)
        if spans is not None and spans[i] is not None:
            ax.axvspan(spans[i][0], spans[i][1], color="#f4d03f", alpha=0.35, lw=0)
        if sub is not None:
            ax.set_title(sub[i], fontsize=6.5)
        ax.set_xlim(0, len(windows[i]))
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=80)
    plt.close(fig)
