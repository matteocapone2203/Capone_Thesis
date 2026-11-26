"""
Fine noise of generated segments against real segments, and the effect of simple
smoothing filters applied after generation.

Roughness of a segment: standard deviation of the residual after a running median
of width 5 (removes steps and slow parts, keeps the sample-to-sample jitter).
Edge keeping: median of the largest absolute one-sample step, so that a filter that
removes the jitter by also blurring the steps of the real shapes is visible.

Real reference: segments of the excluded half of split 0. Generated: pools of the
model with the other-domain segments and of the split-0 model. No file is
overwritten; results go to cross_domain/tables/denoise_probe.csv.

Usage: python denoise_probe.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, BS)
import bs_common as B  # noqa: E402
import exp18_retrain as R18  # noqa: E402

POOLS = {"other domains added": os.path.join(BS, "cross_domain_retrain", "pools_xd0"),
         "NASA and ESA only": os.path.join(BS, "cache", "retrain", "pools_ch0")}
FILTERS = {
    "none": lambda x: x,
    "median 5": lambda x: median_filter(x, size=(1, 5), mode="nearest"),
    "median 9": lambda x: median_filter(x, size=(1, 9), mode="nearest"),
    "Savitzky-Golay 11": lambda x: savgol_filter(x, 11, 2, axis=1, mode="interp"),
    "median 5 + Savitzky-Golay 7": lambda x: savgol_filter(median_filter(x, size=(1, 5), mode="nearest"), 7, 2,
                                                           axis=1, mode="interp"),
}


def roughness(x):
    """Fine roughness: spread of the residual after a running median of width five."""
    return np.std(x - median_filter(x, size=(1, 5), mode="nearest"), axis=1)


def max_step(x):
    """Largest absolute step between consecutive samples of each segment."""
    return np.max(np.abs(np.diff(x, axis=1)), axis=1)


def main():
    """Compare fine noise of real and generated segments, before and after simple filters."""
    _, meta = B.pool()
    seg = np.load(os.path.join(BS, "cache", "segments.npy"))
    rows = []
    for cname in B.CLASSES:
        idx = np.flatnonzero(meta.cls.values == cname)
        real = seg[idx[R18.excluded(cname, "ch0")]].astype(np.float64)
        rows.append(dict(Class=cname, Source="real, excluded channels", Filter="none", Segments=len(real),
                         Roughness=float(np.median(roughness(real))), MaxStep=float(np.median(max_step(real)))))
        for source, folder in POOLS.items():
            g = np.concatenate([np.load(os.path.join(folder, f"pool_{cname}_{s}.npy")) for s in B.SEEDS])
            g = g[np.random.default_rng(0).permutation(len(g))[:1500]].astype(np.float64)
            for fname, f in FILTERS.items():
                if source != "other domains added" and fname != "none":
                    continue
                y = np.clip(f(g), 0, 1)
                rows.append(dict(Class=cname, Source=source, Filter=fname, Segments=len(y),
                                 Roughness=float(np.median(roughness(y))), MaxStep=float(np.median(max_step(y)))))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    df.to_csv(os.path.join(HERE, "tables", "denoise_probe.csv"), index=False, encoding="utf-8")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df.round(4))


if __name__ == "__main__":
    main()
