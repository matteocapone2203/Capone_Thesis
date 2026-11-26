"""
Background and acquisition-chain parameters of every relabeled ESA Mission 1
window, and the window descriptors used by the long-run comparison.

Per window (normalized units of the dataset window):
  background  level, slope and spread around the line of the slow part
              (tc_core.slow_part), fitted on the samples outside every labeled
              interval of the channel; NaN when fewer than MIN_FREE samples
              are outside
  texture     tc_core.fit_texture and fit_impulses on the same samples
  features    mean, std, range, lag-1 and lag-100 autocorrelation of the window
  overlap     correlation between the last 2000 samples of the window and the
              first 2000 of the next one (NaN when either part is flat or the
              next window does not start STRIDE samples later)

Output: longrun/cache/real_M1_params.csv
Usage:  python real_params.py [workers]
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import tc_core as T  # noqa: E402

CACHE = os.path.join(HERE, "cache")
META = os.path.join(os.path.dirname(HERE), "relabel", "Dataset_AI_relabel_M1", "metadata.csv")
WINDOW, STRIDE = 10000, 8000
MIN_FREE = 500
FEATURES = ["mean", "std", "range", "acf1", "acf100"]


def features(x):
    """Window descriptors of the long-run comparison (rows of x)."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    out = np.zeros((len(x), len(FEATURES)))
    for i, w in enumerate(x):
        z = w - w.mean()
        v = (z * z).mean()
        out[i, :3] = w.mean(), np.sqrt(v), np.ptp(w)
        if v > 1e-16:
            out[i, 3] = (z[:-1] * z[1:]).mean() / v
            out[i, 4] = (z[:-100] * z[100:]).mean() / v
    return out


def overlap_corr(a, b):
    """Correlation of the overlapping parts of two consecutive windows."""
    x, y = a[STRIDE:], b[:WINDOW - STRIDE]
    if x.std() < 1e-8 or y.std() < 1e-8:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def free_mask(start, iv):
    """Samples of the window at `start` outside every labeled interval (iv: rows u0, u1)."""
    m = np.ones(WINDOW, dtype=bool)
    for u0, u1 in iv:
        a, b = int(np.floor(u0 - start)), int(np.ceil(u1 - start))
        if b >= 0 and a < WINDOW:
            m[max(a, 0):min(b, WINDOW - 1) + 1] = False
    return m


def background_fit(x, mask):
    """Level, slope, spread around the line of the slow part on the free samples, and the slow part."""
    slow = T.slow_part(x)
    if mask.sum() < MIN_FREE:
        return (np.nan, np.nan, np.nan), slow
    t = np.flatnonzero(mask)
    p = np.polyfit(t, slow[t], 1)
    return (float(p[1]), float(p[0]), float((slow[t] - np.polyval(p, t)).std())), slow


def channel_rows(args):
    """Background and chain parameters of the windows of one channel."""
    ch, d, iv = args
    rows, prev = [], None
    d = d.sort_values("Window")
    for r in d.itertuples():
        x = np.load(r.Filename).astype(np.float64).ravel()
        x = np.nan_to_num(x)
        start = r.StartSample - 1
        mask = free_mask(start, iv)
        (level, slope, dev), slow = background_fit(x, mask)
        row = dict(channel=ch, window=r.Window, start=start, label=r.Label, visible=int(r.Visible),
                   free=float(mask.mean()), level=level, slope=slope, dev=dev, ptp=float(np.ptp(x)))
        if mask.sum() >= MIN_FREE:
            row.update(T.fit_texture(x, slow, mask))
            row.update(T.fit_impulses(x, np.where(mask, slow, x)))
        row.update(dict(zip(FEATURES, features(x)[0])))
        if prev is not None:
            rows[-1]["overlap"] = overlap_corr(prev[1], x) if start - prev[0] == STRIDE else np.nan
        rows.append(row)
        prev = (start, x)
    return rows


def main():
    """Compute the parameters of every Mission 1 channel in parallel and write the table."""
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    m = pd.read_csv(META, usecols=["Filename", "Channel", "Window", "StartSample", "Label", "Visible"])
    ev = pd.read_csv(os.path.join(CACHE, "real_M1_events.csv"))
    jobs = [(ch, d, ev.loc[ev.channel == ch, ["u0", "u1"]].values) for ch, d in m.groupby("Channel", sort=False)]
    # Longest channels first, so that the workers finish together.
    jobs.sort(key=lambda j: -len(j[1]))
    rows, t0 = [], time.time()
    with Pool(workers) as p:
        for k, r in enumerate(p.imap_unordered(channel_rows, jobs)):
            rows += r
            print(f"{k + 1:3d}/{len(jobs)} {r[0]['channel']:12s} {len(r):5d} windows {time.time() - t0:6.0f}s", flush=True)
    out = pd.DataFrame(rows).sort_values(["channel", "window"])
    out.to_csv(os.path.join(CACHE, "real_M1_params.csv"), index=False)
    print(f"{len(out)} windows, background fitted on {np.isfinite(out.level).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
