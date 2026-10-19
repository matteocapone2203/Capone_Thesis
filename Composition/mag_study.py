"""
Magnitude of the ESA events relative to the nominal behaviour of the channel.

The dataset windows are min-max normalized one by one (ESA.m), so the
amplitude of an event relative to the normal variability of its channel is
not visible in them. The raw telemetry of Mission 1 is read back for every
Anomalies and Rare_Events window of the pool, and the excursion inside the
labelled interval is compared with the nominal windows of the same channel
closest in time (Dataset_AI/Nominal, same 10000-sample windows, stride 8000).

Per window:
  ref     median of the window outside the interval when at least 500
          samples are outside, otherwise median of the closest nominal window
  A       largest |x - ref| inside the interval
  r_nom   median over the closest nominal windows of their 0.5-99.5 percentile
          range
  s_nom   median over the same windows of their robust standard deviation
          (1.4826 MAD)
  A/r_nom, A/s_nom, and ptp(window)/r_nom (the range ratio removed by the
  per-window normalization)
Output: results/mag_study.csv and a summary printed per class.
"""
import os
import re

import numpy as np
import pandas as pd

import bs_common as B

RAW = os.path.join(B.cu.DEFAULT_DATASET_ROOT, "ESA-Mission1", "channels")
NOMINAL = os.path.join(B.cu.DEFAULT_DATASET_ROOT, "Dataset_AI", "Nominal")
WIN, STRIDE, N_NEIGH, MIN_OUT = 10000, 8000, 4, 500

_, meta = B.pool()
iv_all = np.load(os.path.join(B.HERE, "cache", "intervals.npy"))
sel = np.flatnonzero((meta.source.values == "ESA") & (meta.mission.values == "M1")
                     & np.isin(meta.cls.values, ["Anomalies", "Rare_Events"]))
nom = {}
for f in os.listdir(NOMINAL):
    m = re.match(r"(channel_\d+)_win_(\d+)\.npy$", f)
    if m:
        nom.setdefault(m.group(1), []).append(int(m.group(2)))
nom = {c: np.array(sorted(v)) for c, v in nom.items()}


def robust_sd(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def seg(x, win):
    s = (win - 1) * STRIDE
    return x[s:s + WIN]


rows = []
channels = meta.channel.values[sel]
for ci, ch in enumerate(sorted(set(channels), key=lambda c: int(c.split("_")[1]))):
    idx = sel[channels == ch]
    if ch not in nom:
        print(ch, "no nominal windows, skipped", flush=True)
        continue
    x = pd.read_csv(os.path.join(RAW, f"{ch}.csv"), usecols=[1], dtype=np.float64, engine="c").values[:, 0]
    nwin = nom[ch]
    for p in idx:
        win = int(meta.win.values[p])
        w = seg(x, win)
        lo, hi = iv_all[p]
        near = nwin[np.argsort(np.abs(nwin - win))[:N_NEIGH]]
        nws = [seg(x, k) for k in near]
        r_nom = float(np.median([np.percentile(v, 99.5) - np.percentile(v, 0.5) for v in nws]))
        s_nom = float(np.median([robust_sd(v) for v in nws]))
        out = np.r_[w[:lo], w[hi + 1:]]
        ref = float(np.median(out)) if len(out) >= MIN_OUT else float(np.median(nws[0]))
        A = float(np.max(np.abs(w[lo:hi + 1] - ref)))
        rows.append(dict(pool=p, cls=meta.cls.values[p], channel=ch, win=win, lo=lo, hi=hi, n_out=len(out),
                         A=A, r_nom=r_nom, s_nom=s_nom, ptp=float(np.ptp(w)), dist=int(np.abs(near[0] - win))))
    print(f"{ch} ({ci + 1}): {len(idx)} windows, {len(x)} samples", flush=True)

df = pd.DataFrame(rows)
eps = 1e-12
df["A_r"] = df.A / np.maximum(df.r_nom, eps)
df["A_s"] = df.A / np.maximum(df.s_nom, eps)
df["ptp_r"] = df.ptp / np.maximum(df.r_nom, eps)
df.to_csv(os.path.join(B.HERE, "results", "mag_study.csv"), index=False)
for c, g in df.groupby("cls"):
    print(f"\n{c}: {len(g)} windows, {g.channel.nunique()} channels")
    print(f"  nominal range zero: {(g.r_nom <= eps).mean():.2f}, nominal robust sd zero: {(g.s_nom <= eps).mean():.2f}")
    for k in ["A_r", "ptp_r"]:
        v = g[k][g.r_nom > eps]
        print(f"  {k}: " + " ".join(f"q{q}={np.quantile(v, q / 100):.3g}" for q in (10, 25, 50, 75, 90)))
    v = g.A_s[g.s_nom > eps]
    print("  A_s: " + " ".join(f"q{q}={np.quantile(v, q / 100):.3g}" for q in (10, 25, 50, 75, 90)))
