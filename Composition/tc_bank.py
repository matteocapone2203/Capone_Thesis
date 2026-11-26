"""
Parameter bank of the acquisition chain: one entry per real window of a class.

Per window: detected interval, texture parameters fitted on the whole window,
level and linear trend of the slow component outside the interval (each side),
value range and minimum, and the descriptors of the extracted 250-sample segment
used for pairing. NASA windows are fitted at their native 250-sample
resolution (the running-median kernel is scaled accordingly).
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import bs_common as B
import tc_core as T

NASA_LEN = 250


def native(w, source):
    """Window at native resolution (inverse of the x40 linear resampling for NASA)."""
    if source == "NASA":
        return np.interp(np.linspace(0, 1, NASA_LEN), np.linspace(0, 1, len(w)), w)
    return np.asarray(w, dtype=np.float64)


def side_fit(slow, lo, hi):
    """Level and slope (per sample) of the slow component on the parts before and after [lo, hi]; NaN when a side is shorter than 4 samples."""
    out = []
    for part in (slow[:lo], slow[hi + 1:]):
        if len(part) >= 4:
            t = np.arange(len(part))
            p = np.polyfit(t, part, 1)
            out += [float(p[1]), float(p[0]), float(np.median(part)), float((part - np.polyval(p, t)).std())]
        else:
            out += [np.nan] * 4
    return out


def build(cname):
    """Fit the acquisition-chain parameters on every real window of a class and return them as a table."""
    data, meta = B.pool()
    idx = np.where(meta.cls.values == cname)[0]
    iv_all = np.load(os.path.join(B.HERE, "cache", "intervals.npy"))
    seg_all = np.load(os.path.join(B.HERE, "cache", "segments.npy"))
    source = B.SOURCE[cname]
    scale = NASA_LEN / B.L if source == "NASA" else 1.0
    kernel = max(3, int(round(T.SLOW_KERNEL * scale)) | 1)
    rows = []
    t0 = time.time()
    for k, i in enumerate(idx):
        x = native(data[i], source)
        slow = T.slow_part(x, kernel)
        lo, hi = (np.round(iv_all[i] * scale).astype(int) if source == "NASA" else iv_all[i])
        hi = min(hi, len(x) - 1)
        tex = T.fit_texture(x, slow)
        sides = side_fit(slow, lo, hi)
        base = T.compose_slow(seg_all[i], lo, hi, (sides[0], sides[1], sides[4], sides[5]), len(x), kernel)
        imp = T.fit_impulses(x, base)
        rows.append([*(tex[key] for key in T.TEX_KEYS), *(imp[key] for key in T.IMP_KEYS), lo, hi,
                     float(np.ptp(x)), float(x.min()), float(x.mean()), *sides])
        if k % 500 == 0:
            print(f"  {cname} {k}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
    cols = list(T.TEX_KEYS) + list(T.IMP_KEYS) + ["lo", "hi", "ptp", "min", "mean",
                               "l_level", "l_slope", "l_med", "l_dev", "r_level", "r_slope", "r_med", "r_dev"]
    bank = pd.DataFrame(rows, columns=cols)
    bank["pool_index"] = idx
    bank["channel"] = meta.channel.values[idx]
    bank["mission"] = meta.mission.values[idx]
    feats = T.seg_features(seg_all[idx])
    for c in range(feats.shape[1]):
        bank[f"f{c}"] = feats[:, c]
    extra = T.seg_features_extra(seg_all[idx])
    for c in range(extra.shape[1]):
        bank[f"g{c}"] = extra[:, c]
    bank.to_csv(os.path.join(B.HERE, "cache", f"bank_{cname}{T.BANK_TAG}.csv"), index=False)
    return bank


if __name__ == "__main__":
    for c in (sys.argv[1:] or B.CLASSES):
        b = build(c)
        print(c, len(b), b[list(T.TEX_KEYS)].describe().T[["mean", "50%", "max"]].round(4).to_string(), flush=True)
