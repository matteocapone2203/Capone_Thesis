"""
Acquisition chain over the satellite dynamics (ESA classes).

Variant of the TC composition of tc_eval.py in which the background outside
the anomalous interval keeps the dynamics of the Simulink satellite model
(provapertesi.slx, "Simulation Pointing" export MatlabBaseline_Pointing_V3.mat).
The noiseless body angular velocity w of the export is the physical signal:
for every window an axis and a start are drawn, 1.5 orbital periods are
resampled to the window length, and the chunk is placed outside the interval
of the paired bank window. The acquisition chain (texture of the paired
window) is then applied as in TC.

Methods:
  TCS   side background = linear side fit of the paired window plus the
        satellite chunk, detrended on each side and scaled to the spread of
        the paired window's slow part around that fit (l_dev, r_dev)
  TCS0  side background = satellite chunk only, scaled to the median level
        and to the total spread (trend and deviation) of the paired window's
        slow part on that side; the linear side fits are not used
Both use the generated segments, pairing and texture of TC unchanged.
"""
import os
import sys

import numpy as np
from scipy.io import loadmat

import bs_common as B
import tc_core as T
import tc_eval as E

SAT_PATH = os.path.join(B.TESI, "MatlabBaseline_Pointing_V3.mat")
CYCLES = 1.5
_sat = None


def satellite_signal():
    """Noiseless body angular velocity (samples x 3) of the Simulink export."""
    global _sat
    if _sat is None:
        _sat = loadmat(SAT_PATH)["w"].astype(np.float64)
    return _sat


def sat_chunk(rng, n=B.L):
    """CYCLES orbital periods of one random axis of the satellite signal, from a random start, resampled to n samples."""
    w = satellite_signal()
    sig = w[:, rng.integers(0, w.shape[1])]
    tiled = np.tile(sig, int(np.ceil(CYCLES)) + 1)
    n_slice = int(round(CYCLES * len(sig)))
    start = rng.integers(0, len(tiled) - n_slice + 1)
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, n_slice), tiled[start:start + n_slice])


def _unit(x, detrend):
    """Zero-mean unit-spread version of x, optionally after removing its linear fit; zeros when x is flat."""
    x = np.asarray(x, dtype=np.float64)
    if detrend and len(x) >= 4:
        t = np.arange(len(x))
        x = x - np.polyval(np.polyfit(t, x, 1), t)
    else:
        x = x - x.mean()
    s = x.std()
    return x / s if s > 1e-12 else np.zeros_like(x)


def sat_slow(seg, b, chunk, keep_lines):
    """Slow composite with the segment on [lo, hi] and the satellite chunk outside it."""
    lo, hi, n = int(b.lo), int(b.hi), B.L
    y = T.compose_slow(seg, lo, hi, (b.l_level, b.l_slope, b.r_level, b.r_slope), n)
    for side, sl in (("l", slice(0, lo)), ("r", slice(hi + 1, n))):
        m = sl.stop - sl.start
        level, slope, med, dev = (float(b[f"{side}_{k}"]) for k in ("level", "slope", "med", "dev"))
        if m < 4 or not np.isfinite(level):
            continue
        t = np.arange(m)
        if keep_lines:
            y[sl] = level + slope * t + dev * _unit(chunk[sl], True)
        else:
            amp = np.sqrt(dev ** 2 + (slope * m) ** 2 / 12.0)
            y[sl] = med + amp * _unit(chunk[sl], False)
    return y


def method(ctx, seed, n, allowed, keep_lines):
    """Compose n windows with the acquisition chain applied over the satellite dynamics."""
    rng = np.random.default_rng(seed)
    sat_rng = np.random.default_rng(seed + 101)
    segs = E.segments_for(ctx, seed, n, rng)
    fz = (E.pair_features(segs) - ctx.f_mu) / ctx.f_sd
    cand = np.flatnonzero(allowed)
    out = np.empty((n, B.L), dtype=np.float32)
    for i in range(n):
        d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
        b = ctx.bank.iloc[cand[rng.choice(np.argsort(d)[:E.k_pairing(len(cand))])]]
        y = sat_slow(segs[i], b, sat_chunk(sat_rng), keep_lines)
        tex = {k: float(b[k]) for k in T.TEX_KEYS + T.IMP_KEYS}
        out[i] = E.normalize(T.apply_texture(y, tex, rng), b)
    return out


E.METHODS["TCS"] = lambda ctx, s, n, a: method(ctx, s, n, a, keep_lines=True)
E.METHODS["TCS0"] = lambda ctx, s, n, a: method(ctx, s, n, a, keep_lines=False)

if __name__ == "__main__":
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Anomalies", "Rare_Events", "Comm_Gaps"]
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else ["TCS", "TCS0"]
    tag = sys.argv[3] if len(sys.argv) > 3 else "esa_sat_default"
    E.run(classes, methods, tag)
