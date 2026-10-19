"""
NASA composition on the native sampling grid of the interval.

NASA windows have 250 native samples and are upsampled 40x linearly, so a real
window is piecewise linear with knots every 40 samples. The real 250-sample
segments are the interval of the upsampled window resampled to 250 points; the
anomalous interval holds a median of 134-227 native samples depending on the
class, so a real segment is itself an oversampled piecewise-linear curve. The
adopted composition stretches the generated segment directly to the
full-resolution interval, so every one of its 250 points becomes a knot: the
interval carries more fine detail than the native grid allows when it holds
fewer than 250 native samples (rough interior, Erratic_Behavior) and less when
it holds more.

Here the composite is built at native resolution, as the real windows were:
the generated segment is sampled at the native samples of the interval (the
exact inverse of the segment extraction), the outside part is built at native
resolution, and the window is upsampled with the same linear resampling used
when the windows are loaded.

  N3g   native grid, end values held outside the interval
  N3pg  native grid, background paired with a real window (block bootstrap of
        its native outside increments, as exp7_nasa_outside "paired")

Usage: python exp11_native_grid.py [classes] [methods] [nocnn]
"""
import json
import os
import sys
import time

import numpy as np

import bs_common as B
import exp5_xai as X
import exp7_nasa_outside as N
import nasa_eval as NE

NATIVE = NE.NATIVE


def to_native(i):
    """Native sample index nearest to full-resolution index i."""
    return int(round(i * (NATIVE - 1) / (B.L - 1)))


def native_block(m, base, d, sign, rng, span):
    """m native samples outward from base by block bootstrap of the native increments d (exp7 'paired')."""
    if len(d) == 0 or m == 0:
        return np.full(m, base)
    blk = min(N.BLOCK, len(d))
    steps = []
    while sum(len(s) for s in steps) < m:
        k = rng.integers(len(d) - blk + 1)
        steps.append(d[k:k + blk])
    return base + np.cumsum(np.concatenate(steps)[:m]) * sign * span


def method(ctx, seed, n, allowed, paired, return_iv=False):
    segs = NE.gen_pool(ctx.cname, seed)[:n]
    iv_class = N.class_intervals(ctx.cname)
    iv = iv_class[allowed]
    rng = np.random.default_rng(seed)
    wrng = np.random.default_rng(seed + 211)
    if paired:
        incs = N.window_increments(ctx, iv_class, allowed)
        has_bg = np.flatnonzero([len(d) >= N.BLOCK for d in incs])
    out = np.empty((n, B.L), dtype=np.float32)
    used = np.empty((n, 2), dtype=int)
    for i, s in enumerate(segs):
        lo, hi = iv[rng.integers(len(iv))]
        lo_n, hi_n = to_native(lo), max(to_native(hi), to_native(lo))
        dur = hi_n - lo_n + 1
        y = np.empty(NATIVE)
        # The segment is read at the native samples of the interval only.
        y[lo_n:hi_n + 1] = np.interp(np.linspace(0.0, 1.0, dur), np.linspace(0.0, 1.0, len(s)), s)
        right = NATIVE - hi_n - 1
        if paired:
            span = max(float(np.ptp(y[lo_n:hi_n + 1])), 1e-9)
            d = incs[wrng.choice(has_bg)]
            sign = wrng.choice((-1.0, 1.0))
            y[:lo_n] = native_block(lo_n, y[lo_n], d, -sign, wrng, span)[::-1]
            y[hi_n + 1:] = native_block(right, y[hi_n], d, sign, wrng, span)
        else:
            y[:lo_n] = y[lo_n]
            y[hi_n + 1:] = y[hi_n]
        out[i] = np.clip(NE.upsample(y), 0.0, 1.0)
        used[i] = lo, hi
    return (out, used) if return_iv else out


MODES = {"N3g": False, "N3pg": True}
for _m, _p in MODES.items():
    NE.METHODS[_m] = (lambda p: lambda ctx, s, n, a: method(ctx, s, n, a, p))(_p)


def cnn_eval(classes, methods):
    path = os.path.join(B.HERE, "results", "exp11_native_grid_cnn.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    X.OUT = os.path.join(B.HERE, "exp11_native_grid")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in classes:
        ctx = NE.NCtx(cname)
        iv_class = N.class_intervals(cname)
        for mname in methods:
            key = f"{cname}|{mname}"
            if key in res:
                continue
            t0 = time.time()
            X.CUR = f"{cname}_{mname}"
            rows = []
            for s in X.CNN_SEEDS:
                pick, allowed = NE.split_sets(ctx, s)
                synth, iv_s = method(ctx, s, len(pick), allowed, MODES[mname], return_iv=True)
                r = X.cnn_explain(ctx.real[pick], iv_class[pick], synth, iv_s, s)
                r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
                rows.append(r)
            res[key] = rows
            json.dump(res, open(path, "w"), indent=1)
            print(f"[CNN] {cname:17s} {mname:5s} cnn {np.mean([r['disc'] for r in rows]):.3f}+-{np.std([r['disc'] for r in rows]):.3f} "
                  f"rf {np.mean([r['rf']['disc'] for r in rows]):.3f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Bias", "Drifting", "Erratic_Behavior", "Spikes"]
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "nocnn" else list(MODES)
    tag = "exp11_native_grid_heldout" if NE.SPLIT == "channel" else "exp11_native_grid_default"
    NE.run(classes, methods, tag)
    if "nocnn" not in sys.argv and NE.SPLIT != "channel":
        cnn_eval(classes, methods)
