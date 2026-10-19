"""
Texture amplitude calibrated on the real roughness of the class.

The peephole diagnosis (exp8_peephole.py) points to the fine texture as the
cue left in two classes: ESA Anomalies windows carry an excess of white noise,
NASA Erratic_Behavior windows a rough interior. Roughness is measured as the
median, over the windows, of the standard deviation of the first differences
relative to the window range. Variants:

  TCSr  ESA chain composition (adopted) with the AR(1) noise spread of the
        paired texture multiplied by a factor a
  N3pr  NASA composition with background paired with a real window (exp7,
        "paired") where the generated segment keeps its local mean (moving
        average of SMOOTH native samples) and a fraction a of the detail
        around it

For every class and seed the factor a is chosen on a grid so that the median
roughness of the synthetic batch equals that of the pairing windows (allowed
set) by linear interpolation; the reference windows are never used. The
evaluation follows exp6/exp7: standard metrics (protocol from TC_SPLIT /
NT_SPLIT) and, unless "nocnn" is given, the raw-window CNN of exp5_xai.py.

Usage: python exp9_texture.py [classes] [nocnn]
"""
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import uniform_filter1d

import bs_common as B
import exp5_xai as X
import exp6_junction as J
import exp7_nasa_outside as N
import nasa_eval as NE
import tc_core as T
import tc_eval as E

GRID = np.round(np.arange(0.0, 1.21, 0.1), 2)
SMOOTH = 5
_apply_texture = T.apply_texture
_gen_pool = NE.gen_pool
FACTORS = {}


def roughness(windows):
    """Median over the non-constant windows of std(first differences) / range."""
    w = np.asarray(windows, dtype=np.float64)
    span = np.ptp(w, axis=1)
    ok = span > 1e-9
    return float(np.median(np.std(np.diff(w[ok], axis=1), axis=1) / span[ok])) if ok.any() else 0.0


def esa_batch(ctx, seed, n, allowed, a, return_iv=False):
    """Adopted ESA composition with the noise spread of the texture scaled by a."""
    T.apply_texture = lambda y, tex, rng: _apply_texture(y, {**tex, "sigma": tex["sigma"] * a}, rng)
    try:
        return J.method(ctx, seed, n, allowed, None, return_iv=return_iv)
    finally:
        T.apply_texture = _apply_texture


def nasa_batch(ctx, seed, n, allowed, a, return_iv=False):
    """NASA composition with paired background and the detail of the generated segment scaled by a."""
    def pool(cname, s):
        p = _gen_pool(cname, s).astype(np.float64)
        lp = uniform_filter1d(p, SMOOTH, axis=1, mode="nearest")
        return (lp + a * (p - lp)).astype(np.float32)
    NE.gen_pool = pool
    try:
        return N.method(ctx, seed, n, allowed, "paired", return_iv=return_iv)
    finally:
        NE.gen_pool = _gen_pool


def calibrate(batch, ctx, seed, n, allowed):
    """Factor on GRID, linearly interpolated, giving the roughness of the pairing windows."""
    target = roughness(ctx.real[allowed])
    r = np.array([roughness(batch(ctx, seed, n, allowed, a)) for a in GRID])
    order = np.argsort(r)
    a = float(np.interp(target, r[order], GRID[order]))
    FACTORS[f"{ctx.cname}|{seed}|{int(allowed.sum())}"] = dict(a=a, target=target, grid=r.tolist())
    return a


def method(ctx, seed, n, allowed, return_iv=False):
    batch = esa_batch if B.SOURCE[ctx.cname] == "ESA" else nasa_batch
    a = calibrate(batch, ctx, seed, n, allowed)
    return batch(ctx, seed, n, allowed, a, return_iv=return_iv)


E.METHODS["TCSr"] = lambda ctx, s, n, a: method(ctx, s, n, a)
NE.METHODS["N3pr"] = lambda ctx, s, n, a: method(ctx, s, n, a)


def cnn_eval(classes):
    path = os.path.join(B.HERE, "results", "exp9_texture_cnn.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    X.OUT = os.path.join(B.HERE, "exp9_texture")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in classes:
        esa = B.SOURCE[cname] == "ESA"
        mname = "TCSr" if esa else "N3pr"
        key = f"{cname}|{mname}"
        if key in res:
            continue
        t0 = time.time()
        X.CUR = f"{cname}_{mname}"
        ctx = E.Ctx(cname) if esa else NE.NCtx(cname)
        iv_real = (np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int) if esa
                   else N.class_intervals(cname))
        rows = []
        for s in X.CNN_SEEDS:
            if esa:
                N_ = len(ctx.real)
                n = min(N_, B.N_MAX)
                pick = np.sort(np.random.default_rng(s).choice(N_, n, replace=False)) if N_ > n else np.arange(N_)
                allowed = np.ones(N_, dtype=bool)
                allowed[pick] = False
            else:
                pick, allowed = NE.split_sets(ctx, s)
            synth, iv_s = method(ctx, s, len(pick), allowed, return_iv=True)
            r = X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)
            r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
            r["rough_real"], r["rough_synth"] = roughness(ctx.real[pick]), roughness(synth)
            rows.append(r)
        res[key] = rows
        json.dump(res, open(path, "w"), indent=1)
        print(f"[CNN] {cname:17s} {mname:4s} cnn {np.mean([r['disc'] for r in rows]):.3f}+-{np.std([r['disc'] for r in rows]):.3f} "
              f"rf {np.mean([r['rf']['disc'] for r in rows]):.3f} rough real {np.mean([r['rough_real'] for r in rows]):.5f} "
              f"synth {np.mean([r['rough_synth'] for r in rows]):.5f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "nocnn" else ["Anomalies", "Erratic_Behavior"]
    held = E.SPLIT == "channel" or NE.SPLIT == "channel"
    tag = "exp9_texture_heldout" if held else "exp9_texture_default"
    esa = [c for c in classes if B.SOURCE[c] == "ESA"]
    nasa = [c for c in classes if B.SOURCE[c] != "ESA"]
    if esa:
        E.run(esa, ["TCSr"], tag + "_esa")
    if nasa:
        NE.run(nasa, ["N3pr"], tag + "_nasa")
    if "nocnn" not in sys.argv and not held:
        cnn_eval(classes)
    with open(os.path.join(B.HERE, "results", tag + "_factors.json"), "w") as f:
        json.dump(FACTORS, f, indent=1)
    for k, v in FACTORS.items():
        print(f"factor {k:32s} a={v['a']:.2f} target {v['target']:.5f}")
