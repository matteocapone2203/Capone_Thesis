"""
Junction between generated segment and background in the ESA chain composition.

In the acquisition chain over the satellite dynamics (tc_sat, side fits kept)
the background on each side of the interval comes from the paired real window
and the slow part of the generated segment is placed between them, so the
step at each junction is whatever the two levels happen to give. Variants:

  TCS   adopted composition (reference)
  TCSj  each side background is shifted by a constant so that the step at the
        junction (median of the K samples inside minus median of the K samples
        outside the interval) equals the step of the paired real window
  TCSt  same correction, applied with an exponential taper of length TAU
        samples from the junction, so the side level far from it is unchanged
  TCSjs TCSj followed by a monotone transform of the window that keeps its
        minimum, maximum and median and sets its standard deviation to that of
        the paired real window
  TCSq  each side background is shifted so that the junction steps follow the
        distribution of the real steps of the class: the step magnitudes of the
        batch are mapped by rank onto the real quantiles, with their sign, so
        the largest synthetic steps (level changes at the interval start, as
        in the real heavy tail) are kept large while the typical step shrinks

The satellite dynamics on the sides are not altered beyond a constant offset
(TCSj) or a smooth additive ramp (TCSt). Every variant is evaluated with the
standard metrics (tc_eval.run, protocol from TC_SPLIT) and, unless the
argument "nocnn" is given, with the raw-window CNN of exp5_xai.py (seeds 0-2,
default protocol only).

Usage: python exp6_junction.py [classes] [methods] [nocnn]
"""
import json
import os
import sys
import time

import numpy as np

import bs_common as B
import exp5_xai as X
import tc_core as T
import tc_eval as E
import tc_sat as S

K = 20
TAU = 300.0


def junction_steps(x, lo, hi):
    """Signed steps at the two junctions: inside minus outside on the left, outside minus inside on the right (NaN if absent)."""
    n = len(x)
    out = [np.nan, np.nan]
    k = min(K, lo, hi - lo + 1)
    if k >= 1:
        out[0] = float(np.median(x[lo:lo + k]) - np.median(x[lo - k:lo]))
    k = min(K, n - 1 - hi, hi - lo + 1)
    if k >= 1:
        out[1] = float(np.median(x[hi + 1:hi + 1 + k]) - np.median(x[hi + 1 - k:hi + 1]))
    return out


def match_junctions(y, w, lo, hi, taper, tgt=None):
    """Shift the side backgrounds of the slow composite y so that its junction steps equal those of the real window w (or tgt)."""
    y = y.copy()
    cur = junction_steps(y, lo, hi)
    tgt = junction_steps(np.asarray(w, dtype=np.float64), lo, hi) if tgt is None else tgt
    if np.isfinite(cur[0]) and np.isfinite(tgt[0]):
        d = np.arange(lo)[::-1] + 1.0
        y[:lo] += (cur[0] - tgt[0]) * (np.exp(-(d - 1) / TAU) if taper else 1.0)
    if np.isfinite(cur[1]) and np.isfinite(tgt[1]):
        d = np.arange(len(y) - hi - 1) + 1.0
        y[hi + 1:] += (tgt[1] - cur[1]) * (np.exp(-(d - 1) / TAU) if taper else 1.0)
    return y


def match_std(z, target, iters=40):
    """
    Monotone transform keeping minimum, maximum and median of z: the distance
    from the median, relative to the distance of the extreme on that side, is
    raised to the power g, with g found by bisection so that the standard
    deviation equals target.
    """
    z = np.asarray(z, dtype=np.float64)
    lo, hi, med = z.min(), z.max(), float(np.median(z))
    if hi - lo < 1e-12 or z.std() < 1e-12 or target <= 0:
        return z
    half = np.where(z >= med, max(hi - med, 1e-12), max(med - lo, 1e-12))
    u = (z - med) / half

    def f(g):
        """Power transform around the median with exponent g."""
        return med + np.sign(u) * np.abs(u) ** g * half

    a, b = np.log(0.2), np.log(5.0)
    # The standard deviation decreases as g grows.
    for _ in range(iters):
        m = 0.5 * (a + b)
        if f(np.exp(m)).std() > target:
            a = m
        else:
            b = m
    return f(np.exp(0.5 * (a + b)))


def quantile_targets(ctx, seed, n, allowed):
    """
    Target junction steps of the 'quantile' mode: the steps of the adopted
    slow composites (same random streams as method) are mapped, by the rank of
    their magnitude within the batch, onto the quantiles of the step magnitudes
    of the real allowed windows of the class, keeping their sign.
    """
    rng = np.random.default_rng(seed)
    sat_rng = np.random.default_rng(seed + 101)
    segs = E.segments_for(ctx, seed, n, rng)
    fz = (E.pair_features(segs) - ctx.f_mu) / ctx.f_sd
    cand = np.flatnonzero(allowed)
    cur = np.empty((n, 2))
    for i in range(n):
        d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
        j = cand[rng.choice(np.argsort(d)[:E.k_pairing(len(cand))])]
        b = ctx.bank.iloc[j]
        y = S.sat_slow(segs[i], b, S.sat_chunk(sat_rng), True)
        cur[i] = junction_steps(y, int(b.lo), int(b.hi))
        tex = {k: float(b[k]) for k in T.TEX_KEYS + T.IMP_KEYS}
        # The texture draws are repeated so that the random streams stay aligned with method.
        T.apply_texture(y, tex, rng)
    real = np.array([junction_steps(ctx.real[j].astype(np.float64), int(ctx.bank.lo.iloc[j]), int(ctx.bank.hi.iloc[j]))
                     for j in cand]).ravel()
    real = np.sort(np.abs(real[np.isfinite(real)]))
    ok = np.isfinite(cur)
    mag = np.abs(cur[ok])
    rank = (np.argsort(np.argsort(mag)) + 0.5) / len(mag)
    tgt = np.full_like(cur, np.nan)
    tgt[ok] = np.sign(cur[ok]) * np.quantile(real, rank)
    return tgt


def method(ctx, seed, n, allowed, mode, return_iv=False):
    """tc_sat.method with side fits kept; mode None (adopted), 'shift' or 'taper' for the junction correction, 'shift_std' adds the spread match, 'quantile' maps the steps onto the real step distribution."""
    tgt = quantile_targets(ctx, seed, n, allowed) if mode == "quantile" else None
    rng = np.random.default_rng(seed)
    sat_rng = np.random.default_rng(seed + 101)
    segs = E.segments_for(ctx, seed, n, rng)
    fz = (E.pair_features(segs) - ctx.f_mu) / ctx.f_sd
    cand = np.flatnonzero(allowed)
    out = np.empty((n, B.L), dtype=np.float32)
    iv = np.empty((n, 2), dtype=int)
    for i in range(n):
        d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
        j = cand[rng.choice(np.argsort(d)[:E.k_pairing(len(cand))])]
        b = ctx.bank.iloc[j]
        lo, hi = int(b.lo), int(b.hi)
        y = S.sat_slow(segs[i], b, S.sat_chunk(sat_rng), True)
        if mode == "quantile":
            y = match_junctions(y, None, lo, hi, taper=False, tgt=tgt[i])
        elif mode:
            y = match_junctions(y, ctx.real[j], lo, hi, taper=mode == "taper")
        tex = {k: float(b[k]) for k in T.TEX_KEYS + T.IMP_KEYS}
        out[i] = E.normalize(T.apply_texture(y, tex, rng), b)
        if mode == "shift_std":
            out[i] = match_std(out[i], float(ctx.real[j].std()))
        iv[i] = lo, hi
    return (out, iv) if return_iv else out


MODES = {"TCS": None, "TCSj": "shift", "TCSt": "taper", "TCSjs": "shift_std", "TCSq": "quantile"}
for _m, _mode in MODES.items():
    E.METHODS[_m] = (lambda md: lambda ctx, s, n, a: method(ctx, s, n, a, md))(_mode)


def cnn_eval(classes, methods):
    """CNN discriminator evaluation of the listed classes and methods, cached in a JSON file."""
    path = os.path.join(B.HERE, "results", "exp6_junction_cnn.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    X.OUT = os.path.join(B.HERE, "exp6_junction")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in classes:
        ctx = E.Ctx(cname)
        N = len(ctx.real)
        iv_real = np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
        for mname in methods:
            key = f"{cname}|{mname}"
            if key in res:
                continue
            t0 = time.time()
            X.CUR = f"{cname}_{mname}"
            rows = []
            for s in X.CNN_SEEDS:
                n = min(N, B.N_MAX)
                pick = np.sort(np.random.default_rng(s).choice(N, n, replace=False)) if N > n else np.arange(N)
                allowed = np.ones(N, dtype=bool)
                allowed[pick] = False
                synth, iv_s = method(ctx, s, n, allowed, MODES[mname], return_iv=True)
                r = X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)
                r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
                r["steps_real"] = np.nanmedian(np.abs([junction_steps(w, *iv) for w, iv in zip(ctx.real[pick], iv_real[pick])]) /
                                               np.ptp(ctx.real[pick], axis=1, keepdims=True).clip(1e-9), axis=0).tolist()
                r["steps_synth"] = np.nanmedian(np.abs([junction_steps(w, *iv) for w, iv in zip(synth, iv_s)]) /
                                                np.ptp(synth, axis=1, keepdims=True).clip(1e-9), axis=0).tolist()
                rows.append(r)
            res[key] = rows
            json.dump(res, open(path, "w"), indent=1)
            ms = np.mean([r["mass_synth"] for r in rows], axis=0) / np.maximum(np.mean([r["len_synth"] for r in rows], axis=0), 1e-9)
            print(f"[CNN] {cname:12s} {mname:5s} cnn {np.mean([r['disc'] for r in rows]):.3f}+-{np.std([r['disc'] for r in rows]):.3f} "
                  f"rf {np.mean([r['rf']['disc'] for r in rows]):.3f} enrich out/border/in {np.round(ms, 2)} "
                  f"step synth {np.round(np.mean([r['steps_synth'] for r in rows], axis=0), 3)} "
                  f"real {np.round(np.mean([r['steps_real'] for r in rows], axis=0), 3)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Anomalies", "Rare_Events", "Comm_Gaps"]
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else list(MODES)
    tag = "exp6_junction_heldout" if E.SPLIT == "channel" else "exp6_junction_default"
    E.run(classes, methods, tag)
    if "nocnn" not in sys.argv and E.SPLIT != "channel":
        cnn_eval(classes, methods)
