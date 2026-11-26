"""
Chain parameters generated per generated segment instead of copied from one paired window.

In the adopted ESA composition every synthetic window takes all its chain
parameters (interval, background, range, noise, toggles, impulses, period,
quantizer) from a single real window, drawn among the k nearest to the segment
in descriptor space. Here the parameters are split into independent groups and
every group is drawn from its own window among the same k nearest neighbours,
so that the parameter set of a synthetic window is a new combination,
conditioned on the segment, rather than a copy of a real one:

  geometry  lo, hi, side levels and slopes, ptp (background and normalization)
  noise     sigma, phi and the calm residual of exp10_noise
  toggles   rho, amp, lam, abs, lvl (up and down)
  impulses  imp_* (up and down)
  period    per_a, per_p
  quantizer q

  TCSg   groups drawn independently among the k nearest neighbours
  TCSgj  as TCSg with multiplicative jitter (log-normal, JIT) on the continuous
         amplitudes (sigma, toggle amplitudes, impulse amplitudes, per_a, q) and
         on per_p

The noise is the resampled residual of exp10_noise (method TCSn). The share of
distinct parameter sets is reported as a measure of copying.

Usage: python exp12_params.py [classes] [methods] [nocnn]
"""
import json
import os
import sys
import time

import numpy as np

import bs_common as B
import exp10_noise as NZ
import exp5_xai as X
import tc_core as T
import tc_eval as E
import tc_sat as S

GROUPS = {
    "noise": ["sigma", "phi"],
    "toggles": ["rho_up", "amp_up", "lam_up", "abs_up", "lvl_up", "rho_dn", "amp_dn", "lam_dn", "abs_dn", "lvl_dn"],
    "impulses": list(T.IMP_KEYS),
    "period": ["per_a", "per_p"],
    "quantizer": ["q"],
}
JITTER_KEYS = ["sigma", "amp_up", "amp_dn", "imp_a_up", "imp_amax_up", "imp_a_dn", "imp_amax_dn", "per_a", "per_p", "q"]
JIT = 0.15


def method(ctx, seed, n, allowed, jitter=False, return_iv=False, return_src=False):
    """Compose n windows with chain parameters drawn per segment instead of copied from one paired window."""
    rng = np.random.default_rng(seed)
    sat_rng = np.random.default_rng(seed + 101)
    nrng = np.random.default_rng(seed + 307)
    grng = np.random.default_rng(seed + 401)
    segs = E.segments_for(ctx, seed, n, rng)
    fz = (E.pair_features(segs) - ctx.f_mu) / ctx.f_sd
    cand = np.flatnonzero(allowed)
    k = E.k_pairing(len(cand))
    out = np.empty((n, B.L), dtype=np.float32)
    iv = np.empty((n, 2), dtype=int)
    src = np.empty((n, 1 + len(GROUPS)), dtype=int)
    for i in range(n):
        d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
        near = cand[np.argsort(d)[:k]]
        j = near[rng.integers(len(near))]
        b = ctx.bank.iloc[j]
        y = S.sat_slow(segs[i], b, S.sat_chunk(sat_rng), True)
        tex = {kk: float(b[kk]) for kk in T.TEX_KEYS + T.IMP_KEYS}
        src[i, 0] = j
        jn = j
        for g, (name, keys) in enumerate(GROUPS.items()):
            jg = near[grng.integers(len(near))]
            src[i, 1 + g] = jg
            bg = ctx.bank.iloc[jg]
            tex.update({kk: float(bg[kk]) for kk in keys})
            if name == "noise":
                jn = jg
        if jitter:
            for kk in JITTER_KEYS:
                tex[kk] *= float(np.exp(grng.normal(0.0, JIT)))
            tex["lvl_up"], tex["lvl_dn"] = min(tex["lvl_up"], 1.0), min(tex["lvl_dn"], 1.0)
        runs = NZ.calm_residual(ctx, jn)
        if runs:
            noise = NZ.resampled_noise(runs, B.L, nrng)
            if jitter:
                noise = noise * tex["sigma"] / max(float(ctx.bank.sigma.iloc[jn]), 1e-12) if ctx.bank.sigma.iloc[jn] > 0 else noise
            w = T.apply_texture(y + noise, {**tex, "sigma": 0.0}, rng)
        else:
            w = T.apply_texture(y, tex, rng)
        out[i] = E.normalize(w, b)
        iv[i] = int(b.lo), int(b.hi)
    res = (out,)
    if return_iv:
        res += (iv,)
    if return_src:
        res += (src,)
    return res if len(res) > 1 else out


MODES = {"TCSg": False, "TCSgj": True}
for _m, _j in MODES.items():
    E.METHODS[_m] = (lambda jj: lambda ctx, s, n, a: method(ctx, s, n, a, jj))(_j)


def copy_share(cname):
    """Share of synthetic windows whose chain parameters all come from one real window (adopted: 1)."""
    ctx = E.Ctx(cname)
    pick, allowed = NZ.default_split(ctx, 0)
    _, src = method(ctx, 0, len(pick), allowed, False, return_src=True)
    same = (src == src[:, :1]).all(axis=1).mean()
    combos = len({tuple(r) for r in src}) / len(src)
    print(f"{cname:12s} all groups from one window {same:.3f}  distinct parameter sets {combos:.3f}")


def cnn_eval(classes, methods):
    """CNN discriminator evaluation of the listed classes and methods, cached in a JSON file."""
    path = os.path.join(B.HERE, "results", "exp12_params_cnn.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    X.OUT = os.path.join(B.HERE, "exp12_params")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in classes:
        ctx = E.Ctx(cname)
        iv_real = np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
        for mname in methods:
            key = f"{cname}|{mname}"
            if key in res:
                continue
            t0 = time.time()
            X.CUR = f"{cname}_{mname}"
            rows = []
            for s in X.CNN_SEEDS:
                pick, allowed = NZ.default_split(ctx, s)
                synth, iv_s = method(ctx, s, len(pick), allowed, MODES[mname], return_iv=True)
                r = X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)
                r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
                rows.append(r)
            res[key] = rows
            json.dump(res, open(path, "w"), indent=1)
            print(f"[CNN] {cname:12s} {mname:6s} cnn {np.mean([r['disc'] for r in rows]):.3f}+-{np.std([r['disc'] for r in rows]):.3f} "
                  f"rf {np.mean([r['rf']['disc'] for r in rows]):.3f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["copies"]:
        for c in ["Anomalies", "Rare_Events", "Comm_Gaps"]:
            copy_share(c)
        sys.exit()
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Anomalies", "Rare_Events", "Comm_Gaps"]
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "nocnn" else list(MODES)
    tag = "exp12_params_heldout" if E.SPLIT == "channel" else "exp12_params_default"
    E.run(classes, methods, tag)
    if "nocnn" not in sys.argv and E.SPLIT != "channel":
        cnn_eval(classes, methods)
