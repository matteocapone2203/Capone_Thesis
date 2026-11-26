"""
Spike-preserving stretch of the segment onto the interval.

tc_core.segment_slow stretches the 250-sample slow part of a segment onto the
interval by linear interpolation. An isolated excursion of one segment sample
(frequent at the interval start of the ESA windows, where a single sample
drops to the bottom of the range) then becomes a triangle as wide as the
stretch factor (about 40 samples for a full-window interval), while in the
real window it lasts one sample. The local level step at the interval ends
measures the effect: with its own segment and parameters, the median step of
the rebuilt Anomalies windows is 13% of the range, against 0.5% in the real
windows.

The running median of segment_slow pads the segment with its edge values, so
an excursion on the first or last sample is its own median and is never
recognized as an excursion. In the variant SP the running median uses mirror
padding, and the isolated excursions (samples kept as excursions whose
neighbours are not) are left out of the interpolation, which uses the running
median there, and are written back as single samples at their stretched
position. Wider excursions and the rest of the slow part are
stretched as before. The variant replaces tc_core.segment_slow, so it applies
to every composition built on compose_slow (TC, TCS, TCSn, REC).

In the compositions with a generated segment the dominant edge step has a
different origin: the levels of the paired window just outside the interval
need not match the ends of the generated segment. Two corrections are
compared:
  anchoring      after the side composition, each side is shifted so that its
                 local level next to the interval meets the local level of the
                 segment end, minus a step drawn from the real steps of the
                 class ("real") or minus nothing ("zero");
  edge pairing   among the kNN candidates of the pairing, only the share KEEP
                 whose outside levels are closest to the segment ends is kept.

Methods: REC and TCSn with the original stretch (as in exp10_noise and
tc_eval) and with SP (RECsp, TCSnsp); TCSn with SP and anchoring (TCSna0
zero step, TCSna real step); TCSn with SP and edge pairing (TCSne2 keeps
half the candidates, TCSne4 a quarter). The level step at the interval ends
of the real and composed windows is also reported ("steps").

Usage: python exp22_edges.py [classes] [methods] [nocnn] [tag=<suffix>]
       python exp22_edges.py steps [classes]
       python exp22_edges.py simexport | simcompare <class>   (run_tc_chain check of SP)
"""
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import median_filter

import bs_common as B
import exp10_noise as NZ
import tc_core as T
import tc_eval as E
import tc_sat as S

_orig = T.segment_slow
STEP_W = 20


def segment_slow_sp(segment, dur, keep=4.0, slow_kernel=T.SLOW_KERNEL):
    """Stretch a segment onto the interval while keeping its spikes at their original width."""
    s = np.asarray(segment, dtype=np.float64)
    if dur < 2 * len(s):
        return _orig(segment, dur, keep, slow_kernel)
    kernel = max(T.SEG_KERNEL, int(round(slow_kernel * len(s) / max(dur, 1))) | 1)
    # Mirror padding: with "nearest" padding an excursion on the first or last sample is its own running median.
    m = median_filter(s, size=min(kernel, len(s) | 1), mode="mirror")
    r = s - m
    spread = 1.4826 * np.median(np.abs(r))
    big = np.abs(r) > max(keep * spread, 1e-3 * max(float(np.ptp(s)), 1e-12))
    iso = big & ~np.r_[False, big[:-1]] & ~np.r_[big[1:], False]
    base = np.where(big & ~iso, s, m)
    y = np.interp(np.linspace(0.0, 1.0, dur), np.linspace(0.0, 1.0, len(s)), base)
    idx = np.flatnonzero(iso)
    y[np.round(idx * (dur - 1) / (len(s) - 1)).astype(int)] = s[idx]
    return y


def edge_jumps(x, lo, hi, w=STEP_W):
    """Signed level steps (inside minus outside) at the interval ends; zero where a side is shorter than w."""
    jl = np.median(x[lo:lo + w]) - np.median(x[lo - w:lo]) if w <= lo else 0.0
    jr = np.median(x[hi + 1 - w:hi + 1]) - np.median(x[hi + 1:hi + 1 + w]) if hi + 1 + w <= len(x) else 0.0
    return jl, jr


_jumps = {}


def real_jumps(cname, real, bank):
    """Edge jumps of the real windows of a class, cached per class."""
    if cname not in _jumps:
        _jumps[cname] = np.array([edge_jumps(real[j].astype(np.float64), int(bank.lo[j]), int(bank.hi[j]))
                                  for j in range(len(real))])
    return _jumps[cname]


def anchored_sat_slow(jumps):
    """
    tc_sat.sat_slow with every side shifted so that its local level at the
    interval end differs from the one of the segment by the signed step of the
    paired real window (zero step when `jumps` is None). Slope, satellite
    chunk and the levels inside the interval are unchanged.
    """
    def sat_slow(seg, b, chunk, keep_lines):
        """Slow segment with the saturation bounds of the bank applied."""
        y = _sat_slow(seg, b, chunk, keep_lines)
        lo, hi, n = int(b.lo), int(b.hi), len(y)
        jl, jr = (0.0, 0.0) if jumps is None else jumps[b.name]
        w = min(STEP_W, hi - lo + 1)
        if lo >= 4:
            v = min(STEP_W, lo)
            y[:lo] += np.median(y[lo:lo + w]) - jl - np.median(y[lo - v:lo])
        if n - hi - 1 >= 4:
            v = min(STEP_W, n - hi - 1)
            y[hi + 1:] += np.median(y[hi + 1 - w:hi + 1]) - jr - np.median(y[hi + 1:hi + 1 + v])
        return y
    return sat_slow


_sat_slow = S.sat_slow


def variant(fn, sp, anchor=None):
    """Runs fn with the spike-preserving stretch (sp) and the side anchoring (None, "zero" or "real")."""
    def run(ctx, *a, **k):
        """Evaluation loop with the edge-preserving slow segment."""
        T.segment_slow = segment_slow_sp if sp else _orig
        if anchor:
            S.sat_slow = anchored_sat_slow(real_jumps(ctx.cname, ctx.real, ctx.bank) if anchor == "real" else None)
        try:
            return fn(ctx, *a, **k)
        finally:
            T.segment_slow, S.sat_slow = _orig, _sat_slow
    return run


def _tcsn(c, s, n, a, return_iv=False):
    """Composition with resampled chain noise and the toggle stage enabled."""
    return NZ.method(c, s, n, a, NZ.MODES["TCSn"], return_iv=return_iv)


_outside = {}


def outside_levels(ctx):
    """Local level of every bank window just outside its interval (left, right; NaN where the side is shorter than STEP_W)."""
    if ctx.cname not in _outside:
        v = np.full((len(ctx.real), 2), np.nan)
        for j in range(len(ctx.real)):
            x, lo, hi = ctx.real[j].astype(np.float64), int(ctx.bank.lo[j]), int(ctx.bank.hi[j])
            if lo >= STEP_W:
                v[j, 0] = np.median(x[lo - STEP_W:lo])
            if hi + 1 + STEP_W <= len(x):
                v[j, 1] = np.median(x[hi + 1:hi + 1 + STEP_W])
        _outside[ctx.cname] = v
    return _outside[ctx.cname]


def segment_edges(segs):
    """Levels of the generated segments at their two ends (mirror-padded running median, robust to one-sample glitches)."""
    m = median_filter(np.asarray(segs, dtype=np.float64), size=(1, T.SEG_KERNEL), mode="mirror")
    return np.column_stack([m[:, 0], m[:, -1]])


def edge_pairing(keep):
    """
    Pairing of exp10_noise.window_parts in which the paired window is drawn
    among the `keep` share of the k nearest candidates (descriptor distance,
    as before) whose levels just outside the interval are closest to the
    segment ends, so that the sides of the paired window continue the segment
    without moving them.
    """
    def window_parts(ctx, seed, n, allowed, scaled, outside=False):
        """Window parts with the pairing that keeps the window edges."""
        rng = np.random.default_rng(seed)
        sat_rng = np.random.default_rng(seed + 101)
        nrng = np.random.default_rng(seed + 307)
        segs = E.segments_for(ctx, seed, n, rng)
        fz = (E.pair_features(segs) - ctx.f_mu) / ctx.f_sd
        ends, out_lv = segment_edges(segs), outside_levels(ctx)
        cand = np.flatnonzero(allowed)
        k = E.k_pairing(len(cand))
        parts = []
        for i in range(n):
            d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
            near = cand[np.argsort(d)[:k]]
            mis = np.nansum(np.abs(out_lv[near] - ends[i]), axis=1)
            near = near[np.argsort(mis, kind="stable")[:max(1, int(round(keep * k)))]]
            j = near[rng.integers(len(near))]
            b = ctx.bank.iloc[j]
            y = S.sat_slow(segs[i], b, S.sat_chunk(sat_rng), True)
            tex = {kk: float(b[kk]) for kk in T.TEX_KEYS + T.IMP_KEYS}
            runs = NZ.calm_residual(ctx, j, outside)
            noise = None
            if runs:
                noise = NZ.resampled_noise(runs, B.L, nrng)
                if scaled and noise.std() > 1e-12:
                    noise = noise / noise.std() * tex["sigma"]
            parts.append((y, tex, noise, b))
        return parts, rng
    return window_parts


def paired_on_edges(keep, sp=True):
    """Composition whose pairing prefers real windows with similar edge jumps."""
    def run(ctx, s, n, a, return_iv=False):
        """Evaluation loop with the edge pairing."""
        old = NZ.window_parts
        NZ.window_parts = edge_pairing(keep)
        try:
            return variant(_tcsn, sp)(ctx, s, n, a, return_iv=return_iv)
        finally:
            NZ.window_parts = old
    return run


VARIANTS = {"REC": (E.method_rec, False, None), "RECsp": (E.method_rec, True, None),
            "TCSn": (_tcsn, False, None), "TCSnsp": (_tcsn, True, None),
            "TCSna0": (_tcsn, True, "zero"), "TCSna": (_tcsn, True, "real")}
METHODS = {}
for _m, (_f, _sp, _an) in VARIANTS.items():
    METHODS[_m] = E.METHODS[_m] = variant(_f, _sp, _an)
# Edge-aware pairing: the paired window is drawn among the half or the quarter of the k nearest candidates.
METHODS["TCSne2"] = E.METHODS["TCSne2"] = paired_on_edges(0.5)
METHODS["TCSne4"] = E.METHODS["TCSne4"] = paired_on_edges(0.25)


def steps(x, lo, hi, w=STEP_W):
    """Absolute local level steps at the interval ends (median of w samples on each side), relative to the range."""
    span = max(float(np.ptp(x)), 1e-12)
    out = []
    if w <= lo:
        out.append(abs(np.median(x[lo:lo + w]) - np.median(x[lo - w:lo])) / span)
    if hi + 1 + w <= len(x):
        out.append(abs(np.median(x[hi + 1:hi + 1 + w]) - np.median(x[hi + 1 - w:hi + 1])) / span)
    return out


def step_report(classes):
    """Summary of the edge-jump statistics of real and synthetic windows per class."""
    res = {}
    for cname in classes:
        ctx = E.Ctx(cname)
        pick, allowed = NZ.default_split(ctx, 0)
        lohi = ctx.bank[["lo", "hi"]].values.astype(int)
        real = np.concatenate([steps(ctx.real[p].astype(float), *lohi[p]) for p in pick])
        res[f"{cname}|real"] = np.quantile(real, [.5, .75, .9]).tolist()
        for mname in METHODS:
            if mname.startswith("REC"):
                w, iv = METHODS[mname](ctx, 0, len(pick), allowed), lohi[pick]
            else:
                w, iv = METHODS[mname](ctx, 0, len(pick), allowed, return_iv=True)
            v = np.concatenate([steps(w[i].astype(float), *iv[i]) for i in range(len(w))])
            res[f"{cname}|{mname}"] = np.quantile(v, [.5, .75, .9]).tolist()
        for k, q in res.items():
            if k.startswith(cname):
                print(f"{k:24s} step q50 {q[0]:.4f} q75 {q[1]:.4f} q90 {q[2]:.4f}", flush=True)
    json.dump(res, open(os.path.join(B.HERE, "results", "exp22_steps.json"), "w"), indent=1)


def cnn_eval(classes, methods):
    """CNN discriminator evaluation of the listed classes and methods, cached in a JSON file."""
    import exp5_xai as X
    path = os.path.join(B.HERE, "results", "exp22_edges_cnn.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    X.OUT = os.path.join(B.HERE, "exp22_edges")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in classes:
        ctx = E.Ctx(cname)
        iv_real = np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
        for mname in methods:
            key = f"{cname}|{mname}"
            if key in res or mname.startswith("REC"):
                continue
            X.CUR = f"{cname}_{mname}"
            rows = []
            for s in X.CNN_SEEDS:
                pick, allowed = NZ.default_split(ctx, s)
                synth, iv_s = METHODS[mname](ctx, s, len(pick), allowed, return_iv=True)
                r = X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)
                r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
                rows.append(r)
            res[key] = rows
            json.dump(res, open(path, "w"), indent=1)
            print(f"[CNN] {cname:12s} {mname:7s} cnn {np.mean([r['disc'] for r in rows]):.3f}+-{np.std([r['disc'] for r in rows]):.3f}",
                  flush=True)


def simexport(cname, n=60):
    """Inputs of run_tc_chain (seed 0, first n reference windows) with the original and the SP stretch."""
    import scipy.io as sio
    ctx = E.Ctx(cname)
    pick, allowed = NZ.default_split(ctx, 0)
    for sp in (False, True):
        T.segment_slow = segment_slow_sp if sp else _orig
        try:
            parts, rng = NZ.window_parts(ctx, 0, len(pick), allowed, *NZ.MODES["TCSn"])
        finally:
            T.segment_slow = _orig
        slow, imp, par, ptp, py, iv = [], [], [], [], [], []
        for i, (y, tex, noise, b) in enumerate(parts[:n]):
            im = T.impulses(B.L, tex, rng)
            sigma = tex["sigma"] if noise is None else 0.0
            drive = im + (noise if noise is not None else 0.0)
            phase, qoff = rng.uniform(0, 2 * np.pi), rng.random() * tex["q"]
            slow.append(y); imp.append(drive); ptp.append(b.ptp); iv.append([int(b.lo), int(b.hi)])
            par.append([sigma, tex["phi"], tex["per_a"], tex["per_p"], phase,
                        tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                        tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                        tex["q"], qoff, 1000 + 10 * i])
            base = {**{k: tex[k] for k in T.TEX_KEYS}, "sigma": sigma}
            py.append(E.normalize(T.apply_texture(y + drive, base, rng), b))
        tag = f"sp{int(sp)}_{cname}"
        sim = os.path.join(B.HERE, "simulink")
        sio.savemat(os.path.join(sim, f"io_{tag}.mat"),
                    dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), ptp=np.array(ptp)[:, None]))
        np.save(os.path.join(sim, f"py_{tag}.npy"), np.array(py, dtype=np.float32))
        np.save(os.path.join(sim, f"iv_{tag}.npy"), np.array(iv))
        print("exported", tag, len(slow), "windows", flush=True)


def simcompare(cname):
    """Python and Simulink chain outputs of the two stretches: per-window agreement and interval-end steps."""
    import scipy.io as sio
    sim = os.path.join(B.HERE, "simulink")
    res = {}
    for sp in (0, 1):
        tag = f"sp{sp}_{cname}"
        py = np.load(os.path.join(sim, f"py_{tag}.npy")).astype(float)
        sl = sio.loadmat(os.path.join(sim, f"out_{tag}.mat"))["out"].astype(float)
        iv = np.load(os.path.join(sim, f"iv_{tag}.npy"))
        st = {name: np.concatenate([steps(w[i], *iv[i]) for i in range(len(w))]) for name, w in (("python", py), ("simulink", sl))}
        fp, fs = B.cu.extract_features(py.astype(np.float32)), B.cu.extract_features(sl.astype(np.float32))
        res[tag] = dict(step_q50_python=float(np.median(st["python"])), step_q50_simulink=float(np.median(st["simulink"])),
                        std_rel_diff=float(np.median(np.abs(fp[:, 1] - fs[:, 1]) / np.maximum(fp[:, 1], 1e-9))),
                        lag1_abs_diff=float(np.median(np.abs(fp[:, 5] - fs[:, 5]))),
                        slow_corr=float(np.median([np.corrcoef(a, b)[0, 1] for a, b in zip(py, sl)])))
        print(tag, {k: round(v, 4) for k, v in res[tag].items()}, flush=True)
    json.dump(res, open(os.path.join(B.HERE, "results", f"exp22_simulink_{cname}.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1:2] in (["simexport"], ["simcompare"]):
        (simexport if sys.argv[1] == "simexport" else simcompare)(sys.argv[2])
        sys.exit()
    if sys.argv[1:2] == ["steps"]:
        step_report(sys.argv[2].split(",") if len(sys.argv) > 2 else ["Anomalies", "Rare_Events", "Comm_Gaps"])
        sys.exit()
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Anomalies", "Rare_Events", "Comm_Gaps"]
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "nocnn" else list(METHODS)
    tag = "exp22_edges_heldout" if E.SPLIT == "channel" else "exp22_edges_default"
    tag += next((a[4:] for a in sys.argv if a.startswith("tag=")), "")
    E.run(classes, methods, tag)
    if "nocnn" not in sys.argv and E.SPLIT != "channel":
        cnn_eval(classes, methods)
