"""
Noise of the ESA acquisition chain resampled from real residuals.

The peephole diagnosis (exp8_peephole.py) and the texture calibration
(exp9_texture.py) indicate that the form, not the amount, of the Gaussian
AR(1) noise of the chain is what separates the synthetic Anomalies windows.
In this variant the AR(1) noise is replaced by a block bootstrap of the calm
residual of the paired real window:

  residual  window minus its running median (kernel T.SLOW_KERNEL), minus the
            fitted sinusoid when the window has a periodic component
  calm      samples whose residual stays within the toggle threshold of
            tc_core.fit_texture (no toggles, impulses or sharp event samples),
            over the whole window as for the AR(1) fit of the bank
  noise     contiguous calm blocks of BLOCK samples drawn at random positions
            and concatenated to the window length; windows without a calm run
            of BLOCK samples keep the AR(1) noise

The rest of the chain (periodic component, toggles, impulses, quantizer) and
the composition (tc_sat background, pairing, normalization) are those of the
adopted method (exp6_junction.method, mode None). In Simulink the resampled
noise enters through the impulse input of tc_chain (From Workspace) with
sigma set to zero, so the model is unchanged (see export_simulink).

  TCSn   resampled noise, raw amplitude of the paired residual
  TCSns  resampled noise rescaled to the AR(1) spread sigma of the paired window
  TCSno  as TCSn with the residual taken outside the interval only (most
         ESA intervals span the whole window, so few windows qualify)

Usage: python exp10_noise.py [classes] [methods] [nocnn]
       python exp10_noise.py simulink <class>     (export for run_tc_chain)
       python exp10_noise.py compare <class>      (Python vs Simulink output)
"""
import json
import os
import sys
import time

import numpy as np
import scipy.io as sio

import bs_common as B
import exp5_xai as X
import tc_core as T
import tc_eval as E
import tc_sat as S

BLOCK = 200
_resid = {}


def calm_residual(ctx, j, outside=False):
    """Calm residual runs (list of arrays) of real window j of the class, optionally outside its interval only."""
    key = (ctx.cname, j, outside)
    if key in _resid:
        return _resid[key]
    x = ctx.real[j].astype(np.float64)
    b = ctx.bank.iloc[j]
    lo, hi = int(b.lo), int(b.hi)
    r = x - T.slow_part(x)
    if b.per_a > 0 and b.per_p > 0:
        r = r - T.sinusoid_fit(r, b.per_p)
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    thr = max(5.0 * max(mad, T.noise_spread(x)), 0.02 * float(np.ptp(x)), 1e-12)
    calm = np.abs(r) <= thr
    if outside:
        calm[lo:hi + 1] = False
    starts, ends = T._spans(calm)
    runs = [r[s:e] - np.mean(r[s:e]) for s, e in zip(starts, ends) if e - s >= BLOCK]
    _resid[key] = runs
    return runs


def resampled_noise(runs, n, rng):
    """Block bootstrap of the calm runs to n samples (blocks of BLOCK samples, each centered)."""
    out, k = np.empty(n), 0
    lens = np.array([len(r) - BLOCK + 1 for r in runs], dtype=float)
    p = lens / lens.sum()
    while k < n:
        r = runs[rng.choice(len(runs), p=p)]
        s = rng.integers(len(r) - BLOCK + 1)
        blk = r[s:s + BLOCK]
        m = min(BLOCK, n - k)
        out[k:k + m] = blk[:m] - blk.mean()
        k += m
    return out


def window_parts(ctx, seed, n, allowed, scaled, outside=False):
    """Slow composite, texture parameters, resampled noise (None when unavailable) and bank row of every window."""
    rng = np.random.default_rng(seed)
    sat_rng = np.random.default_rng(seed + 101)
    nrng = np.random.default_rng(seed + 307)
    segs = E.segments_for(ctx, seed, n, rng)
    fz = (E.pair_features(segs) - ctx.f_mu) / ctx.f_sd
    cand = np.flatnonzero(allowed)
    parts = []
    for i in range(n):
        d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
        j = cand[rng.choice(np.argsort(d)[:E.k_pairing(len(cand))])]
        b = ctx.bank.iloc[j]
        y = S.sat_slow(segs[i], b, S.sat_chunk(sat_rng), True)
        tex = {k: float(b[k]) for k in T.TEX_KEYS + T.IMP_KEYS}
        runs = calm_residual(ctx, j, outside)
        noise = None
        if runs:
            noise = resampled_noise(runs, B.L, nrng)
            if scaled and noise.std() > 1e-12:
                noise = noise / noise.std() * tex["sigma"]
        parts.append((y, tex, noise, b))
    return parts, rng


def method(ctx, seed, n, allowed, mode=(False, False), return_iv=False):
    """Compose n synthetic windows with chain noise resampled from real residuals."""
    parts, rng = window_parts(ctx, seed, n, allowed, *mode)
    out = np.empty((n, B.L), dtype=np.float32)
    iv = np.empty((n, 2), dtype=int)
    for i, (y, tex, noise, b) in enumerate(parts):
        if noise is not None:
            # The resampled residual takes the place of the AR(1) noise; the other chain stages are unchanged.
            w = T.apply_texture(y + noise, {**tex, "sigma": 0.0}, rng)
        else:
            w = T.apply_texture(y, tex, rng)
        out[i] = E.normalize(w, b)
        iv[i] = int(b.lo), int(b.hi)
    return (out, iv) if return_iv else out


MODES = {"TCSn": (False, False), "TCSns": (True, False), "TCSno": (False, True)}
for _m, _md in MODES.items():
    E.METHODS[_m] = (lambda md: lambda ctx, s, n, a: method(ctx, s, n, a, md))(_md)


def default_split(ctx, s):
    """Default split of the real windows of a class: evaluation subset and the windows allowed for pairing."""
    N = len(ctx.real)
    n = min(N, B.N_MAX)
    pick = np.sort(np.random.default_rng(s).choice(N, n, replace=False)) if N > n else np.arange(N)
    allowed = np.ones(N, dtype=bool)
    allowed[pick] = False
    return pick, allowed


def cnn_eval(classes, methods):
    """CNN discriminator evaluation of the listed classes and methods, cached in a JSON file."""
    path = os.path.join(B.HERE, "results", "exp10_noise_cnn.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    X.OUT = os.path.join(B.HERE, "exp10_noise")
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
                pick, allowed = default_split(ctx, s)
                synth, iv_s = method(ctx, s, len(pick), allowed, MODES[mname], return_iv=True)
                r = X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)
                r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
                rows.append(r)
            res[key] = rows
            json.dump(res, open(path, "w"), indent=1)
            print(f"[CNN] {cname:12s} {mname:6s} cnn {np.mean([r['disc'] for r in rows]):.3f}+-{np.std([r['disc'] for r in rows]):.3f} "
                  f"rf {np.mean([r['rf']['disc'] for r in rows]):.3f} ({time.time() - t0:.0f}s)", flush=True)


def export_simulink(cname, mname="TCSn"):
    """Inputs of run_tc_chain for seed 0: resampled noise added to the impulse train, sigma set to zero."""
    ctx = E.Ctx(cname)
    pick, allowed = default_split(ctx, 0)
    n = len(pick)
    parts, rng = window_parts(ctx, 0, n, allowed, *MODES[mname])
    slow, imp, par, ptp, py = [], [], [], [], []
    for i, (y, tex, noise, b) in enumerate(parts):
        im = T.impulses(B.L, tex, rng)
        sigma = tex["sigma"] if noise is None else 0.0
        drive = im + (noise if noise is not None else 0.0)
        phase, qoff = rng.uniform(0, 2 * np.pi), rng.random() * tex["q"]
        slow.append(y); imp.append(drive); ptp.append(b.ptp)
        par.append([sigma, tex["phi"], tex["per_a"], tex["per_p"], phase,
                    tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                    tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                    tex["q"], qoff, 1000 + 10 * i])
        base = {**{k: tex[k] for k in T.TEX_KEYS}, "sigma": sigma}
        py.append(E.normalize(T.apply_texture(y + drive, base, rng), b))
    sim = os.path.join(B.HERE, "simulink")
    sio.savemat(os.path.join(sim, f"io_noise_{cname}.mat"),
                dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), ptp=np.array(ptp)[:, None]))
    np.save(os.path.join(sim, f"py_noise_{cname}.npy"), np.array(py, dtype=np.float32))
    print("exported", n, "windows,", sum(p[2] is not None for p in parts), "with resampled noise")


def compare_simulink(cname):
    """Compare the Python composition with the Simulink output of the same windows."""
    ctx = E.Ctx(cname)
    pick, _ = default_split(ctx, 0)
    sim = os.path.join(B.HERE, "simulink")
    sl = sio.loadmat(os.path.join(sim, f"out_noise_{cname}.mat"))["out"].astype(np.float32)
    py = np.load(os.path.join(sim, f"py_noise_{cname}.npy"))
    for name, w in (("python", py), ("simulink", sl)):
        m = B.metrics(ctx.real[pick], w, 0)
        f = B.cu.extract_features(w)
        print(f"{name:9s} Fr {m[0]:.4f} ACF {m[1]:.3f} Disc {m[2]:.3f} TSTR {m[3]:.4f}  median std {np.median(f[:, 1]):.4f} "
              f"lag1 {np.median(f[:, 5]):.3f}")
    fp, fs = B.cu.extract_features(py), B.cu.extract_features(sl)
    print("per-window |std_py - std_sl| median", np.median(np.abs(fp[:, 1] - fs[:, 1])),
          " |lag1| median", np.median(np.abs(fp[:, 5] - fs[:, 5])))


if __name__ == "__main__":
    if sys.argv[1:2] == ["simulink"]:
        export_simulink(sys.argv[2])
        sys.exit()
    if sys.argv[1:2] == ["compare"]:
        compare_simulink(sys.argv[2])
        sys.exit()
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Anomalies", "Rare_Events", "Comm_Gaps"]
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "nocnn" else list(MODES)
    tag = "exp10_noise_heldout" if E.SPLIT == "channel" else "exp10_noise_default"
    E.run(classes, methods, tag)
    if "nocnn" not in sys.argv and E.SPLIT != "channel":
        cnn_eval(classes, methods)
