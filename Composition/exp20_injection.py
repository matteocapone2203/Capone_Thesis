"""
Full synthetic ESA sets from the fault injection in the satellite model.

Telemetry-only injection. The fault is added to (or replaces) the measured
angular rate after the gyroscope, and the control reads the gyroscope output,
so the dynamics is that of the nominal run. The Simulink runs of
run_sat_injection_meas.m with inj_loop = 0 confirm it: outside the interval
the faulted measured rate equals the nominal one within 3.3e-6 rad/s, 6e-5 of
the nominal range, in both modes. Every window of the set is therefore built
from the logged nominal run (sat_model/injm_nominal.mat) exactly as the
injection block builds it:

  background  measured rate of the nominal run on one axis (drawn per window)
  shape       generated segment, slow part stretched on the interval [lo, hi]
              of the paired bank window, minus its first value, divided by
              its largest absolute deviation
  magnitude   A = k * r_nom, r_nom the 0.5-99.5 percentile range of the
              nominal measured rate on that axis
  add         w_meas + A * shape on [lo, hi]
  replace     median nominal rate + A * shape on [lo, hi]
  dataset     minimum to zero, range ptp of the paired window, then the
              acquisition chain of the paired window with the resampled noise
              (exp10_noise) and the dataset normalization

Magnitude rules for k:
  emp    drawn from the ratios A / r_nom of the real events of the class
         (mag_study.py, first ESA mission; pooled Anomalies and Rare_Events
         for classes without a measurement)
  med    the median of the same ratios
  pair   the ratio measured on the paired real window (excursion inside the
         interval from the median outside it, over the 0.5-99.5 percentile
         range outside it), when at least MIN_OUT samples lie outside the
         interval; emp otherwise

The pairing, the segments and the chain are those of the adopted composition,
so only the background (satellite model instead of the paired window) and
the magnitude change. The magnitude rule is also checked directly: the same
excursion ratio is measured on the real reference windows and on the
synthetic ones (windows with at least MIN_OUT samples outside the interval).

Closed loop: the fault reaches the controller, each window needs one full
simulation of the satellite model (about 15 minutes), so a full set is out of
reach; simulink/closed_loop_batch.m runs a few windows at the quartiles of
the measured ratios and records divergence, the visible excursion and the
deviation of the true rate.

Usage: python exp20_injection.py [classes] [methods] [nocnn]
       python exp20_injection.py simulink <class>   (export seed 0 for run_tc_chain)
       python exp20_injection.py compare <class>
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.io as sio

import bs_common as B
import exp10_noise as NZ
import tc_core as T
import tc_eval as E

SIM = os.path.join(B.HERE, "simulink")
NOMINAL = os.path.join(SIM, "sat_model", "injm_nominal.mat")
MIN_OUT = 500
MODES = {"INJe": ("emp", "add"), "INJm": ("med", "add"), "INJp": ("pair", "add"), "INJer": ("emp", "replace")}
_nom = None
_ratios = None


def nominal():
    """Measured angular rate of the nominal run (samples x 3) and its 0.5-99.5 percentile range per axis."""
    global _nom
    if _nom is None:
        wm = sio.loadmat(NOMINAL)["wm_nom"].astype(np.float64)
        _nom = wm, np.percentile(wm, 99.5, axis=0) - np.percentile(wm, 0.5, axis=0)
    return _nom


def real_ratios(cname):
    """Ratios A / r_nom of the real events of the class (mag_study.py)."""
    global _ratios
    if _ratios is None:
        df = pd.read_csv(os.path.join(B.HERE, "results", "mag_study.csv"))
        df = df[df.r_nom > 1e-12]
        _ratios = {c: g.A_r.values for c, g in df.groupby("cls")}
        _ratios["pooled"] = df.A_r.values
    return _ratios.get(cname, _ratios["pooled"])


def excursion_ratio(x, lo, hi):
    """Largest deviation inside [lo, hi] from the median outside it, over the 0.5-99.5 percentile range outside it."""
    out = np.r_[x[:lo], x[hi + 1:]]
    if len(out) < MIN_OUT:
        return np.nan
    r = np.percentile(out, 99.5) - np.percentile(out, 0.5)
    if r <= 1e-12:
        return np.nan
    return float(np.max(np.abs(x[lo:hi + 1] - np.median(out))) / r)


def injection_shape(seg, lo, hi):
    """Unit fault shape stretched onto the interval and normalized to peak one."""
    s = T.segment_slow(seg, hi - lo + 1)
    s = s - s[0]
    m = np.max(np.abs(s))
    return s / m if m > 1e-12 else s


def window_parts(ctx, seed, n, allowed, rule, mode):
    """Faulted measured rate in dataset units, chain parameters, resampled noise and bank row of every window."""
    wm, r_nom = nominal()
    rng = np.random.default_rng(seed)
    nrng = np.random.default_rng(seed + 307)
    krng = np.random.default_rng(seed + 503)
    segs = E.segments_for(ctx, seed, n, rng)
    fz = (E.pair_features(segs) - ctx.f_mu) / ctx.f_sd
    cand = np.flatnonzero(allowed)
    ratios = real_ratios(ctx.cname)
    parts, ks = [], []
    for i in range(n):
        d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
        j = cand[rng.choice(np.argsort(d)[:E.k_pairing(len(cand))])]
        b = ctx.bank.iloc[j]
        lo, hi = int(b.lo), int(b.hi)
        ax = int(krng.integers(3))
        if rule == "med":
            k = float(np.median(ratios))
        elif rule == "pair" and np.isfinite(kp := excursion_ratio(ctx.real[j].astype(np.float64), lo, hi)):
            k = kp
        else:
            k = float(krng.choice(ratios))
        x = wm[:, ax].copy()
        f = k * r_nom[ax] * injection_shape(segs[i], lo, hi)
        x[lo:hi + 1] = (np.median(wm[:, ax]) if mode == "replace" else x[lo:hi + 1]) + f
        span = np.ptp(x)
        z = (x - x.min()) / span * b.ptp if span > 1e-12 else np.zeros_like(x)
        tex = {k_: float(b[k_]) for k_ in T.TEX_KEYS + T.IMP_KEYS}
        runs = NZ.calm_residual(ctx, j)
        noise = NZ.resampled_noise(runs, B.L, nrng) if runs else None
        parts.append((z, tex, noise, b))
        ks.append(k)
    return parts, rng, np.array(ks)


def method(ctx, seed, n, allowed, md, return_iv=False):
    """Compose n windows by injecting the fault shape into the satellite model output."""
    parts, rng, _ = window_parts(ctx, seed, n, allowed, *md)
    out = np.empty((n, B.L), dtype=np.float32)
    iv = np.empty((n, 2), dtype=int)
    for i, (z, tex, noise, b) in enumerate(parts):
        if noise is not None:
            w = T.apply_texture(z + noise, {**tex, "sigma": 0.0}, rng)
        else:
            w = T.apply_texture(z, tex, rng)
        out[i] = E.normalize(w, b)
        iv[i] = int(b.lo), int(b.hi)
    return (out, iv) if return_iv else out


for _m, _md in MODES.items():
    E.METHODS[_m] = (lambda md: lambda ctx, s, n, a: method(ctx, s, n, a, md))(_md)


def magnitude_check(classes, methods):
    """Excursion ratio of the real reference windows and of the synthetic ones, seed 0, default protocol."""
    path = os.path.join(B.HERE, "results", "exp20_magnitude.json")
    res = {}
    from scipy.stats import ks_2samp
    for cname in classes:
        ctx = E.Ctx(cname)
        pick, allowed = NZ.default_split(ctx, 0)
        lohi = ctx.bank[["lo", "hi"]].values.astype(int)
        real = np.array([excursion_ratio(ctx.real[p].astype(np.float64), *lohi[p]) for p in pick])
        real = real[np.isfinite(real)]
        res[f"{cname}|real"] = dict(n=int(len(real)), q=np.quantile(real, [.1, .25, .5, .75, .9]).tolist())
        print(f"{cname:12s} real    n {len(real):3d} quartiles " + " ".join(f"{v:.3g}" for v in res[f"{cname}|real"]["q"][1:4]))
        for mname in ["TCSn"] + list(methods):
            if mname == "TCSn":
                synth, iv = NZ.method(ctx, 0, len(pick), allowed, NZ.MODES["TCSn"], return_iv=True)
            else:
                synth, iv = method(ctx, 0, len(pick), allowed, MODES[mname], return_iv=True)
            v = np.array([excursion_ratio(w.astype(np.float64), *iv[i]) for i, w in enumerate(synth)])
            v = v[np.isfinite(v)]
            ks = ks_2samp(real, v).statistic if len(v) and len(real) else np.nan
            res[f"{cname}|{mname}"] = dict(n=int(len(v)), q=np.quantile(v, [.1, .25, .5, .75, .9]).tolist(), ks=float(ks))
            print(f"{cname:12s} {mname:7s} n {len(v):3d} quartiles " + " ".join(f"{x:.3g}" for x in res[f"{cname}|{mname}"]["q"][1:4])
                  + f"  KS {ks:.3f}", flush=True)
    json.dump(res, open(path, "w"), indent=1)


def export_simulink(cname, mname="INJe"):
    """Inputs of run_tc_chain for seed 0: faulted rate in dataset units as slow input, resampled noise plus impulses as drive."""
    ctx = E.Ctx(cname)
    pick, allowed = NZ.default_split(ctx, 0)
    parts, rng, ks = window_parts(ctx, 0, len(pick), allowed, *MODES[mname])
    slow, imp, par, ptp, py = [], [], [], [], []
    for i, (z, tex, noise, b) in enumerate(parts):
        im = T.impulses(B.L, tex, rng)
        sigma = tex["sigma"] if noise is None else 0.0
        drive = im + (noise if noise is not None else 0.0)
        phase, qoff = rng.uniform(0, 2 * np.pi), rng.random() * tex["q"]
        slow.append(z); imp.append(drive); ptp.append(b.ptp)
        par.append([sigma, tex["phi"], tex["per_a"], tex["per_p"], phase,
                    tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                    tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                    tex["q"], qoff, 1000 + 10 * i])
        py.append(E.normalize(T.apply_texture(z + drive, {**{k: tex[k] for k in T.TEX_KEYS}, "sigma": sigma}, rng), b))
    sio.savemat(os.path.join(SIM, f"io_inj_{cname}.mat"),
                dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), ptp=np.array(ptp)[:, None], k=ks[:, None]))
    np.save(os.path.join(SIM, f"py_inj_{cname}.npy"), np.array(py, dtype=np.float32))
    print("exported", len(pick))


def compare_simulink(cname):
    """Compare the Python injection with the Simulink output of the same windows."""
    ctx = E.Ctx(cname)
    pick, _ = NZ.default_split(ctx, 0)
    sl = sio.loadmat(os.path.join(SIM, f"out_inj_{cname}.mat"))["out"].astype(np.float32)
    py = np.load(os.path.join(SIM, f"py_inj_{cname}.npy"))
    for name, w in (("python", py), ("simulink", sl)):
        m = B.metrics(ctx.real[pick], w, 0)
        print(f"{name:9s} Fr {m[0]:.4f} ACF {m[1]:.3f} Disc {m[2]:.3f} TSTR {m[3]:.4f}")
    print("max |python - simulink| per window, median", float(np.median(np.abs(py - sl).max(axis=1))))


def cnn_eval(classes, methods):
    """CNN discriminator evaluation of the listed classes and methods, cached in a JSON file."""
    import exp5_xai as X
    path = os.path.join(B.HERE, "results", "exp20_injection_cnn.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    X.OUT = os.path.join(B.HERE, "exp20_injection")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in classes:
        ctx = E.Ctx(cname)
        iv_real = np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
        for mname in methods:
            key = f"{cname}|{mname}"
            if key in res:
                continue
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
            print(f"[CNN] {cname:12s} {mname:6s} cnn {np.mean([r['disc'] for r in rows]):.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["simulink"]:
        export_simulink(sys.argv[2]); sys.exit()
    if sys.argv[1:2] == ["compare"]:
        compare_simulink(sys.argv[2]); sys.exit()
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Anomalies", "Rare_Events", "Comm_Gaps"]
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "nocnn" else list(MODES)
    if sys.argv[1:2] == ["magnitude"]:
        magnitude_check(sys.argv[2].split(",") if len(sys.argv) > 2 else ["Anomalies", "Rare_Events"], list(MODES))
        sys.exit()
    tag = "exp20_injection_heldout" if E.SPLIT == "channel" else "exp20_injection_default"
    E.run(classes, methods, tag)
    if "nocnn" not in sys.argv and E.SPLIT != "channel":
        cnn_eval(classes, methods)
