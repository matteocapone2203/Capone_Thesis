"""
Full synthetic NASA sets from the fault injection in the satellite model.

Counterpart of exp20_injection.py for the NASA classes, telemetry-only
injection. Outside the interval the faulted measured rate equals the nominal
one (exp20_injection.py), so every window is built from the logged nominal run
(sat_model/injm_nominal.mat) exactly as the injection block builds it
(simulink/run_nasa_injection.m):

  segment     adopted pools (adopted.use_adopted_pools), paired with a real
              window of the class as in the native NASA composition
              (nasa_eval.method_nt)
  shape       segment minus its first value, divided by its largest absolute
              deviation (250 values)
  interval    native interval [lo, hi] of the paired window mapped to the
              10000-sample grid, [UP lo, UP hi + UP - 1]; the shape is
              interpolated linearly over it
  magnitude   A = k * r_nom, r_nom the 0.5-99.5 percentile range of the
              nominal measured rate on the axis (drawn per window); k is the
              excursion ratio of the paired real window (largest deviation
              inside the interval from the median outside it, over the
              0.5-99.5 percentile range outside it) when at least MIN_OUT
              native samples lie outside the interval and that range is not
              zero, otherwise a ratio drawn from the allowed windows of the class
  dataset     faulted measured rate sampled at the native rate (every UP-th
              sample), mapped to the value range of the paired window and
              upsampled as the dataset windows

Methods:
  INJn    range of the paired window only
  INJnc   range, then the sample and hold and the quantization of the paired
          window (stages H and Q of nasa_eval.compose_native)
  INJnr   range only; the fault replaces the measured rate on the interval
          (median nominal rate plus the fault), as a frozen or stuck channel

Usage: python exp29_nasa_injection.py [classes] [methods]   (NT_SPLIT=channel for the held-out protocol)
       python exp29_nasa_injection.py simulink <class> [m]   export m windows (seed 0) for run_nasa_injection_set.m
       python exp29_nasa_injection.py compare <class>
"""
import json
import os
import sys

import numpy as np
import scipy.io as sio

import adopted as A
import bs_common as B
import exp20_injection as I
import nasa_eval as NE
import tc_core as T

UP = NE.UP
MIN_OUT = 13
SIM = os.path.join(B.HERE, "simulink")
CLASSES = ["Bias", "Drifting", "Erratic_Behavior", "Spikes"]
MODES = {"INJn": ("", "add"), "INJnc": ("HQ", "add"), "INJnr": ("", "replace")}


def excursion_ratio(x, lo, hi):
    """Ratio between the excursion inside the interval and the spread outside it."""
    out = np.r_[x[:lo], x[hi + 1:]]
    if len(out) < MIN_OUT:
        return np.nan
    r = np.percentile(out, 99.5) - np.percentile(out, 0.5)
    if r <= 1e-12:
        return np.nan
    return float(np.max(np.abs(x[lo:hi + 1] - np.median(out))) / r)


def unit_shape(seg):
    """Fault shape shifted to start at zero and scaled to peak one."""
    s = np.asarray(seg, dtype=np.float64)
    s = s - s[0]
    peak = np.max(np.abs(s))
    return s / peak if peak > 1e-12 else s


def injected(x_nom, shape, lo, hi, amp, mode="add"):
    """Faulted measured rate on the full grid, as the injection block applies it."""
    x = x_nom.copy()
    l0, h0 = lo * UP, hi * UP + UP - 1
    t = np.arange(l0, h0 + 1)
    f = amp * np.interp((t - l0) / (h0 - l0), np.linspace(0, 1, len(shape)), shape)
    x[l0:h0 + 1] = (np.median(x_nom) if mode == "replace" else x[l0:h0 + 1]) + f
    return x


def to_dataset(x, b, stages, rng):
    """Native-rate sampling, value range of the paired window, optional hold and quantization, upsampling."""
    y = x[::UP].astype(np.float64)
    span = np.ptp(y)
    y = (y - y.min()) / span * b.ptp + b.mn if span > 1e-12 else np.full_like(y, b.mn)
    if "H" in stages and b.h > 0:
        keep = rng.random(len(y)) < b.h
        keep[0] = False
        idx = np.maximum.accumulate(np.where(keep, 0, np.arange(len(y))))
        y = y[idx]
    if "Q" in stages and b.q > 0:
        off = rng.uniform(0, b.q)
        y = np.clip(np.round((y - off) / b.q) * b.q + off, b.mn, b.mn + b.ptp)
    return NE.upsample(y)


def window_parts(ctx, seed, n, allowed):
    """Paired bank row, shape, axis and magnitude of every window."""
    wm, r_nom = I.nominal()
    rng = np.random.default_rng(seed)
    krng = np.random.default_rng(seed + 503)
    segs = NE.gen_pool(ctx.cname, seed)[:n]
    cand = np.flatnonzero(allowed)
    fz = (T.seg_features(segs) - ctx.f_mu) / ctx.f_sd
    k_near = max(1, int(round(NE.K_FRAC * len(cand))))
    ratios = np.array([excursion_ratio(ctx.native[j], int(ctx.bank.lo[j]), int(ctx.bank.hi[j])) for j in cand])
    pool = ratios[np.isfinite(ratios)]
    parts = []
    for i in range(n):
        d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
        c = rng.choice(np.argsort(d)[:k_near])
        j = cand[c]
        ax = int(krng.integers(3))
        k = ratios[c] if np.isfinite(ratios[c]) else float(krng.choice(pool))
        parts.append(dict(j=j, b=ctx.bank.iloc[j], shape=unit_shape(segs[i]), ax=ax, amp=k * r_nom[ax],
                          paired=bool(np.isfinite(ratios[c]))))
    return parts


def method(ctx, seed, n, allowed, md, return_iv=False):
    """Compose n NASA windows by injecting the fault shape into the satellite model output."""
    stages, mode = md
    wm, _ = I.nominal()
    rng = np.random.default_rng(seed + 307)
    parts = window_parts(ctx, seed, n, allowed)
    out = np.empty((n, B.L), dtype=np.float32)
    iv = np.empty((n, 2), dtype=int)
    for i, p in enumerate(parts):
        lo, hi = int(p["b"].lo), int(p["b"].hi)
        out[i] = to_dataset(injected(wm[:, p["ax"]], p["shape"], lo, hi, p["amp"], mode), p["b"], stages, rng)
        iv[i] = lo * UP, hi * UP + UP - 1
    return (out, iv) if return_iv else out


for _m, _md in MODES.items():
    NE.METHODS[_m] = (lambda md: lambda ctx, s, n, a: method(ctx, s, n, a, md))(_md)


def report_paired(classes):
    """Share of windows whose magnitude comes from the paired window (seed 0, default protocol)."""
    for cname in classes:
        ctx = NE.NCtx(cname)
        pick, allowed = NE.split_sets(ctx, 0)
        parts = window_parts(ctx, 0, len(pick), allowed)
        k = np.array([p["amp"] / I.nominal()[1][p["ax"]] for p in parts])
        print(f"{cname:17s} paired magnitude {np.mean([p['paired'] for p in parts]):.2f}  "
              f"k quartiles {np.quantile(k, .25):.3g} {np.median(k):.3g} {np.quantile(k, .75):.3g}", flush=True)


# ----------------------------------------------------------------------------------------- Simulink check

def export_simulink(cname, m=3):
    """Inputs of run_nasa_injection_set.m for the first m windows of seed 0 (default protocol), with the Python windows."""
    ctx = NE.NCtx(cname)
    pick, allowed = NE.split_sets(ctx, 0)
    parts = window_parts(ctx, 0, len(pick), allowed)[:m]
    wm, _ = I.nominal()
    rng = np.random.default_rng(307)
    py = [to_dataset(injected(wm[:, p["ax"]], p["shape"], int(p["b"].lo), int(p["b"].hi), p["amp"]), p["b"], "", rng)
          for p in parts]
    sio.savemat(os.path.join(SIM, f"io_ninj_{cname}.mat"),
                dict(shape=np.array([p["shape"] for p in parts]),
                     lo=np.array([[int(p["b"].lo) * UP] for p in parts], dtype=float),
                     hi=np.array([[int(p["b"].hi) * UP + UP - 1] for p in parts], dtype=float),
                     amp=np.array([[p["amp"]] for p in parts]), axis=np.array([[p["ax"] + 1] for p in parts], dtype=float),
                     mn=np.array([[p["b"].mn] for p in parts]), ptp=np.array([[p["b"].ptp] for p in parts])))
    np.save(os.path.join(SIM, f"py_ninj_{cname}.npy"), np.array(py, dtype=np.float32))
    print("exported", cname, len(parts), "windows", flush=True)


def compare_simulink(cname):
    """Python windows against the Simulink faulted rate passed through the same dataset step."""
    S = sio.loadmat(os.path.join(SIM, f"out_ninj_{cname}.mat"))
    py = np.load(os.path.join(SIM, f"py_ninj_{cname}.npy")).astype(np.float64)
    wm, r_nom = I.nominal()
    io = sio.loadmat(os.path.join(SIM, f"io_ninj_{cname}.mat"))
    rows = []
    for i in range(len(py)):
        x = S["wm"][:, i].astype(np.float64)
        ax = int(io["axis"][i, 0]) - 1
        b = type("Row", (), dict(mn=float(io["mn"][i, 0]), ptp=float(io["ptp"][i, 0]), h=0.0, q=0.0))
        sl = to_dataset(x, b, "", None).astype(np.float64)
        lo, hi = int(io["lo"][i, 0]), int(io["hi"][i, 0])
        x_py = injected(wm[:, ax], io["shape"][i], lo // UP, (hi - UP + 1) // UP, float(io["amp"][i, 0]))
        rows.append(dict(rate_max_diff_rel=float(np.max(np.abs(x - x_py)) / r_nom[ax]),
                         window_max_diff=float(np.max(np.abs(py[i] - sl)))))
        print(cname, i, {k: f"{v:.3g}" for k, v in rows[-1].items()}, flush=True)
    json.dump(rows, open(os.path.join(B.HERE, "results", f"exp29_simulink_{cname}.json"), "w"), indent=1)


if __name__ == "__main__":
    A.use_adopted_pools()
    if sys.argv[1:2] == ["simulink"]:
        export_simulink(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3); sys.exit()
    if sys.argv[1:2] == ["compare"]:
        compare_simulink(sys.argv[2]); sys.exit()
    if sys.argv[1:2] == ["paired"]:
        report_paired(CLASSES); sys.exit()
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else CLASSES
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else list(MODES)
    NE.run(classes, methods, "exp29_nasa_injection_heldout" if NE.SPLIT == "channel" else "exp29_nasa_injection_default")
