"""
Background chunks of the adopted ESA composition without the initial
transient of the satellite export.

The export read by tc_sat (MatlabBaseline_Pointing_V3.mat) is the first orbit
of a nominal run of the satellite model, which starts with an attitude
transient: over the first 2% of the orbit the body angular velocity is 8-15
times its steady spread, and the following orbits are not repetitions of the
first one (orbit-to-orbit correlation near zero, pilot_analysis.py).
tc_sat.sat_chunk tiles the export as if it were periodic, so every 1.5-orbit
chunk holds at least one transient and one seam between the end and the start
of the export. The transient carries about three quarters of the detrended
variance of a chunk, and the background of the composed windows is a short
burst on a nearly flat line.

Here the chunks come from a long nominal run of the same model
(simulink/run_long_nominal.m), after the transient and without tiling: a
random axis and a random start, 1.5 orbits resampled to the window length,
with the same draws from the random generator as tc_sat.sat_chunk. Every other
stage is the adopted configuration (adopted.py).

  ADOPTED     adopted configuration, chunks from the export
  ADOPTEDst   adopted configuration, chunks from the stationary part of the long run

Usage: python bg_stationary.py shape [run.mat]   burst statistics of the background, real and synthetic (seed 0)
       python bg_stationary.py rf [run.mat]      RF protocol (TC_SPLIT=channel for the held-out channels)
       python bg_stationary.py cnn [run.mat]     CNN discriminator, default split
"""
import json
import os
import sys

import numpy as np
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import adopted as A  # noqa: E402
import bs_common as B  # noqa: E402
import exp10_noise as NZ  # noqa: E402
import tc_eval as E  # noqa: E402
import tc_sat as S  # noqa: E402

RUN = os.path.join(HERE, "day_seed1.mat")
RES = os.path.join(HERE, "results")
# ADOPTED is the configuration with chunks from the export, the comparison of this study,
# with the impulses and the toggles placed over the whole window as when the study was run.
A.BACKGROUND = "export"
A.IMPULSES = "window"
A.TOGGLES = "window"
# The spread of every axis is back within 1.5 times its steady value after 2% of the first orbit.
SKIP_ORBITS = 0.05
_run = {}


def long_signal(path):
    """Body angular velocity of the long run after the transient, and the samples per orbit."""
    if path not in _run:
        d = loadmat(path)
        T, dt = float(d["T_orb"].item()), float(d["t"][1, 0] - d["t"][0, 0])
        per_orbit = T / dt
        _run[path] = (d["w"][int(SKIP_ORBITS * per_orbit):].astype(np.float64), per_orbit)
    return _run[path]


def stationary_chunk(path):
    """Chunk generator that draws stationary background from a long Simulink run."""
    def sat_chunk(rng, n=B.L):
        """Draw one background chunk from a random channel of the long run."""
        w, per_orbit = long_signal(path)
        sig = w[:, rng.integers(0, w.shape[1])]
        n_slice = int(round(S.CYCLES * per_orbit))
        start = rng.integers(0, len(sig) - n_slice + 1)
        return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, n_slice), sig[start:start + n_slice])
    return sat_chunk


_export_chunk = S.sat_chunk


def run_tag(path):
    """Empty for the default run, otherwise the run file name, so that results of different runs stay apart."""
    same = os.path.normcase(os.path.abspath(path)) == os.path.normcase(RUN)
    return "" if same else "_" + os.path.splitext(os.path.basename(path))[0]


def register(path):
    """Register the stationary background in the ESA evaluation loop."""
    def run(ctx, s, n, a, return_iv=False):
        """Evaluation loop with the stationary background."""
        S.sat_chunk = stationary_chunk(path)
        try:
            return A.generate(ctx.cname, ctx, s, n, a, return_iv=return_iv)
        finally:
            S.sat_chunk = _export_chunk
    E.METHODS["ADOPTEDst"] = lambda ctx, s, n, a: run(ctx, s, n, a)
    return run


def burst_stats(x, lo, hi):
    """Kurtosis and peak of the detrended sides of a window (None when both sides are shorter than 200 samples)."""
    out = []
    for sl in (slice(0, lo), slice(hi + 1, len(x))):
        z = x[sl].astype(np.float64)
        if len(z) < 200:
            continue
        t = np.arange(len(z))
        z = z - np.polyval(np.polyfit(t, z, 1), t)
        if z.std() > 1e-12:
            z = z / z.std()
            out.append(((z ** 4).mean(), np.abs(z).max()))
    return out


def shape(path):
    """Shape statistics of the composition with the stationary background."""
    A.use_adopted_pools()
    gen = register(path)
    rows = {}
    for cname in A.ESA:
        ctx = E.Ctx(cname)
        pick, allowed = NZ.default_split(ctx, 0)
        lohi = ctx.bank[["lo", "hi"]].values.astype(int)
        res = {"real": sum((burst_stats(ctx.real[p], *lohi[p]) for p in pick), [])}
        for name, fn in (("ADOPTED", A.generate), ("ADOPTEDst", lambda c, *a, **k: gen(*a, **k))):
            w, iv = fn(cname, ctx, 0, len(pick), allowed, return_iv=True)
            res[name] = sum((burst_stats(w[i], *iv[i]) for i in range(len(w))), [])
        rows[cname] = {k: dict(sides=len(v), kurtosis_q50=float(np.median([a for a, _ in v])),
                               kurtosis_q90=float(np.quantile([a for a, _ in v], 0.9)),
                               peak_q50=float(np.median([b for _, b in v])))
                       for k, v in res.items()}
        for k, v in rows[cname].items():
            print(f"{cname:12s} {k:10s} sides {v['sides']:4d}  kurtosis q50 {v['kurtosis_q50']:6.1f} q90 {v['kurtosis_q90']:6.1f}  "
                  f"peak q50 {v['peak_q50']:5.1f}", flush=True)
    json.dump(rows, open(os.path.join(RES, f"bg_stationary_shape{run_tag(path)}.json"), "w"), indent=1)


def rf(path):
    """Random forest scores of the composition with the stationary background."""
    A.use_adopted_pools()
    register(path)
    suffix = "heldout" if E.SPLIT == "channel" else "default"
    E.run(list(A.ESA), ["ADOPTED", "ADOPTEDst"], f"longrun_bg_{suffix}{run_tag(path)}", save_examples=False)


def cnn(path):
    """Convolutional classifier scores of the composition with the stationary background."""
    import exp5_xai as X
    A.use_adopted_pools()
    gen = register(path)
    out = os.path.join(RES, f"bg_stationary_cnn{run_tag(path)}.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    X.OUT = os.path.join(HERE, "cache", "xai_bg")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in A.ESA:
        ctx = E.Ctx(cname)
        iv_real = np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
        for name, fn in (("ADOPTED", A.generate), ("ADOPTEDst", lambda c, *a, **k: gen(*a, **k))):
            key = f"{cname}|{name}"
            if key in res:
                continue
            X.CUR = f"{cname}_{name}"
            rows = []
            for s in X.CNN_SEEDS:
                pick, allowed = NZ.default_split(ctx, s)
                synth, iv_s = fn(cname, ctx, s, len(pick), allowed, return_iv=True)
                r = X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)
                r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
                rows.append(r)
            res[key] = rows
            json.dump(res, open(out, "w"), indent=1)
            d = [r["disc"] for r in rows]
            print(f"[CNN] {cname:12s} {name:10s} {np.mean(d):.3f}+-{np.std(d):.3f}", flush=True)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    path = sys.argv[2] if len(sys.argv) > 2 else RUN
    {"shape": shape, "rf": rf, "cnn": cnn}[sys.argv[1]](path)
