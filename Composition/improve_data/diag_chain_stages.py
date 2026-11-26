"""
Stage-by-stage spread of the acquisition chain on single windows, against the
real source window.

For every fitting channel, up to N_WIN windows of its source bank are rebuilt
with the background in use (slow part with gain 0.5 from the shaped satellite
signal, level and slope of the window) and the chain stages are added one at a
time (tc_core.apply_texture order, corrected down-toggle sign, channel grid):
  slow       background only
  noise      plus the calm residual (or the AR(1) noise without calm runs)
  periodic   plus the periodic component
  toggles    plus the toggles
  impulses   plus the isolated impulses
  grid       plus the converter grid (full chain)
After each stage the window is min-max normalized and three numbers are kept:
std (spread relative to range), the share of samples within 5 percent of the
minimum or maximum, and lag1. The real window of the bank (same file) gives the
reference. A stage that lowers std below the real value is the stage that
widens the range with isolated samples.

Outputs (improve_data/results/fitdown): diag_chainstages_windows.csv,
diag_chainstages_summary.csv
Usage: python diag_chain_stages.py [run.mat]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, BS)
import fitting_downstream as FD  # noqa: E402
import adopted_slow_gain as ASG  # noqa: E402

SB, SC, BV = FD.SB, FD.SC, FD.BV
T = SC.T
N_WIN = 20
STAGES = ["slow", "noise", "periodic", "toggles", "impulses", "grid"]


def stats(y):
    """Lag-1 autocorrelation and spread of a normalized window."""
    z = (y - y.min()) / max(float(np.ptp(y)), 1e-12)
    a, b = z[:-1] - z[:-1].mean(), z[1:] - z[1:].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float(z.std()), float(((z <= 0.05) | (z >= 0.95)).mean()), float((a * b).sum() / den) if den > 0 else 0.0


def stages(src, j, chunk, rng):
    """Window after each stage of the acquisition chain."""
    t = np.arange(len(chunk))
    out = {}
    z = src["level"][j] + src["slope"][j] * t + ASG.GAIN * src["dev"][j] * SC.unit(chunk)
    out["slow"] = z.copy()
    tex = dict(zip(SC.PARAMS, src["tex"][j]))
    tex["amp_dn"] = -abs(tex["amp_dn"])
    for key in ("imp_n_up", "imp_n_dn"):
        v = tex[key]
        tex[key] = float(np.floor(v) + (rng.random() < v - np.floor(v)))
    n = len(z)
    noise = SC.calm_noise(src["files"][j], tex["per_a"], tex["per_p"], n, rng)
    y = z + (noise if noise is not None else tex["sigma"] * T.ar1(n, tex["phi"], rng))
    out["noise"] = y.copy()
    if tex.get("per_a", 0.0) > 0 and tex.get("per_p", 0.0) > 0:
        y = y + tex["per_a"] * np.sin(2 * np.pi * np.arange(n) / tex["per_p"] + rng.uniform(0, 2 * np.pi))
    out["periodic"] = y.copy()
    for key in ("up", "dn"):
        if tex[f"rho_{key}"] > 0 and tex[f"amp_{key}"] != 0:
            tg = T.toggles(n, tex[f"rho_{key}"], tex[f"lam_{key}"], rng)
            if tex.get(f"abs_{key}", 0.0) > 0:
                y = np.where(tg > 0, tex[f"lvl_{key}"], y)
            else:
                y = y + tex[f"amp_{key}"] * tg
    out["toggles"] = y.copy()
    y = y + T.impulses(n, tex, rng)
    out["impulses"] = y.copy()
    q = float(tex["q"])
    if q > 0 and src.get("qraw", 0.0) > 0:
        qz = src["qraw"] / src["scale"][j]
        off = ((src["qorigin"] - src["raw_min"][j]) / src["scale"][j]) % qz
        y = qz * np.round((y - off) / qz) + off
    out["grid"] = y
    return out, tex


def main(run_path):
    """Measure the stages of the chain on single fitting windows."""
    SB.init(run_path)
    fit = FD.fitting_channels()
    rng = np.random.default_rng(31)
    recs = []
    for c in fit:
        if c not in SC._G["src"]:
            continue
        src = SC._G["src"][c]
        nf = len(src["level"])
        fir = BV.shaping_fir(c)
        for j in rng.choice(nf, min(N_WIN, nf), replace=False):
            sat = SC.satellite(SC.WINDOW + 2 * len(fir), rng).astype(np.float64)
            sat = BV.fftconvolve(sat, fir, mode="same")[len(fir):len(fir) + SC.WINDOW]
            out, tex = stages(src, j, sat, rng)
            x = np.nan_to_num(np.load(src["files"][j]).astype(np.float64).ravel())
            r = dict(channel=c, window=int(j), imp_n=tex["imp_n_up"] + tex["imp_n_dn"],
                     toggles=float(tex["rho_up"] > 0) + float(tex["rho_dn"] > 0))
            r["std real"], r["edge real"], r["lag1 real"] = stats(x)
            for s in STAGES:
                r[f"std {s}"], r[f"edge {s}"], r[f"lag1 {s}"] = stats(out[s])
            recs.append(r)
        print(c, flush=True)
    d = pd.DataFrame(recs)
    d.to_csv(os.path.join(FD.OUT, "diag_chainstages_windows.csv"), index=False)
    rows = []
    for m in ("std", "edge", "lag1"):
        rows.append(dict(measure=m, **{s: float(d[f"{m} {s}"].median()) for s in ["real"] + STAGES}))
    for m in ("std",):
        for s in STAGES:
            rows.append(dict(measure=f"share of windows with {m} below real by .03", **{s: float(
                (d[f"{m} {s}"] < d[f"{m} real"] - 0.03).mean())}))
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(FD.OUT, "diag_chainstages_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(s.round(3).to_string())
    g = d.groupby("channel")[["std real"] + [f"std {x}" for x in STAGES]].median()
    print(g.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(BS, "longrun", "day_seed1.mat"))
