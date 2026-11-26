"""
Toggle mode of the acquisition chain on single windows of the fitting banks.

In the real windows of several channels (for example channels 16, 41 and 43) the
short excursions jump to a fixed level that lies inside the window range, while in
the chain in use most excursions are additive: they are added on top of the
periodic or slow part and leave the real range, so that the composed window in bank
units spans 1.4 to 2.0 times the real range and the bulk of the samples is squeezed
into the middle of the normalized window.

Variants (applied to the toggle stage only; the rest of the chain is the one in use):
  in use          additive toggles unless the bank marks them as absolute
  absolute        every toggle with a fitted level jumps to that level
  absolute r1.5   absolute toggles with onset probability times 1.5
  absolute r2     absolute toggles with onset probability times 2
  range clip      chain in use, output clipped to the real range of the bank window
                  ([0, ptp] in bank units)
For every window the full chain output is compared with the real window of the same
file: std, edge share and lag1 of the min-max normalized window, the Wasserstein
distance between the normalized value distributions, and the composed range in bank
units (real value: ptp of the window, 1 unless the range floor applies).

Output (improve_data/results/fitdown): diag_togglemode_summary.csv,
diag_togglemode_channels.csv
Usage: python diag_toggle_mode.py [run.mat]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_chain_stages as CS  # noqa: E402

FD, SB, SC, BV, T, ASG = CS.FD, CS.SB, CS.SC, CS.BV, CS.T, CS.ASG
VARIANTS = {"in use": ("bank", 1.0, False), "absolute": ("all", 1.0, False),
            "absolute r1.5": ("all", 1.5, False), "absolute r2": ("all", 2.0, False),
            "range clip": ("bank", 1.0, True)}


def chain(src, j, chunk, rng, mode, rate, clip):
    """Full chain output in bank units with the chosen toggle mode."""
    t = np.arange(len(chunk))
    y = src["level"][j] + src["slope"][j] * t + ASG.GAIN * src["dev"][j] * SC.unit(chunk)
    tex = dict(zip(SC.PARAMS, src["tex"][j]))
    tex["amp_dn"] = -abs(tex["amp_dn"])
    for key in ("imp_n_up", "imp_n_dn"):
        v = tex[key]
        tex[key] = float(np.floor(v) + (rng.random() < v - np.floor(v)))
    n = len(y)
    noise = SC.calm_noise(src["files"][j], tex["per_a"], tex["per_p"], n, rng)
    y = y + (noise if noise is not None else tex["sigma"] * T.ar1(n, tex["phi"], rng))
    if tex.get("per_a", 0.0) > 0 and tex.get("per_p", 0.0) > 0:
        y = y + tex["per_a"] * np.sin(2 * np.pi * np.arange(n) / tex["per_p"] + rng.uniform(0, 2 * np.pi))
    for key in ("up", "dn"):
        if tex[f"rho_{key}"] > 0 and tex[f"amp_{key}"] != 0:
            tg = T.toggles(n, min(tex[f"rho_{key}"] * rate, 1.0), tex[f"lam_{key}"], rng)
            absolute = tex.get(f"abs_{key}", 0.0) > 0 or mode == "all"
            if absolute:
                y = np.where(tg > 0, tex[f"lvl_{key}"], y)
            else:
                y = y + tex[f"amp_{key}"] * tg
    y = y + T.impulses(n, tex, rng)
    if clip:
        y = np.clip(y, 0.0, float(src["ptp"][j]) if "ptp" in src else 1.0)
    q = float(tex["q"])
    if q > 0 and src.get("qraw", 0.0) > 0:
        qz = src["qraw"] / src["scale"][j]
        off = ((src["qorigin"] - src["raw_min"][j]) / src["scale"][j]) % qz
        y = qz * np.round((y - off) / qz) + off
    return y, tex


def norm(y):
    """Min-max normalization to the unit range."""
    return (y - y.min()) / max(float(np.ptp(y)), 1e-12)


def main(run_path):
    """Measure the toggle mode of the chain on single fitting windows."""
    SB.init(run_path)
    fit = FD.fitting_channels()
    recs = []
    for name, (mode, rate, clip) in VARIANTS.items():
        rng = np.random.default_rng(31)
        for c in fit:
            if c not in SC._G["src"]:
                continue
            src = SC._G["src"][c]
            nf = len(src["level"])
            fir = BV.shaping_fir(c)
            for j in rng.choice(nf, min(CS.N_WIN, nf), replace=False):
                sat = SC.satellite(SC.WINDOW + 2 * len(fir), rng).astype(np.float64)
                sat = BV.fftconvolve(sat, fir, mode="same")[len(fir):len(fir) + SC.WINDOW]
                y, tex = chain(src, j, sat, rng, mode, rate, clip)
                x = np.nan_to_num(np.load(src["files"][j]).astype(np.float64).ravel())
                sr, er, lr = CS.stats(x)
                sg, eg, lg = CS.stats(y)
                recs.append(dict(variant=name, channel=c, window=int(j),
                                 has_toggles=bool(tex["rho_up"] > 0 or tex["rho_dn"] > 0),
                                 std=sg, edge=eg, lag1=lg, std_real=sr, edge_real=er, lag1_real=lr,
                                 wass=wasserstein_distance(norm(x), norm(y)),
                                 range_ratio=float(np.ptp(y)) / max(float(src["ptp"][j]) if "ptp" in src else 1.0,
                                                                    1e-12)))
        print(name, flush=True)
    d = pd.DataFrame(recs)
    for m in ("std", "edge", "lag1"):
        d[f"err {m}"] = (d[m] - d[f"{m}_real"]).abs()
        d[f"bias {m}"] = d[m] - d[f"{m}_real"]
    cols = ["err std", "err edge", "err lag1", "wass", "bias std", "bias edge", "bias lag1", "range_ratio"]
    s = d.groupby("variant")[cols].median()
    s2 = d[d.has_toggles].groupby("variant")[["err std", "err lag1", "wass", "range_ratio"]].median().add_suffix(
        " (toggling windows)")
    s3 = d.groupby(["variant", "channel"])[["err std", "err lag1", "wass"]].median().groupby("variant").mean(
    ).add_suffix(" (channel mean)")
    out = pd.concat([s, s2, s3], axis=1).loc[list(VARIANTS)]
    out.to_csv(os.path.join(FD.OUT, "diag_togglemode_summary.csv"))
    ch = d.groupby(["channel", "variant"])[["err std", "err lag1", "wass", "range_ratio"]].median().unstack("variant")
    ch.to_csv(os.path.join(FD.OUT, "diag_togglemode_channels.csv"))
    pd.set_option("display.width", 250)
    print(out.round(3).T.to_string())
    print(ch["wass"][list(VARIANTS)].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(CS.BS, "longrun", "day_seed1.mat"))
