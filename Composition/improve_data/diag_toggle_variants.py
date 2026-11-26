"""
Toggle variants of the acquisition chain on single windows of the fitting
banks (diag_chain_stages.py harness): amplitude and rate of the additive
toggles scaled, toggles removed. For every window the full chain output is
compared with the real window of the same file (paired): absolute difference of
std, edge share and lag1 of the normalized windows, medians over windows and
channels.

Output (improve_data/results/fitdown): diag_togglevar_summary.csv
Usage: python diag_toggle_variants.py [run.mat]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import diag_chain_stages as CS  # noqa: E402

FD, SB, SC, BV, T = CS.FD, CS.SB, CS.SC, CS.BV, CS.T
VARIANTS = {"in use": (1.0, 1.0, 1.0), "amplitude 0.75": (0.75, 1.0, 1.0), "amplitude 0.5": (0.5, 1.0, 1.0),
            "rate 0.5": (1.0, 0.5, 1.0), "rate 0.25": (1.0, 0.25, 1.0), "no toggles": (0.0, 0.0, 1.0),
            "rate 2": (1.0, 2.0, 1.0), "length 2": (1.0, 1.0, 2.0), "length 4": (1.0, 1.0, 4.0)}
if len(sys.argv) > 2:
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in sys.argv[2].split(",")}
_TOG = T.toggles


def main(run_path):
    """Measure the toggle variants of the chain on single fitting windows."""
    SB.init(run_path)
    fit = FD.fitting_channels()
    recs = []
    for name, (amp, rate, ls) in VARIANTS.items():
        T.toggles = lambda n, rho, lam, rng, a=amp, r=rate, s=ls: a * _TOG(n, min(rho * r, 1.0), lam * s, rng)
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
                out, tex = CS.stages(src, j, sat, rng)
                x = np.nan_to_num(np.load(src["files"][j]).astype(np.float64).ravel())
                sr, er, lr = CS.stats(x)
                sg, eg, lg = CS.stats(out["grid"])
                recs.append(dict(variant=name, channel=c, window=int(j),
                                 has_toggles=bool(tex["rho_up"] > 0 or tex["rho_dn"] > 0),
                                 std=sg, edge=eg, lag1=lg, std_real=sr, edge_real=er, lag1_real=lr))
        print(name, flush=True)
    T.toggles = _TOG
    d = pd.DataFrame(recs)
    for m in ("std", "edge", "lag1"):
        d[f"err {m}"] = (d[m] - d[f"{m}_real"]).abs()
        d[f"bias {m}"] = d[m] - d[f"{m}_real"]
    cols = ["err std", "err edge", "err lag1", "bias std", "bias edge", "bias lag1"]
    s = d.groupby("variant")[cols].median()
    s2 = d[d.has_toggles].groupby("variant")[cols].median().add_suffix(" (toggling windows)")
    s3 = d.groupby(["variant", "channel"])[["err std", "err lag1"]].median().groupby("variant").mean().add_suffix(
        " (channel mean)")
    out = pd.concat([s, s2, s3], axis=1).loc[list(VARIANTS)]
    out["toggling windows"] = int(d[d.variant == "in use"].has_toggles.sum())
    out["windows"] = int((d.variant == "in use").sum())
    tag = "" if len(sys.argv) <= 2 else "_" + sys.argv[2].replace(",", "_").replace(" ", "")
    out.to_csv(os.path.join(FD.OUT, f"diag_togglevar_summary{tag}.csv"))
    pd.set_option("display.width", 250)
    print(out.round(3).T.to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(CS.BS, "longrun", "day_seed1.mat"))
