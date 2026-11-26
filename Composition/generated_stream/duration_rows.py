"""
Row-level comparison of the duration marks on the fitting half.

For every incident type, the fitting incidents of the channel table and the
tied draws of the level 3 model are compared on:
  incidents          number of incidents (real) or draws (model)
  lit channels       median number of channel rows per incident
  D (incident)       median incident duration, one value per incident
  D (row)            median incident duration, one value per channel row
  lag (row)          median channel lag
  frac (row)         median channel fraction, and share of rows with fraction one
  span (row)         median channel duration frac * (D - lag)
  rho D-n, rho D-frac  Spearman coefficients of log D with log lit channels and with the fraction

Only the fitting half is read. Output: results/duration_rows.csv
Usage: python duration_rows.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import generated_plan as GP

HE, EP, TM, mm, L3 = GP.HE, GP.EP, GP.TM, GP.mm, GP.L3
N_MODEL = 3000


def summary(recs):
    """Summary of a set of duration marks: durations, delays and their relation."""
    ok = [r for r in recs if np.isfinite(r["D"]) and r["D"] > 0 and len(r["frac"]) == len(r["lags"])]
    D = np.array([r["D"] for r in ok])
    n = np.array([len(r["lags"]) for r in ok])
    rowD = np.concatenate([np.full(len(r["lags"]), r["D"]) for r in ok])
    lag = np.concatenate([[float(x[1]) for x in r["lags"]] for r in ok])
    fr = np.concatenate([np.asarray(r["frac"], float) for r in ok])
    span = fr * np.maximum(rowD - lag, 0.0)
    return {"incidents": len(ok), "lit channels": float(np.median(n)), "mean lit channels": float(n.mean()),
            "D (incident)": float(np.median(D)), "D (row)": float(np.median(rowD)),
            "lag (row)": float(np.median(lag)), "frac (row)": float(np.median(fr)),
            "share frac one": float(np.mean(fr >= 0.999)), "span (row)": float(np.median(span)),
            "rho D-n": float(spearmanr(np.log(D), np.log(n))[0]),
            "rho D-frac": float(spearmanr(np.log(rowD), fr)[0])}


def real_records(c1, name):
    """Records with lags and fractions aligned row by row, read directly from the channel table."""
    out = []
    for _, g in c1[c1["Type"] == name].groupby("Incident", sort=False):
        lag = (g["Lag (s)"] - g["Lag (s)"].min()).values
        D = float(g["Incident duration (s)"].iloc[0])
        fr = np.clip(g["Channel duration (s)"].values / np.maximum(D - lag, 1e-9), 0, 1) if np.isfinite(D) else []
        out.append({"D": D, "lags": [(c, float(x)) for c, x in zip(g["Channel"], lag)], "frac": list(fr)})
    return out


def main():
    """Compare the duration marks of real and generated incidents row by row."""
    ch, starts, events = EP.load()
    names = np.unique(ch.index.values)
    table = pd.read_csv(os.path.join(mm.MACRO, "channel_table.csv"))
    rows = []
    for s in EP.SEEDS:
        rs = np.random.default_rng(s)
        half = set(rs.choice(names, len(names) // 2, replace=False))
        fit = [c for c in names if c not in half]
        c1 = table[(table["Dataset"] == "ESA mission 1") & (table["Kind"] == "event") & table["Channel"].isin(fit)]
        models, _ = GP.fit_marks(1, fit, True, s)
        beta, _ = GP.fit_marks(1, fit, "beta", s)
        rng = np.random.default_rng([s, 90])
        for t, name in GP.TYPE_NAME.items():
            rows.append(dict(seed=s, type=t, source="real", **summary(real_records(c1, name))))
            rows.append(dict(seed=s, type=t, source="model, tied", **summary([models[t].sample(rng) for _ in range(N_MODEL)])))
            rows.append(dict(seed=s, type=t, source="model, beta copula",
                             **summary([beta[t].sample(rng) for _ in range(N_MODEL)])))
            rows.append(dict(seed=s, type=t, source="model, untied",
                             **summary([models[t].m.sample(rng) for _ in range(N_MODEL)])))
        print(f"seed {s} done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(GP.OUT, "duration_rows_beta.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 250)
    print(r.groupby(["type", "source"]).mean(numeric_only=True).drop(columns="seed").round(3).T.to_string())


if __name__ == "__main__":
    main()
