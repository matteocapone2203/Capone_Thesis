"""
Diagnostic: window features of composed and real fitting windows, split by label and,
for nominal windows, by distance from the nearest labeled interval.

Features of common_utils.extract_features (mean, std, max, lag-1 autocorrelation; min
is zero and range equals max after the window normalization). For each group the
table gives quartiles for composed (in use, slow-part gain 0.5, three days pooled)
and real fitting windows, and the AUC of composed against real (0.5 = same
distribution).

Outputs (new names, improve_data/results/fitclean): diag_clean_features.csv

Usage: python diag_clean_features.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitting_clean_test as FC  # noqa: E402
import chain_distance_gain as CDG  # noqa: E402

FD, W, EP = FC.FD, FC.W, CDG.EP
NAMES = ["mean", "std", "min", "max", "range", "lag1"]
KEEP = ["mean", "std", "max", "lag1"]
BINS = [0, 1, 3, 10, 30, np.inf]


def main():
    """Compare window features of composed and real fitting windows by label."""
    import bs_common as B
    from sklearn.metrics import roc_auc_score
    cu = B.cu
    fit = FD.fitting_channels()
    ch, starts, events = EP.load()
    Xr, yr, rows_r = W.real_windows(fit, "fitting")
    Fr = pd.DataFrame(cu.extract_features(Xr), columns=NAMES)
    Fr["label"] = yr
    Fr["distance"] = [CDG.distances(starts[q["channel"]][[q["window"]]], events[q["channel"]][1],
                                    events[q["channel"]][2])[0] if q["channel"] in events else np.inf
                      for q in rows_r]
    parts = []
    for d in (1, 2, 3):
        z = np.load(FC.SOURCES["in use (gain 0.5)"].format(d=d), allow_pickle=True)
        f = pd.DataFrame(cu.extract_features(z["x"].astype(np.float32)), columns=NAMES)
        f["label"] = z["label"].astype(int)
        dz = os.path.join(FC.R, "distgain", f"distgain_windows_flat050_day{d}.npz")
        f["distance"] = np.load(dz, allow_pickle=True)["distance"] if os.path.exists(dz) else np.nan
        parts.append(f)
    Fg = pd.concat(parts, ignore_index=True)

    def groups(F):
        """Window groups: labeled, all nominal and nominal by distance from faults."""
        out = {"labeled": F.label == 1, "nominal, all": F.label == 0}
        for a, b in zip(BINS[:-1], BINS[1:]):
            out[f"nominal, distance {a:g} to {b:g}"] = (F.label == 0) & (F.distance >= a) & (F.distance < b)
        return out

    gr, gg = groups(Fr), groups(Fg)
    rows = []
    for name in gr:
        r, g = Fr[gr[name]], Fg[gg[name]]
        for k in KEEP:
            row = dict(group=name, feature=k, real_windows=len(r), composed_windows=len(g))
            for q, lab in ((0.25, "q1"), (0.5, "median"), (0.75, "q3")):
                row[f"real_{lab}"] = r[k].quantile(q)
                row[f"composed_{lab}"] = g[k].quantile(q) if len(g) else np.nan
            if len(g) and len(r):
                yy = np.r_[np.zeros(len(r)), np.ones(len(g))]
                row["auc_composed_vs_real"] = roc_auc_score(yy, np.r_[r[k].values, g[k].values])
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(FC.OUT, "diag_clean_features.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
