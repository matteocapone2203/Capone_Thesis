"""
Diagnostic: contrast between labeled and nominal windows, composed against real.

For every window measure the contrast is the AUC of labeled against nominal windows
of the same set (0.5 = no difference, above 0.5 = larger in labeled windows). The
downstream classifier learns this contrast from the composed windows and applies it
to the real ones, so a contrast that is weaker or reversed in the composed windows
limits the downstream score even when each class alone looks realistic.

Measures: the six features of common_utils.extract_features (min is zero and max is
one after the window normalization, so they are left out) plus the inner spreads
between the 5th and 95th and between the 25th and 75th percentiles, the share of the
range outside the 1st to 99th percentiles (isolated extremes) and the number of
distinct values (levels).

Sets: real fitting windows, and the composed windows of no gain, in use (gain 0.5),
limiter 0.01 and distance gain with range saturation (results/fitdown and
results/bankblock), three days pooled.

Outputs (new names, improve_data/results/fitclean): diag_clean_contrast.csv

Usage: python diag_clean_contrast.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitting_clean_test as FC  # noqa: E402

FD, W = FC.FD, FC.W


def measures(X):
    """Window features plus range-normalized measures."""
    import bs_common as B
    f = B.cu.extract_features(X)
    r = X.max(1) - X.min(1) + 1e-12
    q = np.percentile(X, [1, 5, 25, 75, 95, 99], axis=1)
    return pd.DataFrame({
        "mean": f[:, 0], "std": f[:, 1], "lag1": f[:, 5],
        "spread 5 to 95": (q[4] - q[1]) / r,
        "spread 25 to 75": (q[3] - q[2]) / r,
        "range outside 1 to 99": 1 - (q[5] - q[0]) / r,
        "levels": [len(np.unique(x)) for x in X],
    })


def main():
    """Contrast between labeled and nominal windows, composed against real."""
    from sklearn.metrics import roc_auc_score
    fit = FD.fitting_channels()
    Xr, yr, _ = W.real_windows(fit, "fitting")
    sets = {"real": [(measures(Xr), yr)]}
    for name, pat in FC.SOURCES.items():
        sets[name] = []
        for d in (1, 2, 3):
            z = np.load(pat.format(d=d), allow_pickle=True)
            sets[name].append((measures(z["x"].astype(np.float32)), z["label"].astype(int)))
    rows = []
    for name, parts in sets.items():
        M = pd.concat([p[0] for p in parts], ignore_index=True)
        y = np.concatenate([p[1] for p in parts])
        for k in M.columns:
            rows.append(dict(set=name, measure=k, contrast=roc_auc_score(y, M[k].values),
                             median_labeled=float(np.median(M[k].values[y == 1])),
                             median_nominal=float(np.median(M[k].values[y == 0]))))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(FC.OUT, "diag_clean_contrast.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 220)
    print(out.pivot(index="measure", columns="set", values="contrast").round(3).to_string())
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
