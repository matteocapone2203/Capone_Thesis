"""
Which window features separate the composed nominal windows (background in
use, fitting-half downstream test) from the real nominal fitting windows, and
in which part of their range.

  single    accuracy of a random forest on each feature alone (|acc - 0.5|),
            five repeats, balanced classes
  dropped   the same with each feature left out
  quantiles 10/25/50/75/90 percent quantiles of every feature, real and composed
  cells     joint cells of std and lag1 (quintiles of the real values): share of
            real and composed windows per cell, to locate the excess and the deficit
  lags      median autocorrelation at lags 1, 10, 100, 1000 samples and median
            share of samples within 5 percent of the window minimum or maximum

Input: fitdown_windows_<kind>_day<d>.npz of fitting_downstream.py.
Outputs (improve_data/results/fitdown): diag_nomgap_<table>_<kind>_day<d>.csv
Usage: python diag_nominal_gap.py <day> [kind]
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

W = FD.W
NAMES = ["mean", "std", "min", "max", "range", "lag1"]
USED = ["mean", "std", "lag1"]
REPEATS = 5
LAGS = [1, 10, 100, 1000]


def acf(X, lag):
    """Autocorrelation at one lag of each row."""
    a, b = X[:, :-lag], X[:, lag:]
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.where(den > 0, (a * b).sum(axis=1) / np.maximum(den, 1e-300), 0.0)


def forest(Fa, Fb, cols):
    """Random forest accuracy between two window sets on the given features."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    v = []
    for r in range(REPEATS):
        a, b = W.balanced(Fa, Fb, np.random.default_rng([r, 11]))
        F = np.concatenate([a, b])[:, cols]
        lab = np.r_[np.ones(len(a)), np.zeros(len(b))]
        tr, te, ytr, yte = train_test_split(F, lab, test_size=0.3, random_state=r, stratify=lab)
        clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4).fit(tr, ytr)
        v.append(abs(float((clf.predict(te) == yte).mean()) - 0.5))
    return float(np.mean(v))


def main(day, kind):
    """Find the features that separate composed from real nominal windows."""
    import bs_common as B
    cu = B.cu
    fit = FD.fitting_channels()
    Xr, yr, _ = W.real_windows(fit, "fitting")
    z = np.load(os.path.join(FD.OUT, f"fitdown_windows_{kind}_day{day}.npz"))
    Xg, yg = z["x"].astype(np.float32), z["label"]
    Xr, Xg = Xr[yr == 0].astype(np.float64), Xg[yg == 0].astype(np.float64)
    Fr, Fg = cu.extract_features(Xr), cu.extract_features(Xg)
    tag = f"{kind}_day{day}"
    rows = [dict(features="all", value=forest(Fr, Fg, list(range(len(NAMES)))))]
    for i, n in enumerate(NAMES):
        rows.append(dict(features=f"only {n}", value=forest(Fr, Fg, [i])))
        rows.append(dict(features=f"without {n}", value=forest(Fr, Fg, [k for k in range(len(NAMES)) if k != i])))
    pd.DataFrame(rows).to_csv(os.path.join(FD.OUT, f"diag_nomgap_forest_{tag}.csv"), index=False)
    print(pd.DataFrame(rows).round(3).to_string())
    q = []
    for i, n in enumerate(NAMES):
        for s, F in (("real", Fr), ("composed", Fg)):
            q.append(dict(feature=n, source=s, **{f"q{p}": float(np.percentile(F[:, i], p)) for p in (10, 25, 50, 75, 90)}))
    q = pd.DataFrame(q)
    q.to_csv(os.path.join(FD.OUT, f"diag_nomgap_quantiles_{tag}.csv"), index=False)
    print(q.round(3).to_string())
    si, li = NAMES.index("std"), NAMES.index("lag1")
    es = np.unique(np.percentile(Fr[:, si], [20, 40, 60, 80]))
    el = np.unique(np.percentile(Fr[:, li], [20, 40, 60, 80]))
    cells = []
    for s, F in (("real", Fr), ("composed", Fg)):
        a, b = np.digitize(F[:, si], es), np.digitize(F[:, li], el)
        for x in range(len(es) + 1):
            for y in range(len(el) + 1):
                cells.append(dict(source=s, std_cell=x, lag1_cell=y, share=float(((a == x) & (b == y)).mean())))
    c = pd.DataFrame(cells).pivot_table(index=["std_cell", "lag1_cell"], columns="source", values="share").reset_index()
    c["excess"] = c.composed - c.real
    c.to_csv(os.path.join(FD.OUT, f"diag_nomgap_cells_{tag}.csv"), index=False)
    print("std edges", np.round(es, 3), "lag1 edges", np.round(el, 3))
    print(c.sort_values("excess").round(3).to_string())
    lg = []
    for s, X in (("real", Xr), ("composed", Xg)):
        r = dict(source=s)
        for L in LAGS:
            r[f"acf{L}"] = float(np.median(acf(X, L)))
        r["near min"] = float(np.median((X <= 0.05).mean(axis=1)))
        r["near max"] = float(np.median((X >= 0.95).mean(axis=1)))
        r["distinct levels"] = float(np.median([len(np.unique(w)) for w in X]))
        lg.append(r)
    lg = pd.DataFrame(lg)
    lg.to_csv(os.path.join(FD.OUT, f"diag_nomgap_lags_{tag}.csv"), index=False)
    print(lg.round(3).to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), a[1] if len(a) > 1 else "gain")
