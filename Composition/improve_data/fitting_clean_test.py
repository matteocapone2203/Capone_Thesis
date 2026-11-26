"""
Downstream test on the fitting half without overlap between background sources and
test windows.

In fitting_downstream.py every fitting channel takes background and intervals from
a partner channel of the other fold, and the composed windows of all fitting channels
are tested on the real windows of all fitting channels. The real windows of each
partner are therefore both the source of per-window background parameters (level,
slope, raw range of the bank windows) and part of the test set. In the held-out
measure the sources are fitting channels and the test windows are held-out channels,
so that this overlap does not exist.

This script re-reads the composed windows already written by the fitting-half runs
and repeats the downstream test in three arrangements:
  all        training on the composed windows of all fitting channels, test on the
             real windows of all fitting channels (the original test)
  clean      training on the composed windows of the channels of one fold, test on
             the real windows of the same fold, whose sources all lie in the other
             fold (no overlap, as in the held-out measure); mean of the two folds
  source     training on the composed windows of one fold, test on the real windows
             of the other fold, which contains all their sources (largest overlap)

Variants (composed windows of the fitting-half runs, three days each):
  no gain, in use (gain 0.5), limiter 0.01      results/fitdown
  distance gain and range saturation            results/bankblock

Outputs (new names, improve_data/results/fitclean): fitclean_rows.csv, fitclean_summary.csv

Usage: python fitting_clean_test.py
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
OUT = os.path.join(HERE, "results", "fitclean")
R = os.path.join(HERE, "results")
SOURCES = {
    "no gain": os.path.join(R, "fitdown", "fitdown_windows_none_day{d}.npz"),
    "in use (gain 0.5)": os.path.join(R, "fitdown", "fitdown_windows_gain_day{d}.npz"),
    "limiter 0.01": os.path.join(R, "fitdown", "fitdown_windows_limiter_day{d}.npz"),
    "distance gain and range saturation": os.path.join(R, "bankblock", "bankblock_windows_clip_n200f010s1_b100_day{d}.npz"),
}
REPEATS = 5


def downstream(Fg, yg, Fr, yr, rows, base):
    """Train on composed windows, test on real windows and append the scores."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    for r in range(REPEATS):
        clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4, class_weight="balanced").fit(Fg, yg)
        p = clf.predict_proba(Fr)[:, 1]
        rows.append(dict(base, repeat=r, measure="downstream AUC", value=float(roc_auc_score(yr, p))))
        rows.append(dict(base, repeat=r, measure="downstream balanced accuracy",
                         value=float(balanced_accuracy_score(yr, p > 0.5))))


def main():
    """Run the clean fitting-half downstream test on every source and day."""
    import bs_common as B
    cu = B.cu
    os.makedirs(OUT, exist_ok=True)
    fit = FD.fitting_channels()
    mp = pd.read_csv(os.path.join(R, "fitdown", "fitdown_mapping.csv"))
    fold = mp.set_index("channel").fold
    src_fold = mp.set_index("channel").source.map(fold)
    assert (src_fold != fold).all()
    Xr, yr, rows_r = W.real_windows(fit, "fitting")
    rch = np.array([q["channel"] for q in rows_r])
    Fr = cu.extract_features(Xr)
    rf = rch.astype(object)
    rfold = np.array([fold[c] for c in rf])
    rows = []
    for name, pat in SOURCES.items():
        for d in (1, 2, 3):
            z = np.load(pat.format(d=d), allow_pickle=True)
            X, y, ch = z["x"].astype(np.float32), z["label"].astype(int), z["channel"].astype(str)
            F = cu.extract_features(X)
            gfold = np.array([fold[c] for c in ch])
            downstream(F, y, Fr, yr, rows, dict(variant=name, day=d, arrangement="all", fold=-1))
            for f in (0, 1):
                g, t, s = gfold == f, rfold == f, rfold != f
                downstream(F[g], y[g], Fr[t], yr[t], rows, dict(variant=name, day=d, arrangement="clean", fold=f))
                downstream(F[g], y[g], Fr[s], yr[s], rows, dict(variant=name, day=d, arrangement="source", fold=f))
            print(name, d, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "fitclean_rows.csv"), index=False, encoding="utf-8", lineterminator="\n")
    m = df.groupby(["measure", "arrangement", "variant", "day"]).value.mean().unstack("day")
    m["mean"] = m.mean(axis=1)
    m.round(4).to_csv(os.path.join(OUT, "fitclean_summary.csv"), encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 200)
    print(m.round(3).to_string())


if __name__ == "__main__":
    main()
