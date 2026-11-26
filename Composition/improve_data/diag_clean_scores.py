"""
Diagnostic: which real test windows are ranked worse when the classifier is trained
on composed windows instead of real windows (clean arrangement of
fitting_clean_test.py).

For each fold f the test set is the real windows of fold f. Two classifiers:
  composed   trained on the composed windows of fold f (in use, slow-part gain 0.5),
             scores averaged over the three days and five repeats
  real       trained on the real windows of the other fold, five repeats
Scores are turned into percentile ranks inside the test fold. For every real window
the table keeps both ranks, the label, the channel and the distance from the nearest
labeled interval (window lengths). Summaries:
  nominal windows by distance bin: mean rank under each classifier (lower is better)
  labeled windows: mean rank (higher is better)
  per channel: AUC under each classifier

Outputs (new names, improve_data/results/fitclean):
  diag_clean_scores_windows.csv, diag_clean_scores_bins.csv, diag_clean_scores_channels.csv

Usage: python diag_clean_scores.py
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
BINS = [0, 0.5, 1, 3, 10, 30, np.inf]


def scores(Fg, yg, Ft):
    """Averaged classifier scores of the test windows over the repetitions."""
    from sklearn.ensemble import RandomForestClassifier
    p = np.zeros(len(Ft))
    for r in range(FC.REPEATS):
        clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4, class_weight="balanced").fit(Fg, yg)
        p += clf.predict_proba(Ft)[:, 1]
    return p / FC.REPEATS


def main():
    """Find the real test windows ranked worse by the classifier trained on composed windows."""
    import bs_common as B
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    cu = B.cu
    fit = FD.fitting_channels()
    mp = pd.read_csv(os.path.join(FC.R, "fitdown", "fitdown_mapping.csv"))
    fold = mp.set_index("channel").fold
    ch, starts, events = EP.load()
    Xr, yr, rows_r = W.real_windows(fit, "fitting")
    Fr = cu.extract_features(Xr)
    rch = np.array([q["channel"] for q in rows_r])
    rfold = np.array([fold[c] for c in rch])
    dr = np.array([CDG.distances(starts[q["channel"]][[q["window"]]], events[q["channel"]][1], events[q["channel"]][2])[0]
                   if q["channel"] in events else np.inf for q in rows_r])
    comp = [np.load(FC.SOURCES["in use (gain 0.5)"].format(d=d), allow_pickle=True) for d in (1, 2, 3)]
    pc, pr = np.zeros(len(yr)), np.zeros(len(yr))
    for f in (0, 1):
        t, o = rfold == f, rfold != f
        acc = np.zeros(t.sum())
        for z in comp:
            X, y, c = z["x"].astype(np.float32), z["label"].astype(int), z["channel"].astype(str)
            g = np.array([fold[k] for k in c]) == f
            acc += scores(cu.extract_features(X[g]), y[g], Fr[t])
        pc[t] = rankdata(acc) / t.sum()
        pr[t] = rankdata(scores(Fr[o], yr[o], Fr[t])) / t.sum()
        print("fold", f, "done", flush=True)
    win = pd.DataFrame(dict(channel=rch, fold=rfold, label=yr, distance=dr, rank_composed=pc, rank_real=pr))
    win.to_csv(os.path.join(FC.OUT, "diag_clean_scores_windows.csv"), index=False, encoding="utf-8",
               lineterminator="\n")
    nom = win[win.label == 0].copy()
    nom["bin"] = pd.cut(nom.distance, BINS, right=False).astype(str)
    b = nom.groupby("bin").agg(windows=("label", "size"), rank_composed=("rank_composed", "mean"),
                               rank_real=("rank_real", "mean")).reset_index()
    b.insert(0, "group", "nominal by distance")
    lab = win[win.label == 1]
    b2 = pd.DataFrame([dict(group="labeled", bin="all", windows=len(lab), rank_composed=lab.rank_composed.mean(),
                            rank_real=lab.rank_real.mean())])
    bins = pd.concat([b, b2])
    bins.to_csv(os.path.join(FC.OUT, "diag_clean_scores_bins.csv"), index=False, encoding="utf-8", lineterminator="\n")
    rows = []
    for c, q in win.groupby("channel"):
        if q.label.nunique() == 2:
            rows.append(dict(channel=c, windows=len(q), labeled=int(q.label.sum()),
                             auc_composed=roc_auc_score(q.label, q.rank_composed),
                             auc_real=roc_auc_score(q.label, q.rank_real)))
        else:
            rows.append(dict(channel=c, windows=len(q), labeled=int(q.label.sum()),
                             mean_rank_composed=q.rank_composed.mean(), mean_rank_real=q.rank_real.mean()))
    chs = pd.DataFrame(rows)
    chs.to_csv(os.path.join(FC.OUT, "diag_clean_scores_channels.csv"), index=False, encoding="utf-8",
               lineterminator="\n")
    pd.set_option("display.width", 200)
    print("AUC composed", roc_auc_score(win.label, win.rank_composed), "real", roc_auc_score(win.label, win.rank_real))
    print(bins.round(3).to_string(index=False))
    print(chs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
