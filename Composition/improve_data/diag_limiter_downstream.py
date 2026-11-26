"""
Why the residual limiter lowers the downstream test: diagnosis on the fitting half.

Inputs: the composed windows of fitting_downstream.py (variants "gain", the
background in use, and "limiter", the same background with the residual limiter
at 0.01) and the real fitting windows of window_eval.real_windows(fit, "fitting").
The composed windows of the two variants share channels, window positions,
incident plan, shapes and random streams, so they are paired window by window.

The windows are normalized twice, so min and max are 0 and 1 for every window
with a raw range above the floor; the downstream classifier works in practice on
mean, standard deviation, lag-1 autocorrelation and on the windows whose range
stays below 1 (flat windows). The diagnosis reports, for real, in use and
limiter windows:

  features     median of mean, standard deviation and lag-1 autocorrelation, and
               the share of windows with range below 1, for labeled and nominal
               windows
  contrast     AUC of each feature alone for labeled against nominal windows
               (0.5 = no contrast; above 0.5 the labeled windows have larger
               values); the contrast of a training source should match the real one
  paired       mean change of each feature from the in-use to the limiter window,
               labeled and nominal windows separately
  subsets      downstream AUC and balanced accuracy of the random forest trained on
               each source with every feature alone and with every feature left out
  predicted    share of real windows predicted labeled, and mean predicted
               probability on real labeled and real nominal windows

Outputs (improve_data/results/fitdown): diag_limiter_<table>_day<d>.csv
Usage: python diag_limiter_downstream.py <day>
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
USED = ["mean", "std", "range", "lag1"]
REPEATS = 5


def auc(a, b):
    """Probability that a value of a exceeds a value of b (ties count one half)."""
    from scipy.stats import mannwhitneyu
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(mannwhitneyu(a, b).statistic / (len(a) * len(b)))


def main(day):
    """Diagnose the downstream loss of the residual limiter on the fitting half."""
    import bs_common as B
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    cu = B.cu
    fit = FD.fitting_channels()
    Xr, yr, _ = W.real_windows(fit, "fitting")
    src = {"real": (cu.extract_features(Xr), yr)}
    zz = {}
    for kind, name in (("gain", "in use"), ("limiter", "limiter")):
        z = np.load(os.path.join(FD.OUT, f"fitdown_windows_{kind}_day{day}.npz"))
        zz[name] = z
        src[name] = (cu.extract_features(z["x"].astype(np.float32)), z["label"])
    assert (zz["in use"]["channel"] == zz["limiter"]["channel"]).all()
    assert (zz["in use"]["label"] == zz["limiter"]["label"]).all()

    feat, con = [], []
    for s, (F, y) in src.items():
        for g, m in (("labeled", y == 1), ("nominal", y == 0)):
            row = dict(source=s, group=g, windows=int(m.sum()))
            for i, f in enumerate(NAMES):
                row[f"median {f}"] = float(np.median(F[m, i]))
            row["share range below 1"] = float((F[m, 4] < 0.999).mean())
            feat.append(row)
        con.append(dict(source=s, **{f: auc(F[y == 1, i], F[y == 0, i]) for i, f in enumerate(NAMES)}))
    pd.DataFrame(feat).to_csv(os.path.join(FD.OUT, f"diag_limiter_features_day{day}.csv"), index=False)
    pd.DataFrame(con).to_csv(os.path.join(FD.OUT, f"diag_limiter_contrast_day{day}.csv"), index=False)

    Fa, Fb, y = src["in use"][0], src["limiter"][0], src["in use"][1]
    pair = []
    for g, m in (("labeled", y == 1), ("nominal", y == 0)):
        d = Fb[m] - Fa[m]
        pair.append(dict(group=g, windows=int(m.sum()),
                         **{f"change {f}": float(d[:, i].mean()) for i, f in enumerate(NAMES)},
                         **{f"share {f} up": float((d[:, i] > 1e-6).mean()) for i, f in enumerate(NAMES)}))
    pd.DataFrame(pair).to_csv(os.path.join(FD.OUT, f"diag_limiter_paired_day{day}.csv"), index=False)

    Fr = src["real"][0]
    subsets = {"all": list(range(6))}
    for f in USED:
        subsets[f"only {f}"] = [NAMES.index(f)]
        subsets[f"without {f}"] = [i for i in range(6) if NAMES[i] != f]
    sub, pred = [], []
    for s in ("in use", "limiter"):
        F, yy = src[s]
        for k, cols in subsets.items():
            a, b = [], []
            for r in range(REPEATS):
                clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4,
                                             class_weight="balanced").fit(F[:, cols], yy)
                p = clf.predict_proba(Fr[:, cols])[:, 1]
                a.append(roc_auc_score(yr, p))
                b.append(balanced_accuracy_score(yr, p > 0.5))
                if k == "all":
                    pred.append(dict(source=s, repeat=r, share_predicted_labeled=float((p > 0.5).mean()),
                                     mean_p_real_labeled=float(p[yr == 1].mean()),
                                     mean_p_real_nominal=float(p[yr == 0].mean()),
                                     importance=";".join(f"{n} {v:.3f}" for n, v in
                                                         zip(NAMES, clf.feature_importances_))))
            sub.append(dict(source=s, features=k, AUC=float(np.mean(a)), balanced_accuracy=float(np.mean(b))))
            print(f"{s:8s} {k:16s} AUC {np.mean(a):.3f} BA {np.mean(b):.3f}", flush=True)
    pd.DataFrame(sub).to_csv(os.path.join(FD.OUT, f"diag_limiter_subsets_day{day}.csv"), index=False)
    pd.DataFrame(pred).to_csv(os.path.join(FD.OUT, f"diag_limiter_predicted_day{day}.csv"), index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(feat).round(3).to_string())
    print(pd.DataFrame(con).round(3).to_string())
    print(pd.DataFrame(pair).round(4).to_string())
    print(pd.DataFrame(pred).groupby("source")[["share_predicted_labeled", "mean_p_real_labeled",
                                                  "mean_p_real_nominal"]].mean().round(3).to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]))
