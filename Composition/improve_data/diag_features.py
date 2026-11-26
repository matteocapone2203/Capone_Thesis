"""
Which window features separate the generated stream windows from the real ones.

Stream windows of the generated marks in use on the corrected background (three
Simulink days), with the second normalization of the real windows
(background_chain/renorm_eval.second_norm). Real windows: held-out channels of
split 0, drawn with the rule of hybrid/window_eval.py.

The forest of the window evaluation sees six features per window (mean, standard
deviation, minimum, maximum, range, lag-1 autocorrelation). For nominal and
labeled windows separately:
  single-feature score   |AUC - 0.5| of each feature alone (0 = no separation)
  forest importance      impurity importance of a forest trained as in window_eval.rf
  medians                median of each feature, real and generated
  drop-one score         forest score (accuracy - 0.5) without each feature
Per channel (nominal windows): forest score with real and generated windows of that
channel only, five-fold cross-validated.

Outputs (results/): diag_features.csv, diag_features_channels.csv, diag_features_run.log
Usage: python diag_features.py
"""
import os
import sys
import zlib

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import renorm_eval as R  # noqa: E402

W = R.W
OUT = os.path.join(HERE, "results")
LAYER = "generated_marks_samples_bgfix"
DAY_TAGS = ("", "_day_seed2", "_day_seed3")
NAMES = ["mean", "std", "min", "max", "range", "lag1"]
REPEATS = 3


def stream_windows(tag):
    """Generated stream windows of one day with the channel of every window."""
    z = np.load(os.path.join(R.DIRS["bgfix"], f"hybrid_stream_windows_{LAYER}{tag}.npz"))
    chans = sorted({k.split("__")[0] for k in z.keys()})
    X, y, c = [], [], []
    for ch in chans:
        x = z[f"{ch}__x"].astype(np.float32)
        X.append(x)
        y.append((z[f"{ch}__label"] < W.EP.NOMINAL).astype(int))
        c += [ch] * len(x)
    return R.second_norm(np.concatenate(X)), np.concatenate(y), np.array(c)


def forest_score(F, lab, r, cols=None):
    """Random forest accuracy on the selected feature columns."""
    cols = list(range(F.shape[1])) if cols is None else cols
    tr, te, ytr, yte = train_test_split(F[:, cols], lab, test_size=0.3, random_state=r, stratify=lab)
    clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4).fit(tr, ytr)
    return abs(float((clf.predict(te) == yte).mean()) - 0.5), clf


def main():
    """Rank the features that separate generated from real stream windows."""
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "diag_features_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    sys.path.insert(0, BS)
    import bs_common
    cu = bs_common.cu
    ch = W.EP.load()[0]
    allc = np.unique(ch.index.values)
    half = sorted(set(np.random.default_rng(0).choice(allc, len(allc) // 2, replace=False)))
    Xr, yr, rows = W.real_windows(half, "held-out")
    cr = np.array([r["channel"] for r in rows])
    Fr = cu.extract_features(Xr)
    out, per_ch = [], []
    for tag in DAY_TAGS:
        Xg, yg, cg = stream_windows(tag)
        Fg = cu.extract_features(Xg)
        day = R.DAYS[tag]
        for g, val in (("nominal", 0), ("labeled", 1)):
            a, b = Fr[yr == val], Fg[yg == val]
            for r in range(REPEATS):
                rng = np.random.default_rng([r, 11])
                n = min(len(a), len(b))
                A, Bm = a[rng.choice(len(a), n, replace=False)], b[rng.choice(len(b), n, replace=False)]
                F = np.concatenate([A, Bm])
                lab = np.r_[np.ones(n), np.zeros(n)]
                full, clf = forest_score(F, lab, r)
                row = dict(day=day, group=g, repeat=r, n_per_side=n, forest=full)
                for j, name in enumerate(NAMES):
                    auc = roc_auc_score(lab, F[:, j]) if np.ptp(F[:, j]) > 0 else 0.5
                    row[f"single {name}"] = abs(auc - 0.5)
                    row[f"importance {name}"] = float(clf.feature_importances_[j])
                    row[f"without {name}"] = forest_score(F, lab, r, [k for k in range(6) if k != j])[0]
                    row[f"median real {name}"] = float(np.median(A[:, j]))
                    row[f"median generated {name}"] = float(np.median(Bm[:, j]))
                row["share range below 1, real"] = float(np.mean(A[:, 4] < 0.999))
                row["share range below 1, generated"] = float(np.mean(Bm[:, 4] < 0.999))
                out.append(row)
            log(f"{day} {g}: forest {np.mean([o['forest'] for o in out[-REPEATS:]]):.3f}")
        for c in sorted(set(cg)):
            a, b = Fr[(cr == c) & (yr == 0)], Fg[(cg == c) & (yg == 0)]
            n = min(len(a), len(b))
            if n < 10:
                continue
            rng = np.random.default_rng([zlib.crc32(c.encode()), 3])
            A, Bm = a[rng.choice(len(a), n, replace=False)], b[rng.choice(len(b), n, replace=False)]
            F = np.concatenate([A, Bm])
            lab = np.r_[np.ones(n), np.zeros(n)]
            k = min(5, n)
            acc = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=4), F, lab, cv=k)
            per_ch.append(dict(day=day, channel=c, n_per_side=n, forest=abs(float(acc.mean()) - 0.5),
                               **{f"median real {nm}": float(np.median(A[:, j])) for j, nm in enumerate(NAMES)},
                               **{f"median generated {nm}": float(np.median(Bm[:, j])) for j, nm in enumerate(NAMES)}))
    d = pd.DataFrame(out)
    d.to_csv(os.path.join(OUT, "diag_features.csv"), index=False, encoding="utf-8", lineterminator="\n")
    p = pd.DataFrame(per_ch)
    p.to_csv(os.path.join(OUT, "diag_features_channels.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 250)
    log(d.drop(columns=["day", "repeat"]).groupby("group").mean().T.round(3).to_string())
    pc = p.groupby("channel").mean(numeric_only=True).sort_values("forest", ascending=False)
    log(pc[["n_per_side", "forest", "median real std", "median generated std", "median real lag1",
            "median generated lag1", "median real mean", "median generated mean"]].round(3).to_string())
    logf.close()


if __name__ == "__main__":
    main()
