"""
Which window features separate the nominal stream windows from the real nominal
windows of the held-out channels (ESA Mission 1, three Simulink day runs).

Sources: the stream windows with copied marks (hybrid layer) and with generated
marks (shared-repeats variant), next to the real fitting half as reference.
Only nominal windows are used, so the comparison concerns the Simulink
background and its composition, not the fault shapes.

For every day run and source:
  disc        |accuracy - 0.5| of the random forest on the six summary features
              (same protocol as hybrid/window_eval.py, REPEATS splits)
  perm_<f>    permutation importance of feature f on the test split
              (drop of accuracy when f is shuffled), mean over the splits
  solo_<f>    |accuracy - 0.5| of a forest trained on feature f alone
  median_<f>  median of feature f, also given for the real held-out windows

Outputs (background_chain/results): nominal_importance.csv,
nominal_feature_medians.csv
Usage: python nominal_importance.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "generated_stream"))
sys.path.insert(0, os.path.join(BS, "hybrid"))
import window_eval as W  # noqa: E402
import window_eval_generated as WG  # noqa: E402

OUT = os.path.join(HERE, "results")
FEATURES = ("mean", "std", "min", "max", "range", "lag1")
DAYS = ("", "_day_seed2", "_day_seed3")
REPEATS = 5


def sources(tag):
    # The index of the real windows is written in this folder, not in the existing evaluation folders.
    """Configure the window evaluation to read the streams of one version tag."""
    W.OUT = os.path.join(OUT, "eval" + tag)
    os.makedirs(W.OUT, exist_ok=True)
    W.LAYERS = {"stream, copied marks": "hybrid_samples" + tag, "stream, generated marks": WG.LAYER + tag}
    W.generated = WG.generated
    return W.sets()


def main():
    """Permutation importance of the window features that separate generated from real nominal windows."""
    import bs_common as B
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split
    cu = B.cu
    os.makedirs(OUT, exist_ok=True)
    rows, med = [], []
    for tag in DAYS:
        (Xr, yr), src = sources(tag)
        Fr_all = cu.extract_features(W.select(Xr, yr, "nominal"))
        med.append(dict(day=tag or "_day_seed1", source="real held-out", n=len(Fr_all),
                        **{f: float(np.median(Fr_all[:, k])) for k, f in enumerate(FEATURES)}))
        for name, (X, y) in src.items():
            Fg_all = cu.extract_features(W.select(X, y, "nominal"))
            med.append(dict(day=tag or "_day_seed1", source=name, n=len(Fg_all),
                            **{f: float(np.median(Fg_all[:, k])) for k, f in enumerate(FEATURES)}))
            for r in range(REPEATS):
                rg = np.random.default_rng([r, 11])
                n = min(len(Fr_all), len(Fg_all))
                a = Fr_all[rg.choice(len(Fr_all), n, replace=False)]
                b = Fg_all[rg.choice(len(Fg_all), n, replace=False)]
                F = np.concatenate([a, b])
                lab = np.r_[np.ones(n), np.zeros(n)]
                tr, te, ytr, yte = train_test_split(F, lab, test_size=0.3, random_state=r, stratify=lab)
                clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4).fit(tr, ytr)
                row = dict(day=tag or "_day_seed1", source=name, repeat=r, n_per_side=n,
                           disc=abs(float((clf.predict(te) == yte).mean()) - 0.5))
                pi = permutation_importance(clf, te, yte, n_repeats=10, random_state=r, n_jobs=1)
                for k, f in enumerate(FEATURES):
                    row[f"perm_{f}"] = float(pi.importances_mean[k])
                    one = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4).fit(tr[:, [k]], ytr)
                    row[f"solo_{f}"] = abs(float((one.predict(te[:, [k]]) == yte).mean()) - 0.5)
                rows.append(row)
            print(f"{tag or '_day_seed1'} {name:28s} disc {np.mean([q['disc'] for q in rows[-REPEATS:]]):.3f}",
                  flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "nominal_importance.csv"), index=False, encoding="utf-8", lineterminator="\n")
    m = pd.DataFrame(med)
    m.to_csv(os.path.join(OUT, "nominal_feature_medians.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 250)
    cols = ["disc"] + [f"perm_{f}" for f in FEATURES] + [f"solo_{f}" for f in FEATURES]
    print(d.groupby("source")[cols].mean().round(3).T.to_string())
    print(m.groupby("source")[list(FEATURES)].mean().round(3).to_string())


if __name__ == "__main__":
    main()
