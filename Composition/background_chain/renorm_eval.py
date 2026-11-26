"""
Re-measurement of the earlier stream-window evaluations with matched
normalization.

The real dataset files are already min-max normalized once, (raw - min) /
max(raw range, 0.02), and hybrid/window_eval.real_windows normalizes them a
second time with the same floor; the saved stream windows are normalized once.
As in stream_eval_normfix.py, every saved stream window here receives the same
second normalization and float16 storage as the real windows. Real windows,
splits, forests, downstream test and CNN are those of hybrid/window_eval.py.

Layers (saved windows of every earlier stream evaluation):
  hybrid/results                      channel renewal, incident plan, matched
                                      pairing, durations in samples (copied marks)
  generated_stream/results            generated marks, synchronized and beta durations
  conditioned_shapes/results/streams  conditioned shapes, shapes in use at the
                                      source amplitude (day 1 only)
  background_chain/results/streams    corrected background with copied and
                                      generated marks

Usage: python renorm_eval.py rf|tstr [day tag]   all layers of one day run
       python renorm_eval.py splits              downstream test over channel splits 0 to 5
       python renorm_eval.py cnn                 day 1, stream layers only (the real
                                                 sources follow an unchanged path)
Outputs (new names): background_chain/results/renorm/day<n>/window_eval_rf.csv,
window_eval_tstr_rf.csv, window_eval_real_index.csv, window_eval_cnn.csv;
background_chain/results/renorm/tstr_splits.csv, tstr_splits_summary.csv
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "hybrid"))
import window_eval as W  # noqa: E402

OUT = os.path.join(HERE, "results", "renorm")
DIRS = {"hybrid": os.path.join(BS, "hybrid", "results"),
        "generated": os.path.join(BS, "generated_stream", "results"),
        "shapes": os.path.join(BS, "conditioned_shapes", "results", "streams"),
        "bgfix": os.path.join(HERE, "results", "streams")}
# name: (directory key, layer, available on days 2 and 3)
LAYERS = {
    "stream, channel renewal": ("hybrid", "renewal", True),
    "stream, hybrid incident plan": ("hybrid", "hybrid", True),
    "stream, hybrid plan, matched pairing": ("hybrid", "hybrid_matched", True),
    "stream, copied marks": ("hybrid", "hybrid_samples", True),
    "stream, generated marks, synchronized durations": ("generated", "generated_marks_synced", True),
    "stream, generated marks": ("generated", "generated_marks_betad", True),
    "stream, conditioned shapes": ("shapes", "conditioned_plan_shapes_v1", False),
    "stream, shapes in use at the source amplitude": ("shapes", "pool_amplitude", False),
    "stream, copied marks, corrected background": ("bgfix", "hybrid_samples_bgfix", True),
    "stream, generated marks, corrected background": ("bgfix", "generated_marks_betad_bgfix", True),
}
CNN_SKIP = ("stream, generated marks, synchronized durations",)
DAYS = {"": "day1", "_day_seed2": "day2", "_day_seed3": "day3"}
_generated = W.generated


def second_norm(X):
    """Second min-max normalization with the floor of the real windows, float16 storage."""
    X = X.astype(np.float64)
    lo = X.min(axis=1, keepdims=True)
    rng = np.maximum(np.ptp(X, axis=1, keepdims=True), W.FLOOR)
    return ((X - lo) / rng).astype(np.float16).astype(np.float32)


def configure(tag, names=None):
    """Configure the window evaluation for the selected layers with matched normalization."""
    paths = {}
    for name, (key, layer, all_days) in LAYERS.items():
        if (tag and not all_days) or (names is not None and name not in names):
            continue
        paths[name] = (DIRS[key], layer + tag)
    W.LAYERS = {name: name for name in paths}

    def generated(name):
        """Generated windows of one layer read from its own folder."""
        out = W.OUT
        W.OUT = paths[name][0]
        try:
            X, y, chans = _generated(paths[name][1])
        finally:
            W.OUT = out
        return second_norm(X), y, chans

    W.generated = generated


def splits():
    """Downstream test of hybrid/tstr_splits.evaluate with the second normalization on the stream windows."""
    import pandas as pd
    import tstr_splits as TS
    import bs_common as B
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
    cu = B.cu
    names = np.unique(TS.EP.load()[0].index.values)
    rows = []
    for s in (0,) + TS.SEEDS:
        ref, fit = TS.split(s, names)
        sources = {}
        for layer, name in TS.LAYERS.items():
            f = (os.path.join(TS.HS.OUT, f"hybrid_stream_windows_{layer}.npz") if s == 0
                 else os.path.join(TS.OUT, f"windows_{layer}_seed{s}.npz"))
            if os.path.exists(f):
                X, y, chans = TS.load(f)
                assert chans == sorted(ref), (layer, s)
                sources[name] = (second_norm(X), y)
        Xr, yr, _ = W.real_windows(sorted(ref), "held-out")
        Xf, yf, _ = W.real_windows(fit, "fitting")
        sources = {"real (other half)": (Xf, yf), **sources}
        Fr = cu.extract_features(Xr)
        for name, (X, y) in sources.items():
            F = cu.extract_features(X)
            for r in range(W.REPEATS):
                clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4,
                                             class_weight="balanced").fit(F, y)
                p = clf.predict_proba(Fr)[:, 1]
                rows.append(dict(split=s, source=name, repeat=r, n_train=len(y), labeled_train=int(y.sum()),
                                 n_test=len(yr), labeled_test=int(yr.sum()),
                                 balanced_accuracy=balanced_accuracy_score(yr, p > 0.5),
                                 F1=f1_score(yr, p > 0.5), AUC=roc_auc_score(yr, p)))
            print(f"split {s} {name:60s} " + " ".join(
                f"{k} {np.mean([q[k] for q in rows[-W.REPEATS:]]):.3f}" for k in ("balanced_accuracy", "F1", "AUC")),
                flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "tstr_splits.csv"), index=False)
    d = pd.DataFrame(rows)
    per = d.groupby(["source", "split"])[["balanced_accuracy", "F1", "AUC"]].mean().reset_index()
    t = per.groupby("source")[["balanced_accuracy", "F1", "AUC"]].agg(["mean", "std", "count"])
    t.columns = [" ".join(c) for c in t.columns]
    t.to_csv(os.path.join(OUT, "tstr_splits_summary.csv"))
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if mode == "splits":
        splits()
        sys.exit(0)
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    W.OUT = os.path.join(OUT, DAYS[tag])
    os.makedirs(W.OUT, exist_ok=True)
    if mode == "cnn":
        configure(tag, [n for n in LAYERS if n not in CNN_SKIP])
        _sets = W.sets

        def sets():
            """Real and generated window sets without the other real half."""
            real, sources = _sets()
            sources.pop("real (other half)")
            return real, sources

        W.sets = sets
        W.cnn()
    else:
        configure(tag)
        {"rf": W.rf, "tstr": W.tstr}[mode]()
