"""
Downstream check (tstr of window_eval.py) repeated over several channel splits.

window_eval.py uses the windows saved by hybrid_streams.py, which keeps windows
for split seed 0 only. This script composes the day-1 streams of split seeds
1 to 5 for the four event layers with the same tasks, random streams and window
rule as hybrid_streams.main, keeps the chosen windows, and runs the tstr check
for every split: a random forest separating labeled from nominal windows is
trained on each source (real fitting half, each stream layer) and tested on
the real windows of the held-out half of the same split. Split seed 0 reuses
the windows already saved by hybrid_streams.py.

Usage: python tstr_splits.py streams [layer ...]
       python tstr_splits.py eval
Outputs (new names): hybrid/results/tstr_splits/windows_<layer>_seed<s>.npz,
                     hybrid/results/tstr_splits/tstr_splits.csv,
                     hybrid/results/tstr_splits/tstr_splits_summary.csv
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import hybrid_streams as HS
import hybrid_streams_matched as HM
import hybrid_streams_samples as HSS
import window_eval as W

EP, SC = HS.EP, HS.SC
OUT = os.path.join(HS.OUT, "tstr_splits")
SEEDS = (1, 2, 3, 4, 5)
LAYERS = {"hybrid_samples": "stream, hybrid plan, matched pairing, durations in samples",
          "renewal": "stream, channel renewal",
          "hybrid_matched": "stream, hybrid plan, matched pairing",
          "hybrid": "stream, hybrid incident plan"}
TASKS = {"hybrid": HS.hybrid_tasks, "hybrid_matched": HM.matched_tasks, "hybrid_samples": HSS.samples_tasks}


def chosen(task):
    """Window rule of hybrid_streams.chosen_windows, applied to every split seed."""
    lab = EP.window_view(task["starts"], task["cat"], task["u0"], task["u1"])[0]
    rng = np.random.default_rng([task["seed"], task["key"], 3])
    a, b = np.flatnonzero(lab < EP.NOMINAL), np.flatnonzero(lab == EP.NOMINAL)
    a = rng.choice(a, min(len(a), HS.SAVE_LABELED), replace=False) if len(a) else a
    b = rng.choice(b, min(len(b), max(len(a), 5)), replace=False) if len(b) else b
    return sorted(np.r_[a, b].astype(int).tolist())


def compose(task):
    """Compose the stream of one channel task and keep the chosen windows."""
    rng = np.random.default_rng([task["seed"], task["key"], 1])
    HS._W["keep"], HS._W["out"] = chosen(task), {}
    SC.stream(task, rng)
    return dict(channel=task["channel"], windows=dict(HS._W["out"]))


def split(s, names):
    """Split the channel names into two halves with the given seed."""
    half = set(np.random.default_rng(s).choice(names, len(names) // 2, replace=False))
    return [c for c in names if c in half], [c for c in names if c not in half]


def streams(layers):
    """Compose the streams of the given layers for every channel split."""
    os.makedirs(OUT, exist_ok=True)
    ch, starts, events = EP.load()
    names = np.unique(ch.index.values)
    for layer in layers:
        for s in SEEDS:
            f = os.path.join(OUT, f"windows_{layer}_seed{s}.npz")
            if os.path.exists(f):
                continue
            ref, fit = split(s, names)
            rng = np.random.default_rng(5000 + s)
            if layer == "renewal":
                tasks = SC.tasks_for(s, ref, fit, ch, starts, events, rng)
            else:
                tasks = TASKS[layer](s, ref, fit, starts)
            SC.build_shapes(tasks, s, rng)
            labels = {t["channel"]: EP.window_view(starts[t["channel"]], t["cat"], t["u0"], t["u1"])[0] for t in tasks}
            t0, wins = time.time(), {}
            with Pool(min(HS.WORKERS, len(tasks)), initializer=HS.init, initargs=(SC.RUN,)) as p:
                for r in p.imap_unordered(compose, tasks):
                    c, kk = r["channel"], sorted(r["windows"])
                    if kk:
                        wins[f"{c}__index"] = np.array(kk, dtype=int)
                        wins[f"{c}__label"] = labels[c][kk]
                        wins[f"{c}__x"] = np.stack([r["windows"][k] for k in kk])
            np.savez_compressed(f, **wins)
            print(f"{layer} seed {s}: {len(tasks)} channels, {time.time() - t0:.0f} s", flush=True)


def load(f):
    """Windows and labels of a saved stream file."""
    z = np.load(f)
    chans = sorted({k.split("__")[0] for k in z.keys()})
    X = np.concatenate([z[f"{c}__x"].astype(np.float32) for c in chans])
    y = np.concatenate([(z[f"{c}__label"] < EP.NOMINAL).astype(int) for c in chans])
    return X, y, chans


def evaluate():
    """Run the downstream check for every split and write the table."""
    import bs_common as B
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
    cu = B.cu
    names = np.unique(EP.load()[0].index.values)
    rows = []
    for s in (0,) + SEEDS:
        ref, fit = split(s, names)
        sources = {}
        for layer, name in LAYERS.items():
            f = (os.path.join(HS.OUT, f"hybrid_stream_windows_{layer}.npz") if s == 0
                 else os.path.join(OUT, f"windows_{layer}_seed{s}.npz"))
            if os.path.exists(f):
                X, y, chans = load(f)
                assert chans == sorted(ref), (layer, s)
                sources[name] = (X, y)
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
    if sys.argv[1] == "streams":
        streams(sys.argv[2:] or list(LAYERS))
    else:
        evaluate()
