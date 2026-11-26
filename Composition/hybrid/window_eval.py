"""
Window-level discriminators on the long streams of ESA Mission 1 (seed 0,
day run 1): can a classifier tell the stream windows from the real windows?

Generated windows: the normalized windows saved by hybrid_streams.py for the
held-out channels (up to 40 labeled windows and as many nominal windows per
channel), for the two event layers (channel renewal, hybrid incident plan).
Real windows: windows of the same held-out channels from the relabeled
Mission 1 dataset, drawn with the same rule (up to 40 labeled and as many
nominal per channel) with their own labels. Floor: real windows of the fitting
half against the real held-out windows, the distance between the two real
halves used by every long-run statistic.

Two discriminators, each reported as |held-out accuracy - 0.5| (0 = cannot
tell, 0.5 = always tells), separately for labeled windows, nominal windows and
all windows:
  rf    random forest of the standard evaluation on the six summary features
        (common_utils.extract_features), 70/30 split, REPEATS splits (CPU)
  cnn   raw-window 1-D CNN of exp5_xai (window and scaled first difference),
        70/30 split, CNN_SEEDS seeds, 150 epochs (GPU)

Downstream check (tstr): a random forest that separates labeled from nominal
windows is trained on each source (real fitting half, either stream layer) and
tested on the real held-out windows (balanced accuracy, F1, AUC).

Usage: python window_eval.py rf
       python window_eval.py cnn
       python window_eval.py tstr
Outputs (hybrid/results): window_eval_rf.csv, window_eval_cnn.csv,
                          window_eval_tstr_rf.csv,
                          window_eval_real_index.csv (real windows used)
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "longrun"))
sys.path.insert(0, BS)
import event_process as EP  # noqa: E402
import real_params as RP  # noqa: E402

OUT = os.path.join(HERE, "results")
LAYERS = {"stream, channel renewal": "renewal", "stream, hybrid incident plan": "hybrid"}
PER_CHANNEL = 40
MIN_NOMINAL = 5
REPEATS = 5
CNN_SEEDS = (0, 1, 2)
GROUPS = ("labeled", "nominal", "all")
TAGS = {"held-out": 0, "fitting": 1}
FLOOR = 0.02


def chosen(lab, rng):
    """Same rule as hybrid_streams.chosen_windows: up to PER_CHANNEL labeled and as many nominal (at least MIN_NOMINAL)."""
    a = np.flatnonzero(lab < EP.NOMINAL)
    b = np.flatnonzero(lab == EP.NOMINAL)
    a = rng.choice(a, min(len(a), PER_CHANNEL), replace=False) if len(a) else a
    nb = max(len(a), MIN_NOMINAL)
    b = rng.choice(b, min(len(b), nb), replace=False) if len(b) else b
    return np.sort(np.r_[a, b]).astype(int)


def real_windows(channels, tag):
    """Real windows of `channels` drawn with the generated-window rule, with labels."""
    ch, starts, events = EP.load()
    m = pd.read_csv(RP.META, usecols=["Filename", "Channel", "StartSample"])
    files = {(r.Channel, int(r.StartSample) - 1): r.Filename for r in m.itertuples()}
    X, y, rows = [], [], []
    for i, c in enumerate(channels):
        lab = EP.window_view(starts[c], *events[c])[0]
        for k in chosen(lab, np.random.default_rng([TAGS[tag], i, 7])):
            f = files[(c, int(starts[c][k]))]
            w = np.nan_to_num(np.load(f).astype(np.float64).ravel())
            # Same normalization and storage precision as the saved stream windows.
            w = ((w - w.min()) / max(float(np.ptp(w)), FLOOR)).astype(np.float16)
            X.append(w.astype(np.float32))
            y.append(int(lab[k] < EP.NOMINAL))
            rows.append(dict(set=tag, channel=c, window=int(k), labeled=y[-1], file=f))
    return np.array(X), np.array(y), rows


def generated(layer):
    """Windows and labels of one generated layer."""
    z = np.load(os.path.join(OUT, f"hybrid_stream_windows_{layer}.npz"))
    chans = sorted({k.split("__")[0] for k in z.keys()})
    X, y = [], []
    for c in chans:
        X.append(z[f"{c}__x"].astype(np.float32))
        y.append((z[f"{c}__label"] < EP.NOMINAL).astype(int))
    return np.concatenate(X), np.concatenate(y), chans


def sets():
    """Real and generated window sets used by the discriminators."""
    names = None
    gen = {}
    for name, layer in LAYERS.items():
        X, y, chans = generated(layer)
        gen[name] = (X, y)
        names = chans if names is None else names
        assert chans == names
    ch = EP.load()[0]
    allc = np.unique(ch.index.values)
    half = set(np.random.default_rng(0).choice(allc, len(allc) // 2, replace=False))
    assert set(names) == half
    fit = [c for c in allc if c not in half]
    Xr, yr, r1 = real_windows(names, "held-out")
    Xf, yf, r2 = real_windows(fit, "fitting")
    pd.DataFrame(r1 + r2).to_csv(os.path.join(OUT, "window_eval_real_index.csv"), index=False)
    sources = {"real (other half)": (Xf, yf), **gen}
    print("real held-out", len(Xr), int(yr.sum()), {k: (len(v[0]), int(v[1].sum())) for k, v in sources.items()},
          flush=True)
    return (Xr, yr), sources


def select(X, y, group):
    """Windows of one group: labeled, nominal or all."""
    if group == "labeled":
        return X[y == 1]
    if group == "nominal":
        return X[y == 0]
    return X


def balanced(a, b, rng):
    """Two samples of equal size drawn without replacement."""
    n = min(len(a), len(b))
    return a[rng.choice(len(a), n, replace=False)], b[rng.choice(len(b), n, replace=False)]


def rf():
    """Random forest discriminator between real and generated windows."""
    import bs_common as B
    cu = B.cu
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    real, sources = sets()
    rows = []
    for g in GROUPS:
        Fr_all = select(*real, g)
        for name, (X, y) in sources.items():
            Fg_all = select(X, y, g)
            for r in range(REPEATS):
                a, b = balanced(Fr_all, Fg_all, np.random.default_rng([r, 11]))
                F = np.concatenate([cu.extract_features(a), cu.extract_features(b)])
                lab = np.r_[np.ones(len(a)), np.zeros(len(b))]
                tr, te, ytr, yte = train_test_split(F, lab, test_size=0.3, random_state=r, stratify=lab)
                clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4).fit(tr, ytr)
                rows.append(dict(group=g, source=name, repeat=r, n_per_side=len(a),
                                 disc=abs(float((clf.predict(te) == yte).mean()) - 0.5)))
            print(f"rf {g:8s} {name:32s} {np.mean([q['disc'] for q in rows[-REPEATS:]]):.3f}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "window_eval_rf.csv"), index=False)
    print(d.groupby(["group", "source"]).disc.agg(["mean", "std"]).round(3).to_string(), flush=True)


def tstr():
    """Downstream use: a labeled-versus-nominal classifier trained on one source, tested on the real held-out windows."""
    import bs_common as B
    cu = B.cu
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
    (Xr, yr), sources = sets()
    Fr = cu.extract_features(Xr)
    rows = []
    for name, (X, y) in sources.items():
        F = cu.extract_features(X)
        for r in range(REPEATS):
            clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4,
                                         class_weight="balanced").fit(F, y)
            p = clf.predict_proba(Fr)[:, 1]
            rows.append(dict(source=name, repeat=r, n_train=len(y), labeled_train=int(y.sum()),
                             balanced_accuracy=balanced_accuracy_score(yr, p > 0.5),
                             F1=f1_score(yr, p > 0.5), AUC=roc_auc_score(yr, p)))
        print(f"tstr {name:32s} " + " ".join(f"{k} {np.mean([q[k] for q in rows[-REPEATS:]]):.3f}"
                                              for k in ("balanced_accuracy", "F1", "AUC")), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "window_eval_tstr_rf.csv"), index=False)
    print(d.groupby("source")[["balanced_accuracy", "F1", "AUC"]].agg(["mean", "std"]).round(3).to_string(),
          flush=True)


def cnn():
    """Convolutional discriminator between real and generated windows."""
    import torch
    import torch.nn as nn
    from sklearn.model_selection import train_test_split
    import exp5_xai as X5
    dev = X5.device
    if os.environ.get("EXP44_CPU") == "1":
        dev = torch.device("cpu")
    real, sources = sets()
    rows = []
    t0 = time.time()
    for g in GROUPS:
        Rr = select(*real, g)
        for name, (X, y) in sources.items():
            Gg = select(X, y, g)
            for s in CNN_SEEDS:
                a, b = balanced(Rr, Gg, np.random.default_rng([s, 13]))
                Xa = np.concatenate([a, b]).astype(np.float32)
                lab = np.r_[np.ones(len(a)), np.zeros(len(b))].astype(np.float32)
                tr, te = train_test_split(np.arange(len(Xa)), test_size=0.3, random_state=s, stratify=lab)
                torch.manual_seed(s)
                net = X5.WinCNN().to(dev)
                opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
                Xt = torch.from_numpy(Xa[:, None, :]).to(dev)
                yt = torch.from_numpy(lab).to(dev)
                rg = np.random.default_rng(s)
                for ep in range(150):
                    net.train()
                    for bb in np.array_split(rg.permutation(tr), max(1, len(tr) // 32)):
                        opt.zero_grad()
                        nn.functional.binary_cross_entropy_with_logits(net(Xt[bb]), yt[bb]).backward()
                        opt.step()
                net.eval()
                with torch.no_grad():
                    hits = sum(int((net(Xt[bb]) > 0).float().eq(yt[bb]).sum().item())
                               for bb in np.array_split(te, max(1, len(te) // 256)))
                acc = hits / len(te)
                rows.append(dict(group=g, source=name, seed=s, n_per_side=len(a), disc=abs(float(acc) - 0.5)))
                print(f"cnn {g:8s} {name:32s} seed {s} {rows[-1]['disc']:.3f} ({time.time() - t0:.0f} s)", flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(OUT, "window_eval_cnn.csv"), index=False)
    d = pd.DataFrame(rows)
    print(d.groupby(["group", "source"]).disc.agg(["mean", "std"]).round(3).to_string(), flush=True)


if __name__ == "__main__":
    {"rf": rf, "cnn": cnn, "tstr": tstr}[sys.argv[1]]()
