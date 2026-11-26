"""
Difference between labeled and nominal windows inside each source, on windows
normalized as the window classifiers see them (min-max per window).

For every source (real held-out half, real fitting half of split seed 0, and
the day-1 streams of every event layer) the script reports the median of the
window mean, standard deviation and lag-1 autocorrelation of labeled windows
minus the same median over nominal windows, overall and by category, with the
category composition of labeled windows.

Output (new name): hybrid/results/category_gap.csv
Usage: python category_gap.py
"""
import os

import numpy as np
import pandas as pd

import window_eval as W

EP = W.EP
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
LAYERS = ("renewal", "hybrid", "hybrid_matched", "hybrid_samples")


def feats(X):
    """Simple window features: mean, spread and shape descriptors."""
    X = X.astype(np.float64)
    m = X.mean(1)
    s = X.std(1)
    a = X - m[:, None]
    ac = (a[:, 1:] * a[:, :-1]).sum(1) / np.maximum((a * a).sum(1), 1e-12)
    return np.c_[m, s, ac]


def rows(name, F, cat):
    """Median differences between labeled and nominal windows of one source."""
    nom = cat == EP.NOMINAL
    base = np.median(F[nom], 0)
    out = []
    groups = [("all labeled", ~nom)] + [(cn, cat == k) for k, cn in enumerate(EP.CATS)]
    for grp, m in groups:
        if m.sum() == 0:
            out.append(dict(source=name, group=grp, windows=0))
            continue
        g = np.median(F[m], 0) - base
        out.append(dict(source=name, group=grp, windows=int(m.sum()), share=m.sum() / max((~nom).sum(), 1),
                        d_mean=g[0], d_std=g[1], d_acf1=g[2]))
    return out


def main():
    """Compare labeled and nominal windows inside each source and write the table."""
    ch, starts, events = EP.load()
    idx = pd.read_csv(os.path.join(RES, "window_eval_real_index.csv"))
    out = []
    for tag in ("held-out", "fitting"):
        d = idx[idx.set == tag]
        X = []
        for r in d.itertuples():
            w = np.nan_to_num(np.load(r.file).astype(np.float64).ravel())
            w = ((w - w.min()) / max(float(np.ptp(w)), W.FLOOR)).astype(np.float16)
            X.append(w.astype(np.float32))
        labs = {c: EP.window_view(starts[c], *events[c])[0] for c in d.channel.unique()}
        cat = np.array([labs[r.channel][r.window] for r in d.itertuples()])
        out += rows("real " + tag, feats(np.array(X)), cat)
    for layer in LAYERS:
        f = os.path.join(RES, f"hybrid_stream_windows_{layer}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        chans = sorted({k.split("__")[0] for k in z.keys()})
        X = np.concatenate([z[f"{c}__x"].astype(np.float32) for c in chans])
        cat = np.concatenate([z[f"{c}__label"] for c in chans])
        out += rows(layer, feats(X), cat)
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(RES, "category_gap.csv"), index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
