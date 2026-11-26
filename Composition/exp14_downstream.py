"""
Downstream test: classifiers trained on synthetic windows and tested on real faults of unseen channels.

For every seed the channels of every class are split in two halves (as in the
held-out protocol): the real windows of one half are the test set, the other
half feeds the composition (pairing bank) and the real training set. Two tasks
per source (NASA, ESA), with a random forest on the feature vector of the
standard evaluation (common_utils.extract_features):

  type     fault-type classification among the classes of the source;
           macro F1 on the real test windows
  detect   nominal versus fault: real Nominal windows (channels split in the
           same way) against the faults; balanced accuracy on real nominal and
           real fault test windows, and recall per fault class

Training sets:
  REAL      real windows of the training channels (reference)
  <method>  synthetic windows of a composition method, as many as the real
            training windows of the class
  REAL+<m>  union of the two

With FT=1 the segment pools are those of the fine-tuned model (exp13_finetune).

Usage: python exp14_downstream.py <NASA|ESA> <set1,set2,...>
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score

import bs_common as B
import exp10_noise  # noqa: F401  (registers TCSn, TCSns, TCSno)
import exp12_params  # noqa: F401  (registers TCSg, TCSgj)
import exp6_junction  # noqa: F401  (registers TCS)
import exp7_nasa_outside  # noqa: F401  (registers N3p)
import nasa_eval as NE
import tc_eval as E

CLASSES = {"NASA": ["Bias", "Drifting", "Erratic_Behavior", "Spikes"], "ESA": ["Anomalies", "Rare_Events", "Comm_Gaps"]}
FT = os.environ.get("FT", "") == "1"
if FT:
    import ConditionalDiffusionUNet_Unified as U
    POOL_DIR = os.path.join(B.HERE, "cache", "ftpools")
    E.segments_for = lambda ctx, seed, n, rng: U.snap_constant_segments(
        U.match_constant_fraction(np.load(os.path.join(POOL_DIR, f"pool_{ctx.cname}_{seed}.npy")), n, ctx.share, rng))
    NE.gen_pool = lambda cname, seed: np.load(os.path.join(POOL_DIR, f"pool_{cname}_{seed}.npy"))

_feat = {}


def feats(key, w):
    """Feature matrix of a window set, cached by key."""
    if key is None:
        return B.cu.extract_features(w)
    if key not in _feat:
        _feat[key] = B.cu.extract_features(w)
    return _feat[key]


def channel_split(channels, s, cap=B.N_MAX):
    """Split the channels into two halves and cap the number of windows taken per half."""
    ch = np.unique(channels)
    rng = np.random.default_rng(s)
    half = set(rng.choice(ch, len(ch) // 2, replace=False))
    in_test = np.array([c in half for c in channels])
    test = np.flatnonzero(in_test)
    if len(test) > cap:
        test = np.sort(rng.choice(test, cap, replace=False))
    train = np.flatnonzero(~in_test)
    if len(train) > cap:
        train = np.sort(rng.choice(train, cap, replace=False))
    return test, train, ~in_test


def nominal(src):
    """Nominal windows of one source and their channel names."""
    x = np.load(os.path.join(B.HERE, "cache", f"nominal_{src}.npy"), mmap_mode="r")
    ch = pd.read_csv(os.path.join(B.HERE, "cache", f"nominal_{src}.csv")).channel.values
    return x, ch


def as_window(x):
    """Resample a window to the common length when needed."""
    return NE.upsample(x) if len(x) != B.L else np.asarray(x, dtype=np.float32)


def run(src, sets, tag=None):
    """Train classifiers on synthetic windows and test them on real faults of unseen channels."""
    ctxs = {c: (NE.NCtx(c) if src == "NASA" else E.Ctx(c)) for c in CLASSES[src]}
    methods = NE.METHODS if src == "NASA" else E.METHODS
    nx, nch = nominal(src)
    tag = tag or f"exp14_downstream_{src}" + ("_ft" if FT else "")
    path = os.path.join(B.HERE, "results", f"{tag}.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for st in sets:
        if st in res:
            continue
        t0 = time.time()
        rows = []
        for s in B.SEEDS:
            Xtr, ytr, Xte, yte = [], [], [], []
            for k, (c, ctx) in enumerate(ctxs.items()):
                test, train, allowed = channel_split(ctx.meta.channel.values, s)
                Xte.append(feats((src, c, s, "te"), ctx.real[test])); yte += [k + 1] * len(test)
                parts = st.split("+")
                if "REAL" in parts:
                    Xtr.append(feats((src, c, s, "tr"), ctx.real[train])); ytr += [k + 1] * len(train)
                for m in (p for p in parts if p != "REAL"):
                    Xtr.append(feats(None, methods[m](ctx, s, len(train), allowed))); ytr += [k + 1] * len(train)
            n_fault_tr = len(ytr) // (2 if "+" in st else 1)
            ntest, ntrain, _ = channel_split(nch, s, cap=10 ** 9)
            rng = np.random.default_rng(s)
            ntrain = rng.choice(ntrain, min(len(ntrain), n_fault_tr), replace=False)
            ntest = rng.choice(ntest, min(len(ntest), len(yte)), replace=False)
            Ntr = feats((src, "nom", s, "tr", n_fault_tr), np.stack([as_window(nx[i]) for i in ntrain]))
            Nte = feats((src, "nom", s, "te"), np.stack([as_window(nx[i]) for i in ntest]))
            Xtr, ytr, Xte, yte = np.vstack(Xtr), np.array(ytr), np.vstack(Xte), np.array(yte)
            Xtr, Xte, Ntr, Nte = (np.nan_to_num(a) for a in (Xtr, Xte, Ntr, Nte))
            rf = RandomForestClassifier(300, n_jobs=-1, random_state=s, class_weight="balanced").fit(Xtr, ytr)
            f1 = f1_score(yte, rf.predict(Xte), average="macro")
            Xd = np.vstack([Ntr, Xtr]); yd = np.r_[np.zeros(len(Ntr)), np.ones(len(Xtr))]
            det = RandomForestClassifier(300, n_jobs=-1, random_state=s, class_weight="balanced").fit(Xd, yd)
            pn, pf = det.predict(Nte), det.predict(Xte)
            bacc = balanced_accuracy_score(np.r_[np.zeros(len(Nte)), np.ones(len(Xte))], np.r_[pn, pf])
            rec = {c: float(pf[yte == k + 1].mean()) for k, c in enumerate(ctxs)}
            rows.append(dict(f1=float(f1), bacc=float(bacc), fpr=float(pn.mean()), recall=rec))
        res[st] = rows
        json.dump(res, open(path, "w"), indent=1)
        f1s, bas = [r["f1"] for r in rows], [r["bacc"] for r in rows]
        rec = {c: round(float(np.mean([r["recall"][c] for r in rows])), 3) for c in ctxs}
        print(f"{src} {st:16s} type F1 {np.mean(f1s):.3f}+-{np.std(f1s):.3f}  detect bAcc {np.mean(bas):.3f}+-{np.std(bas):.3f} "
              f"FPR {np.mean([r['fpr'] for r in rows]):.3f} recall {rec} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2].split(","))
