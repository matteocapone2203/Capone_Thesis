"""
Shape check of the frozen long streams of mission 1.

Two questions are measured on the streams already generated and evaluated with
the frozen configuration (generated marks with lengths in samples, corrected
background, three Simulink days):

  reuse     how many fault segments one stream needs per class, how many distinct
            pool segments it actually receives, and how many of them come back in
            a second plan draw. The streams take their shapes from one pool of
            the generator in use per class and split (1200 segments of 250
            samples, one segment per 10000-sample window of an interval).
  category  per fault category, how well a random forest separates generated
            windows from real held-out windows (descriptors of
            common_utils.extract_features, balanced sides, 5 repeats, |accuracy -
            0.5|), with the real windows of the fitting channels as floor; and the
            autocorrelation of the windows at lags 1, 10, 100 and 1000, compared
            by the Wasserstein distance between real and generated values.

Generated windows receive the second normalization of
background_chain/renorm_eval.py, as in every stream evaluation since 12 November.

Usage: python shape_check.py reuse
       python shape_check.py category [fresh]
Outputs (new names): frozen_generator/results/shape_reuse.csv,
shape_category_rf.csv, shape_category_acf.csv; with "fresh" the streams with
segments from the fresh pools (stream_fresh.py) are read and the outputs are
shape_category_fresh_rf.csv, shape_category_fresh_acf.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "generated_stream"))
sys.path.insert(0, os.path.join(BS, "background_chain"))
sys.path.insert(0, os.path.join(BS, "hybrid"))
sys.path.insert(0, os.path.join(BS, "longrun"))
sys.path.insert(0, BS)

RES = os.path.join(HERE, "results")
STREAMS = os.path.join(BS, "background_chain", "results", "streams")
LAYER = "generated_marks_samples_bgfix"
DAYS = {"day1": "", "day2": "_day_seed2", "day3": "_day_seed3"}
DEMO = os.path.join(HERE, "output", "demo_split0_draws2_day1", "plans")
LAGS = (1, 10, 100, 1000)
REPEATS = 5
SUFFIX = ""


def frozen_tasks(split, draw=0):
    """Channel tasks of a frozen stream for one split and draw."""
    import adopted_timing as AT
    import generate_frozen as G
    EP = G.EP
    ch, starts, _ = EP.load()
    names = np.unique(ch.index.values)
    ref, fit = G.split_channels(split, names)
    if draw == 0:
        plan = pd.read_csv(AT.PLAN.format(seed=split))
        partner = pd.read_csv(AT.MAPPING.format(seed=split)).set_index("channel").source
        tasks = []
        for i, c in enumerate(ref):
            p = plan[plan.channel == c].sort_values("u0")
            tasks.append(dict(channel=c, source=partner[c], fit=list(fit), starts=starts[c],
                              cat=p.cat.map(EP.CATS.index).values.astype(int), u0=p.u0.values, u1=p.u1.values,
                              src=p.position.values.astype(int), seed=split, key=i))
        return tasks
    return G.read_tasks(DEMO, split, draw, ref, fit, starts)


def reuse():
    """Segments needed and distinct segments received, per split, draw and class."""
    import generate_frozen as G
    SC = G.SC
    record = {}
    original = SC.draw_segments

    def recording(cname, seed, n, rng):
        """Segment draw that records the segments of each channel."""
        segs = original(cname, seed, n, rng)
        record[cname] = segs
        return segs

    SC.draw_segments = recording
    rows, received = [], {}
    cases = [(s, 0) for s in range(6)] + [(0, 1)]
    for s, d in cases:
        tasks = frozen_tasks(s, d)
        record.clear()
        SC.build_shapes(tasks, s, G.shapes_rng(s, d))
        for k, cname in enumerate(SC.CLASSES):
            segs = record.get(cname)
            if segs is None or len(segs) == 0:
                rows.append(dict(split=s, draw=d, cls=cname, intervals=0, segments_needed=0, distinct=0))
                continue
            segs = [np.asarray(r, dtype=np.float32) for r in segs]
            flat = np.array([float(np.ptp(r)) == 0.0 for r in segs])
            shaped = [r for r, f in zip(segs, flat) if not f]
            keys = {r.tobytes() for r in shaped}
            received[(s, d, cname)] = keys
            counts = pd.Series([r.tobytes() for r in shaped]).value_counts()
            rows.append(dict(split=s, draw=d, cls=cname, intervals=int(sum((t["cat"] == k).sum() for t in tasks)),
                             segments_needed=len(segs), constant=int(flat.sum()),
                             distinct_constant=len({r.tobytes() for r, f in zip(segs, flat) if f}),
                             shaped=len(shaped), distinct=len(keys), pool_rows=1200,
                             mean_uses_per_distinct=round(len(shaped) / max(len(keys), 1), 2),
                             max_uses=int(counts.max()) if len(counts) else 0,
                             used_more_than_once=int((counts > 1).sum()) if len(counts) else 0))
        print(pd.DataFrame(rows[-3:]).to_string(index=False), flush=True)
    for cname in SC.CLASSES:
        a, b = received.get((0, 0, cname)), received.get((0, 1, cname))
        if a and b:
            rows.append(dict(split=0, draw=-1, cls=cname, intervals=-1, segments_needed=-1,
                             distinct=len(a & b), pool_rows=1200, mean_uses_per_distinct=np.nan, max_uses=-1))
    os.makedirs(RES, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "shape_reuse.csv"), index=False, lineterminator="\n")
    print(out.to_string(index=False), flush=True)


def real_category_windows(channels, tag):
    """Real fault windows per category for the given channels."""
    import window_eval as W
    EP = W.EP
    ch, starts, events = EP.load()
    m = pd.read_csv(W.RP.META, usecols=["Filename", "Channel", "StartSample"])
    files = {(r.Channel, int(r.StartSample) - 1): r.Filename for r in m.itertuples()}
    X, y = [], []
    for i, c in enumerate(channels):
        lab = EP.window_view(starts[c], *events[c])[0]
        for k in W.chosen(lab, np.random.default_rng([W.TAGS[tag], i, 7])):
            w = np.nan_to_num(np.load(files[(c, int(starts[c][k]))]).astype(np.float64).ravel())
            w = ((w - w.min()) / max(float(np.ptp(w)), W.FLOOR)).astype(np.float16)
            X.append(w.astype(np.float32))
            y.append(int(lab[k]))
    return np.array(X), np.array(y)


def generated_category_windows(day_tag):
    """Generated fault windows per category of one stream day."""
    import renorm_eval as R
    z = np.load(os.path.join(STREAMS, f"hybrid_stream_windows_{LAYER}{day_tag}.npz"))
    chans = sorted({k.split("__")[0] for k in z.keys()})
    X = np.concatenate([z[f"{c}__x"].astype(np.float32) for c in chans])
    y = np.concatenate([z[f"{c}__label"] for c in chans]).astype(int)
    return R.second_norm(X), y, chans


def acf(X, lag):
    """Autocorrelation at one lag of each row."""
    a, b = X[:, :-lag], X[:, lag:]
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.where(den > 0, (a * b).sum(axis=1) / np.maximum(den, 1e-30), np.nan)


def category():
    """Compare real and generated fault windows per category and write the table."""
    import bs_common as B
    import window_eval as W
    from scipy.stats import wasserstein_distance
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    EP = W.EP
    cu = B.cu
    ch = EP.load()[0]
    allc = np.unique(ch.index.values)
    half = set(np.random.default_rng(0).choice(allc, len(allc) // 2, replace=False))
    held = sorted(half)
    fit = [c for c in allc if c not in half]
    Xr, yr = real_category_windows(held, "held-out")
    Xf, yf = real_category_windows(fit, "fitting")
    print("real held-out", len(Xr), np.bincount(yr, minlength=4).tolist(), "fitting", np.bincount(yf, minlength=4).tolist(),
          flush=True)
    sources = {"real (other half)": (Xf, yf)}
    for day, tag in DAYS.items():
        X, y, chans = generated_category_windows(tag)
        assert chans == held, day
        sources[f"generated, {day}"] = (X, y)
        print(day, len(X), np.bincount(y, minlength=4).tolist(), flush=True)
    rf_rows, acf_rows = [], []
    feats = {}
    for k, cat in enumerate(EP.CATS + ["nominal"]):
        R_k = Xr[yr == k]
        for name, (X, y) in sources.items():
            G_k = X[y == k]
            if len(R_k) < 10 or len(G_k) < 10:
                rf_rows.append(dict(category=cat, source=name, n_real=len(R_k), n_source=len(G_k), disc=np.nan))
                continue
            for r in range(REPEATS):
                a, b = W.balanced(R_k, G_k, np.random.default_rng([r, 11, k]))
                F = np.concatenate([cu.extract_features(a), cu.extract_features(b)])
                lab = np.r_[np.ones(len(a)), np.zeros(len(b))]
                tr, te, ytr, yte = train_test_split(F, lab, test_size=0.3, random_state=r, stratify=lab)
                clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4).fit(tr, ytr)
                rf_rows.append(dict(category=cat, source=name, repeat=r, n_real=len(R_k), n_source=len(G_k),
                                    n_per_side=len(a), disc=abs(float((clf.predict(te) == yte).mean()) - 0.5)))
            for lag in LAGS:
                ar, ag = acf(R_k, lag), acf(G_k, lag)
                ar, ag = ar[np.isfinite(ar)], ag[np.isfinite(ag)]
                acf_rows.append(dict(category=cat, source=name, lag=lag, median_real=float(np.median(ar)),
                                     median_source=float(np.median(ag)), wasserstein=wasserstein_distance(ar, ag)))
            print(f"{cat:11s} {name:22s} rf {np.mean([q['disc'] for q in rf_rows[-REPEATS:]]):.3f}", flush=True)
    os.makedirs(RES, exist_ok=True)
    pd.DataFrame(rf_rows).to_csv(os.path.join(RES, f"shape_category{SUFFIX}_rf.csv"), index=False, lineterminator="\n")
    pd.DataFrame(acf_rows).to_csv(os.path.join(RES, f"shape_category{SUFFIX}_acf.csv"), index=False, lineterminator="\n")
    d = pd.DataFrame(rf_rows)
    print(d.groupby(["category", "source"]).agg(n_real=("n_real", "first"), n_source=("n_source", "first"),
                                                disc=("disc", "mean")).round(3).to_string(), flush=True)
    print(pd.DataFrame(acf_rows).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "fresh":
        STREAMS = os.path.join(HERE, "results", "streams")
        LAYER = "generated_marks_samples_bgfix_freshpool"
        SUFFIX = "_fresh"
    {"reuse": reuse, "category": category}[sys.argv[1]]()
