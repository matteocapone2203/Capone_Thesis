"""
Downstream test on the fitting half, for the selection of background variants
without the held-out half.

The held-out measure composes streams for the held-out channels with incident
rows taken from fitting partners, trains a labeled-versus-nominal random forest
on the composed windows and tests it on the real held-out windows. The same
design is reproduced inside the fitting half:

  folds     the fitting channels (split 0) are divided into two folds at random
            (FOLD_SEED); each channel of one fold is paired with a channel of the
            other fold by rank of window count and covered time (the matched
            pairing of hybrid/hybrid_events.py)
  marks     every channel receives the real intervals of its partner, placed at
            the partner onset times (kept when the onset falls inside a window of
            the channel) with the partner duration in samples; raw scale and
            steps are those of the partner interval (positional match)
  streams   corrected background of background_chain/stream_background.py, with
            the variant of the slow part and of the residual (VARIANTS); shapes,
            pairing and random streams are shared by all variants, so that only
            the background differs
  windows   up to 40 labeled and as many nominal windows per channel (rule of
            hybrid_streams.chosen_windows), with the second normalization of the
            real windows (background_chain/renorm_eval.second_norm)

Measures per variant and day run, against the real fitting windows drawn by
window_eval.real_windows(fit, "fitting"):
  forest     |accuracy - 0.5| of the random forest that separates composed from
             real windows, labeled and nominal windows separately (window_eval.rf)
  downstream random forest trained on the composed windows (labeled against
             nominal), tested on the real fitting windows: balanced accuracy, F1,
             AUC (window_eval.tstr)

Outputs (improve_data/results/fitdown):
  fitdown_plan.csv, fitdown_mapping.csv       intervals and partners
  fitdown_windows_<variant>_day<d>.npz        composed windows, labels, channels
  fitdown_day<d>.csv                          measures per repeat
  fitdown_run_day<d>.log

Usage: python fitting_downstream.py [smoke] <day> [variant,variant,...]
       python fitting_downstream.py summary
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, BS)
sys.path.insert(0, os.path.join(BS, "background_chain"))
sys.path.insert(0, os.path.join(BS, "hybrid"))
sys.path.insert(0, os.path.join(BS, "timing_model"))
import stream_background as SB  # noqa: E402
import stream_limiter as SL  # noqa: E402
import window_eval as W  # noqa: E402
import timing_metrics as TM  # noqa: E402

SC, BV, HS = SB.SC, SB.BV, SB.HS
EP = HS.EP
OUT = os.path.join(HERE, "results", "fitdown")
WORKERS = 3
FOLD_SEED = 21
SHAPE_SEED = 5000
REPEATS = 5
VARIANTS = {"none": "no gain", "gain": "in use (gain 0.5)", "limiter": "limiter 0.01"}


# ----------------------------------------------------------------------------------- plan inside the fitting half

def window_spans():
    """Start and end time (s) of every window of every Mission 1 channel (hybrid_events.window_spans)."""
    m = pd.read_csv(EP.META, usecols=["Channel", "StartTime", "EndTime"])
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    sec = lambda s: (pd.to_datetime(s, utc=True, format="ISO8601") - epoch).dt.total_seconds().to_numpy()
    m["ts"], m["te"] = sec(m.StartTime), sec(m.EndTime)
    return {c: (np.sort(d.ts.values), np.sort(d.te.values)) for c, d in m.groupby("Channel")}


def inside(spans, t):
    """True when the time t falls inside one of the given intervals."""
    ts, te = spans
    i = int(np.searchsorted(ts, t, "right")) - 1
    return i >= 0 and t <= te[max(i, 0)]


def matched_order(chans, nwin, tspan, rng):
    """Channels ordered by window count and span, ties broken at random."""
    c = [chans[i] for i in rng.permutation(len(chans))]
    return sorted(c, key=lambda x: (nwin[x], tspan[x]))


def fitting_channels():
    """Fitting half of the channel split."""
    ch = EP.load()[0]
    allc = np.unique(ch.index.values)
    half = set(np.random.default_rng(BV.SPLIT).choice(allc, len(allc) // 2, replace=False))
    return [c for c in allc if c not in half]


def plan(fit, starts):
    """Intervals of every fitting channel copied from a partner of the other fold."""
    K = TM.knots()
    spans = window_spans()
    ev = pd.read_csv(os.path.join(SC.CACHE, "real_M1_events.csv"))
    nwin = {c: len(starts[c]) for c in fit}
    tspan = {c: K[c][1][-1] - K[c][1][0] for c in fit}
    length = {c: float(starts[c][-1] + EP.WINDOW) for c in fit}
    rng = np.random.default_rng(FOLD_SEED)
    perm = [fit[i] for i in rng.permutation(len(fit))]
    folds = (sorted(perm[:len(fit) // 2]), sorted(perm[len(fit) // 2:]))
    rows, mapping = [], []
    for f, (tg, sr) in enumerate(((folds[0], folds[1]), (folds[1], folds[0]))):
        a, b = matched_order(tg, nwin, tspan, rng), matched_order(sr, nwin, tspan, rng)
        for r, c in enumerate(a):
            p = b[int(round(r * (len(b) - 1) / max(len(a) - 1, 1)))]
            mapping.append(dict(channel=c, source=p, fold=f))
            e = ev[ev.channel == p].sort_values("u0")
            ku, kt = K[c]
            for pos, (cat, u0, u1) in enumerate(zip(e.cat.values, e.u0.values, e.u1.values)):
                t = float(TM.to_time(K, p, u0))
                if not inside(spans[c], t):
                    continue
                v0 = float(np.interp(t, kt, ku))
                v1 = min(v0 + float(u1 - u0), length[c] - 1)
                rows.append(dict(channel=c, source=p, position=pos, cat=cat, u0=v0, u1=max(v1, v0)))
    return pd.DataFrame(rows), pd.DataFrame(mapping)


def tasks_of(fit, starts, pl, mp):
    """Channel tasks of the fitting half with their source channels."""
    src = mp.set_index("channel").source
    tasks = []
    for i, c in enumerate(fit):
        p = pl[pl.channel == c].sort_values("u0")
        tasks.append(dict(channel=c, source=src[c], fit=list(fit), starts=starts[c],
                          cat=p.cat.map(EP.CATS.index).values.astype(int), u0=p.u0.values, u1=p.u1.values,
                          src=p.position.values.astype(int), seed=0, key=i))
    return tasks


# ------------------------------------------------------------------------------------------------- composition

def init_worker(run_path, kind):
    """Initialize a worker with the background of the variant kind."""
    SB.init(run_path)
    if kind in ("gain", "limiter"):
        SC.background = SL.background
    if kind == "limiter":
        BV.texture = SL.texture


def compose(fit, tasks, run_path, kind, log):
    """Compose the streams of all tasks of one variant in a worker pool."""
    t0 = time.time()
    res = {}
    with Pool(min(WORKERS, len(tasks)), initializer=init_worker, initargs=(run_path, kind)) as p:
        for r in p.imap_unordered(HS.compose, tasks):
            res[r["channel"]] = r
            log(f"{kind} {r['channel']:12s} {r['seconds']:5.0f}s ({len(res)}/{len(tasks)}, {time.time() - t0:.0f}s)")
    X, y, chans = [], [], []
    for t in tasks:
        c = t["channel"]
        lab = EP.window_view(t["starts"], t["cat"], t["u0"], t["u1"])[0]
        kk = sorted(res[c]["windows"])
        if not kk:
            continue
        X.append(np.stack([res[c]["windows"][k] for k in kk]).astype(np.float32))
        y.append((lab[kk] < EP.NOMINAL).astype(int))
        chans += [c] * len(kk)
    return second_norm(np.concatenate(X)), np.concatenate(y), np.array(chans)


def second_norm(X):
    """Second min-max normalization with the floor of the real windows, float16 storage (renorm_eval.second_norm)."""
    X = X.astype(np.float64)
    lo = X.min(axis=1, keepdims=True)
    rng = np.maximum(np.ptp(X, axis=1, keepdims=True), W.FLOOR)
    return ((X - lo) / rng).astype(np.float16).astype(np.float32)


# -------------------------------------------------------------------------------------------------- measures

def measures(Xg, yg, Xr, yr, variant, day):
    """Downstream and discriminator scores of one variant and day."""
    import bs_common as B
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    cu = B.cu
    rows = []
    for g in ("labeled", "nominal"):
        Fr_all, Fg_all = W.select(Xr, yr, g), W.select(Xg, yg, g)
        for r in range(REPEATS):
            a, b = W.balanced(Fr_all, Fg_all, np.random.default_rng([r, 11]))
            F = np.concatenate([cu.extract_features(a), cu.extract_features(b)])
            lab = np.r_[np.ones(len(a)), np.zeros(len(b))]
            tr, te, ytr, yte = train_test_split(F, lab, test_size=0.3, random_state=r, stratify=lab)
            clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4).fit(tr, ytr)
            rows.append(dict(day=day, variant=variant, measure=f"forest {g}", repeat=r,
                             value=abs(float((clf.predict(te) == yte).mean()) - 0.5)))
    Fg, Fr = cu.extract_features(Xg), cu.extract_features(Xr)
    for r in range(REPEATS):
        clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4, class_weight="balanced").fit(Fg, yg)
        p = clf.predict_proba(Fr)[:, 1]
        for k, v in (("downstream balanced accuracy", balanced_accuracy_score(yr, p > 0.5)),
                     ("downstream F1", f1_score(yr, p > 0.5)), ("downstream AUC", roc_auc_score(yr, p))):
            rows.append(dict(day=day, variant=variant, measure=k, repeat=r, value=float(v)))
    return rows


def main(day, kinds, smoke=False):
    """Compose and evaluate the variants of one day on the fitting half."""
    os.makedirs(OUT, exist_ok=True)
    tag = f"day{day}" + ("_smoke" if smoke else "")
    logf = open(os.path.join(OUT, f"fitdown_run_{tag}.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    run = os.path.join(BS, "longrun", f"day_seed{day}.mat")
    ch, starts, events = EP.load()
    fit = fitting_channels()
    pl, mp = plan(fit, starts)
    if not smoke:
        pl.to_csv(os.path.join(OUT, "fitdown_plan.csv"), index=False)
        mp.to_csv(os.path.join(OUT, "fitdown_mapping.csv"), index=False)
    log(f"day {day}: {len(fit)} fitting channels, {len(pl)} intervals placed, "
        f"{int((pl.groupby('channel').size().reindex(fit).fillna(0) == 0).sum())} channels without interval")
    Xr, yr, rows_r = W.real_windows(fit, "fitting")
    rch = np.array([q["channel"] for q in rows_r])
    run_fit = fit
    if smoke:
        run_fit = sorted(fit, key=lambda c: len(starts[c]))[:4]
        keep = np.isin(rch, run_fit)
        Xr, yr = Xr[keep], yr[keep]
    log(f"real fitting windows: {len(yr)}, labeled {int(yr.sum())}")
    rows = []
    for kind in kinds:
        tasks = tasks_of(run_fit, starts, pl, mp)
        SC.build_shapes(tasks, 0, np.random.default_rng(SHAPE_SEED))
        Xg, yg, cg = compose(run_fit, tasks, run, kind, log)
        np.savez_compressed(os.path.join(OUT, f"fitdown_windows_{kind}_{tag}.npz"), x=Xg.astype(np.float16),
                            label=yg, channel=cg)
        log(f"{kind}: composed windows {len(yg)}, labeled {int(yg.sum())}")
        r = measures(Xg, yg, Xr, yr, VARIANTS[kind], day)
        rows += r
        d = pd.DataFrame(r).groupby("measure").value.mean()
        log(f"{kind}: " + ", ".join(f"{k} {v:.3f}" for k, v in d.items()))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"fitdown_{tag}.csv"), index=False)
    logf.close()


def summary():
    """Average the fitting-half results over the days."""
    files = [f for f in os.listdir(OUT) if f.startswith("fitdown_day") and f.endswith(".csv") and "smoke" not in f]
    d = pd.concat([pd.read_csv(os.path.join(OUT, f)) for f in files])
    m = d.groupby(["measure", "variant", "day"]).value.mean().unstack("day")
    m["mean"] = m.mean(axis=1)
    m.round(3).to_csv(os.path.join(OUT, "fitdown_summary.csv"))
    pd.set_option("display.width", 200)
    print(m.round(3).to_string())


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["summary"]:
        summary()
    else:
        smoke = args[:1] == ["smoke"]
        args = args[1:] if smoke else args
        kinds = args[1].split(",") if len(args) > 1 else list(VARIANTS)
        main(int(args[0]), kinds, smoke)
