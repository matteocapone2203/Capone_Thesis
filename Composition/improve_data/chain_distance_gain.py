"""
Slow-part gain of the stream background modulated by the distance from the
planned intervals, selected on the fitting half.

Motivation (diag_labeled_windows.py, diag_labwin_distance.py): in the real
fitting windows the background is slower close to the labeled intervals (lag-1
autocorrelation of nominal windows about .34 within one window of an interval,
about .04 beyond thirty windows), while the composed background has the same
slow part everywhere. Here the gain of the slow part (the deviation term of
stream_compose.background, 0.5 in use) depends on the distance d, in window
lengths, between each composed window and the nearest planned interval of the
stream:

    g(d) = g_far + (g_near - g_far) * exp(-d / scale)

The plan drives the gain, so no real nominal window enters the background. The
stream is the corrected background of background_chain/stream_background.py
(stream_bg) with this gain; every random draw is unchanged, so the variants
differ only in the gain.

Measures per variant on the fitting half (fitting_downstream.py design):
  forest and downstream as in fitting_downstream.measures
  contrast   labeled-versus-nominal AUC of each window feature, against real
  distance   median lag-1 and std of nominal windows by distance bin, against real

Outputs (improve_data/results/distgain, new names):
  distgain_day<d>.csv, distgain_extra_day<d>.csv, distgain_windows_<v>_day<d>.npz,
  distgain_run_day<d>.log
Usage: python chain_distance_gain.py [smoke] <day> [variant,variant,...]
       python chain_distance_gain.py summary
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
import fitting_downstream as FD  # noqa: E402

SB, SC, BV, HS, W, EP = FD.SB, FD.SC, FD.BV, FD.HS, FD.W, FD.EP
OUT = os.path.join(HERE, "results", "distgain")
NAMES = ["mean", "std", "min", "max", "range", "lag1"]
BINS = [0, 1, 3, 10, 30, np.inf]
# name: (gain near the intervals, gain far from them, decay scale in windows)
VARIANTS = {
    "flat050": (0.5, 0.5, 3.0),
    "n100f025s3": (1.0, 0.25, 3.0),
    "n100f010s3": (1.0, 0.10, 3.0),
    "n075f025s3": (0.75, 0.25, 3.0),
    "n100f025s10": (1.0, 0.25, 10.0),
    "n050f010s3": (0.5, 0.10, 3.0),
    "n100f050s3": (1.0, 0.50, 3.0),
}
_P = {}


def distances(starts, u0, u1):
    """Distance, in window lengths, of every window from the nearest interval (inf without intervals)."""
    s = np.asarray(starts, dtype=float)
    if len(u0) == 0:
        return np.full(len(s), np.inf)
    t = s + EP.WINDOW - 1
    gap = np.maximum(np.maximum(np.asarray(u0)[None, :] - t[:, None], s[:, None] - np.asarray(u1)[None, :]), 0)
    return gap.min(axis=1) / EP.WINDOW


def gains(task):
    """Slow-part gain of every window, decaying from the near value to the far value with the distance from a fault."""
    g_near, g_far, scale = _P["params"]
    d = distances(task["starts"], task["u0"], task["u1"])
    return g_far + (g_near - g_far) * np.exp(-d / scale)


def stream_dist(task, rng):
    """stream_background.stream_bg with a slow-part gain per window."""
    st = task["starts"].astype(int)
    n, length = len(st), int(st[-1]) + SC.WINDOW
    src = SC._G["src"][task["source"]]
    nf = len(src["level"])
    j = np.concatenate([(rng.integers(nf) + np.arange(SC.BLOCK_W)) % nf
                        for _ in range(int(np.ceil(n / SC.BLOCK_W)))])[:n]
    sat = SC.satellite(length, rng).astype(np.float64)
    sat = BV.fftconvolve(sat, BV.shaping_fir(task["source"]), mode="same")
    g = gains(task)
    t = np.arange(SC.WINDOW)
    y = np.zeros(length)
    wt = np.zeros(length, dtype=np.float32)
    for k in range(n):
        ov_prev = max(0, st[k - 1] + SC.WINDOW - st[k]) if k else 0
        ov_next = max(0, st[k] + SC.WINDOW - st[k + 1]) if k + 1 < n else 0
        ramp = np.ones(SC.WINDOW)
        if ov_prev:
            ramp[:ov_prev] = np.minimum(ramp[:ov_prev], (np.arange(ov_prev) + 0.5) / ov_prev)
        if ov_next:
            ramp[SC.WINDOW - ov_next:] = np.minimum(ramp[SC.WINDOW - ov_next:],
                                                    1.0 - (np.arange(ov_next) + 0.5) / ov_next)
        chunk = sat[st[k]:st[k] + SC.WINDOW]
        b = src["raw_min"][j[k]] + src["scale"][j[k]] * (src["level"][j[k]] + src["slope"][j[k]] * t
                                                         + g[k] * src["dev"][j[k]] * SC.unit(chunk))
        y[st[k]:st[k] + SC.WINDOW] += ramp * b
        wt[st[k]:st[k] + SC.WINDOW] += ramp
    del sat
    cov = wt > 0
    y[cov] /= wt[cov]
    if not cov.all():
        y[~cov] = np.interp(np.flatnonzero(~cov), np.flatnonzero(cov), y[cov])
    del wt
    _, sc, jl, jr = SC._G["marks"].get(task["source"], (None,) * 4)
    for e, (u0, u1, i) in enumerate(zip(task["u0"], task["u1"], task["src"])):
        a, _ = SC.span(u0, u1, length)
        SC.place(y, a, task["shapes"][e] * sc[i], jl[i], jr[i], True, True)
    lb = np.array([(st[k] + st[k - 1] + SC.WINDOW) // 2 if k and st[k] < st[k - 1] + SC.WINDOW else st[k]
                   for k in range(n)])
    rb = np.array([lb[k + 1] if k + 1 < n and st[k + 1] < st[k] + SC.WINDOW else st[k] + SC.WINDOW
                   for k in range(n)])
    for k in range(n):
        if rb[k] <= lb[k]:
            continue
        z = (y[lb[k]:rb[k]] - src["raw_min"][j[k]]) / src["scale"][j[k]]
        z = BV.texture(z, src, j[k], rng, (rb[k] - lb[k]) / SC.WINDOW, SB.OPT)
        y[lb[k]:rb[k]] = src["raw_min"][j[k]] + src["scale"][j[k]] * z
    return SC.windows_out(y, st)


def init_worker(run_path, params):
    """Initialize a worker with the distance-gain parameters."""
    SB.init(run_path)
    _P["params"] = params
    SC.stream = stream_dist


def compose(tasks, run_path, name, log):
    """Compose the streams of all tasks of one variant in a worker pool."""
    t0 = time.time()
    res = {}
    with Pool(min(FD.WORKERS, len(tasks)), initializer=init_worker, initargs=(run_path, VARIANTS[name])) as p:
        for r in p.imap_unordered(HS.compose, tasks):
            res[r["channel"]] = r
    log(f"{name}: composed {len(res)} channels in {time.time() - t0:.0f}s")
    X, y, chans, dist = [], [], [], []
    for t in tasks:
        c = t["channel"]
        lab = EP.window_view(t["starts"], t["cat"], t["u0"], t["u1"])[0]
        kk = sorted(res[c]["windows"])
        if not kk:
            continue
        X.append(np.stack([res[c]["windows"][k] for k in kk]).astype(np.float32))
        y.append((lab[kk] < EP.NOMINAL).astype(int))
        chans += [c] * len(kk)
        dist.append(distances(t["starts"][kk], t["u0"], t["u1"]))
    return FD.second_norm(np.concatenate(X)), np.concatenate(y), np.array(chans), np.concatenate(dist)


def lag1(X):
    """Lag-1 autocorrelation of each row."""
    a, b = X[:, :-1] - X[:, :-1].mean(axis=1, keepdims=True), X[:, 1:] - X[:, 1:].mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.where(den > 0, (a * b).sum(axis=1) / np.maximum(den, 1e-300), 0.0)


def extra(F, X, y, dist, source):
    """Extra measures of the composed windows against the distance from the faults."""
    from scipy.stats import mannwhitneyu
    rows = []
    for i, n in enumerate(NAMES):
        a, b = F[y == 1, i], F[y == 0, i]
        rows.append(dict(source=source, table="contrast", key=n,
                         value=float(mannwhitneyu(a, b).statistic / (len(a) * len(b)))))
    l1, sd = lag1(X.astype(np.float64)), X.astype(np.float64).std(axis=1)
    rows.append(dict(source=source, table="labeled lag1", key="all", value=float(np.median(l1[y == 1]))))
    rows.append(dict(source=source, table="nominal lag1", key="all", value=float(np.median(l1[y == 0]))))
    b = pd.cut(dist, BINS, right=False)
    groups = [(str(g), np.asarray(b == g)) for g in b.categories] + [("no interval", ~np.isfinite(dist))]
    for g, inbin in groups:
        m = (y == 0) & inbin
        if m.sum():
            rows.append(dict(source=source, table="nominal lag1 by distance", key=g, value=float(np.median(l1[m]))))
            rows.append(dict(source=source, table="nominal std by distance", key=g, value=float(np.median(sd[m]))))
            rows.append(dict(source=source, table="nominal windows by distance", key=g, value=float(m.sum())))
    return rows


def main(day, names, smoke=False):
    """Compose and evaluate the distance-gain variants of one day."""
    import bs_common as B
    cu = B.cu
    os.makedirs(OUT, exist_ok=True)
    tag = f"day{day}" + ("_smoke" if smoke else "")
    logf = open(os.path.join(OUT, f"distgain_run_{tag}.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    run = os.path.join(BS, "longrun", f"day_seed{day}.mat")
    ch, starts, events = EP.load()
    fit = FD.fitting_channels()
    pl, mp = FD.plan(fit, starts)
    Xr, yr, rows_r = W.real_windows(fit, "fitting")
    rch = np.array([q["channel"] for q in rows_r])
    dr = np.array([distances(starts[q["channel"]][[q["window"]]], events[q["channel"]][1], events[q["channel"]][2])[0]
                   if q["channel"] in events else np.inf for q in rows_r])
    run_fit = fit
    if smoke:
        run_fit = sorted(fit, key=lambda c: len(starts[c]))[:4]
        keep = np.isin(rch, run_fit)
        Xr, yr, dr = Xr[keep], yr[keep], dr[keep]
    log(f"day {day}: real fitting windows {len(yr)}, labeled {int(yr.sum())}")
    ext = extra(cu.extract_features(Xr), Xr, yr, dr, "real")
    rows = []
    for name in names:
        tasks = FD.tasks_of(run_fit, starts, pl, mp)
        SC.build_shapes(tasks, 0, np.random.default_rng(FD.SHAPE_SEED))
        Xg, yg, cg, dg = compose(tasks, run, name, log)
        np.savez_compressed(os.path.join(OUT, f"distgain_windows_{name}_{tag}.npz"), x=Xg.astype(np.float16),
                            label=yg, channel=cg, distance=dg)
        r = FD.measures(Xg, yg, Xr, yr, name, day)
        rows += r
        e = extra(cu.extract_features(Xg), Xg, yg, dg, name)
        ext += e
        d = pd.DataFrame(r).groupby("measure").value.mean()
        log(f"{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in d.items()))
        q = pd.DataFrame(e)
        log(f"{name}: lag1 by distance " + ", ".join(
            f"{k} {v:.3f}" for k, v in q[q.table == "nominal lag1 by distance"][["key", "value"]].values))
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"distgain_{tag}.csv"), index=False)
        pd.DataFrame(ext).to_csv(os.path.join(OUT, f"distgain_extra_{tag}.csv"), index=False)
    logf.close()


def summary():
    """Average the results of the distance-gain variants over the days."""
    files = [f for f in os.listdir(OUT) if f.startswith("distgain_day") and f.endswith(".csv") and "smoke" not in f]
    d = pd.concat([pd.read_csv(os.path.join(OUT, f)) for f in files])
    m = d.groupby(["measure", "variant", "day"]).value.mean().unstack("day")
    m["mean"] = m.mean(axis=1)
    m.round(3).to_csv(os.path.join(OUT, "distgain_summary.csv"))
    pd.set_option("display.width", 200)
    print(m.round(3).to_string())


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["summary"]:
        summary()
    else:
        smoke = args[:1] == ["smoke"]
        args = args[1:] if smoke else args
        main(int(args[0]), args[1].split(",") if len(args) > 1 else list(VARIANTS), smoke)
