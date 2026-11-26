"""
Stage by stage descriptors of the composed background of the ESA Mission 1
streams, without fault shapes, against the real nominal windows.

The forest of nominal_importance.py works on min-max normalized windows, so the
raw level and scale of a window do not enter its features; what separates the
stream windows is the shape inside the window (spread, mean, lag-1). This
script locates the stage of the composition (longrun/stream_compose.py, not
modified) where that shape departs from the real windows.

For every held-out channel of split 0 (event_process.py) a fitting source is
drawn and the background is composed on the window grid of the channel:
  slow only        level + slope * t + dev * unit(satellite), cross-faded
  slow + texture   as the stream: acquisition chain of the source window on
                   the part each window owns
  single windows   every window composed alone from its source parameters
                   (no cross-fade), slow part and texture
Real reference: descriptors of the real nominal windows of the held-out
channels (longrun/cache/real_M1_params.csv, columns mean, std, range, acf1,
acf100) and, for the same source windows, the stored descriptors of the
source windows themselves.

Outputs (background_chain/results): nominal_stages.csv (one row per window and
stage), nominal_stages_summary.csv (quantiles per stage).
Usage: python nominal_stages.py [run.mat]
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "longrun"))
import event_process as EP  # noqa: E402
import stream_compose as SC  # noqa: E402

OUT = os.path.join(HERE, "results")
SPLIT = 0
WORKERS = 3
FEATURES = SC.FEATURES


def stages(task):
    """Descriptors of the background after each stage of the composition, for one channel task."""
    rng = np.random.default_rng([SPLIT, 91, task["k"]])
    st = task["starts"].astype(int)
    n, length = len(st), int(st[-1]) + SC.WINDOW
    src = SC._G["src"][task["source"]]
    nf = len(src["level"])
    j = np.concatenate([(rng.integers(nf) + np.arange(SC.BLOCK_W)) % nf
                        for _ in range(int(np.ceil(n / SC.BLOCK_W)))])[:n]
    sat = SC.satellite(length, rng)
    y = np.zeros(length)
    wt = np.zeros(length)
    single_slow, single_tex = [], []
    for k in range(n):
        chunk = sat[st[k]:st[k] + SC.WINDOW].astype(np.float64)
        b = SC.background(src, j[k], chunk)
        single_slow.append(b.copy())
        z = SC.texture((b - src["raw_min"][j[k]]) / src["scale"][j[k]], src, j[k], rng)
        single_tex.append(src["raw_min"][j[k]] + src["scale"][j[k]] * z)
        ov_prev = max(0, st[k - 1] + SC.WINDOW - st[k]) if k else 0
        ov_next = max(0, st[k] + SC.WINDOW - st[k + 1]) if k + 1 < n else 0
        ramp = np.ones(SC.WINDOW)
        if ov_prev:
            ramp[:ov_prev] = np.minimum(ramp[:ov_prev], (np.arange(ov_prev) + 0.5) / ov_prev)
        if ov_next:
            ramp[SC.WINDOW - ov_next:] = np.minimum(ramp[SC.WINDOW - ov_next:],
                                                    1.0 - (np.arange(ov_next) + 0.5) / ov_next)
        y[st[k]:st[k] + SC.WINDOW] += ramp * b
        wt[st[k]:st[k] + SC.WINDOW] += ramp
    cov = wt > 0
    y[cov] /= wt[cov]
    if not cov.all():
        y[~cov] = np.interp(np.flatnonzero(~cov), np.flatnonzero(cov), y[cov])
    slow, _ = SC.windows_out(y, st)
    lb = np.array([(st[k] + st[k - 1] + SC.WINDOW) // 2 if k and st[k] < st[k - 1] + SC.WINDOW else st[k]
                   for k in range(n)])
    rb = np.array([lb[k + 1] if k + 1 < n and st[k + 1] < st[k] + SC.WINDOW else st[k] + SC.WINDOW
                   for k in range(n)])
    for k in range(n):
        if rb[k] <= lb[k]:
            continue
        z = (y[lb[k]:rb[k]] - src["raw_min"][j[k]]) / src["scale"][j[k]]
        z = SC.texture(z, src, j[k], rng, (rb[k] - lb[k]) / SC.WINDOW)
        y[lb[k]:rb[k]] = src["raw_min"][j[k]] + src["scale"][j[k]] * z
    tex, _ = SC.windows_out(y, st)
    one = np.zeros((n, len(FEATURES)))
    two = np.zeros((n, len(FEATURES)))
    for k in range(n):
        one[k], _ = SC.windows_out(single_slow[k], np.array([0]))
        two[k], _ = SC.windows_out(single_tex[k], np.array([0]))
    rows = []
    for name, F in (("slow only", slow), ("slow + texture", tex), ("single windows, slow only", one),
                    ("single windows, slow + texture", two)):
        for k in range(n):
            rows.append(dict(channel=task["channel"], source=task["source"], window=k, src_window=int(j[k]),
                             stage=name, **{f: float(F[k, i]) for i, f in enumerate(FEATURES)}))
    return rows


def main(run_path):
    """Compute the stage descriptors of every channel and write the table."""
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    ch, starts, events = EP.load()
    names = np.unique(ch.index.values)
    rs = np.random.default_rng(SPLIT)
    half = sorted(set(rs.choice(names, len(names) // 2, replace=False)))
    fit = [c for c in names if c not in half]
    SC.init(run_path)
    fit = [c for c in fit if c in SC._G["src"]]
    rng = np.random.default_rng([SPLIT, 90])
    tasks = [dict(k=k, channel=c, source=str(rng.choice(fit)), starts=np.asarray(starts[c])) for k, c in enumerate(half)]
    with Pool(WORKERS, initializer=SC.init, initargs=(run_path,)) as pool:
        out = pool.map(stages, tasks)
    d = pd.DataFrame([r for rows in out for r in rows])
    p = pd.read_csv(os.path.join(SC.CACHE, "real_M1_params.csv"))
    real = p[p.channel.isin(half) & (p.label == "Nominal")]
    ref = [dict(channel=r.channel, source="", window=int(r.window), src_window=-1, stage="real held-out nominal",
                **{f: float(getattr(r, f)) for f in FEATURES}) for r in real.itertuples()]
    used = d[d.stage == "slow only"][["source", "src_window"]].drop_duplicates()
    srcw = []
    win = SC.window_table()
    for c, g in used.groupby("source"):
        # Same row order as the source arrays of stream_compose.init.
        pc = win[win.channel == c]
        pc = pc[np.isfinite(pc.level)].reset_index(drop=True)
        for jj in g.src_window:
            r = pc.iloc[int(jj)]
            srcw.append(dict(channel=c, source=c, window=int(r.window), src_window=int(jj), label=str(r.label),
                             stage="real source windows", **{f: float(r[f]) for f in FEATURES}))
    d = pd.concat([d, pd.DataFrame(ref), pd.DataFrame(srcw)], ignore_index=True)
    d.to_csv(os.path.join(OUT, "nominal_stages.csv"), index=False, encoding="utf-8", lineterminator="\n")
    s = []
    for name, g in d.groupby("stage", sort=False):
        for f in FEATURES:
            x = g[f].dropna().values
            s.append(dict(stage=name, feature=f, n=len(x), q10=np.quantile(x, 0.1), q25=np.quantile(x, 0.25),
                          median=np.median(x), q75=np.quantile(x, 0.75), q90=np.quantile(x, 0.9)))
    s = pd.DataFrame(s)
    s.to_csv(os.path.join(OUT, "nominal_stages_summary.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 220)
    print(s.round(3).to_string(index=False))
    print(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else SC.RUN)
