"""
Where the long stay at the extreme levels of the real nominal windows comes from.

The real fitting nominal windows stay on their maximum for about 80 samples, the
composed windows (chain in use with the slow-part gain 0.5) for 2 to 7. Three
mechanisms can give a long stay at an extreme level:
  plateau     the slow part itself sits on the top (bottom) level for a long
              stretch: one or a few long runs at the extreme
  toggling    the signal switches many times between two levels (quantizer
              dithering or a two-state switch): many runs at the extreme
  saturation  the raw value is bounded by a limit of the channel: the raw
              maximum of many windows is the same value, the channel bound
and the composed windows can lose it because the noise added on top of the slow
part has wider tails than the real residual, so that a few noise samples set the
range of the window.

Per window, after the two normalizations of the real windows (z in 0..1):
  levels, at_max, at_min        distinct values, samples at the maximum (minimum)
  runs_max, longest_max          runs at the maximum and longest run (same for min)
  entry_steps                    median jump into a run at the maximum, in units of
                                 the smallest nonzero step of the window (1 = from
                                 the adjacent level)
  slow_range                     range of the running median (201 samples) over the
                                 window range: share of the range set by the slow part
  max_on_slow                    share of the samples at the maximum where the slow
                                 part is itself on the maximum
  resid_tail                     99.9th percentile of |z - slow| over its 90th
                                 percentile (tail weight of the residual)
  top2_share                     share of samples on the two most populated levels
  kind                           isolated (an extreme held by at most 2 samples),
                                 plateau (longest run at max or min of 50 samples or
                                 more), toggling (10 or more runs at max or min,
                                 shorter), other
For the real windows also, in raw units (stream_compose.window_table):
  on_channel_max                 raw maximum within half a converter step of the
                                 largest raw maximum of the channel (saturation)

Sources: real fitting nominal windows of split 0 and the composition with own source
(chain_ablation.py) with the chain in use and the slow-part gain 0.5, Simulink day 1.
The held-out half is not used.

Outputs (results/): diag_dwell.csv (per window), diag_dwell_summary.csv,
diag_dwell_channels.csv, diag_dwell_run.log
Usage: python diag_dwell.py [day]
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_ablation as A  # noqa: E402
import chain_ablation2 as A2  # noqa: E402

BV = A.BV
SC = A.SC
OUT = A.OUT
WORKERS = 3
GAIN = 0.5
COLS = ["levels", "at_max", "at_min", "runs_max", "runs_min", "longest_max", "longest_min", "entry_steps",
        "slow_range", "max_on_slow", "resid_tail", "top2_share", "std", "lag1"]
KINDS = ("isolated", "plateau", "toggling", "other")


def runs(mask):
    """Start and end indices of the runs of true values."""
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    s = np.flatnonzero(np.diff(m) == 1)
    e = np.flatnonzero(np.diff(m) == -1)
    return s, e


def dwell(z):
    """Dwell measures of a window already normalized twice (values in 0..1)."""
    top = z >= z.max() - 1e-3
    bot = z <= z.min() + 1e-3
    s_top, e_top = runs(top)
    s_bot, e_bot = runs(bot)
    d = np.abs(np.diff(z))
    nz = d[d > 1e-4]
    quantum = float(nz.min()) if len(nz) else 1.0
    entry = [abs(z[s] - z[s - 1]) / quantum for s in s_top if s > 0]
    slow = median_filter(z, size=201, mode="nearest")
    r = np.abs(z - slow)
    p90 = float(np.percentile(r, 90))
    vals, cnt = np.unique(np.round(z, 3), return_counts=True)
    lag1 = np.corrcoef(z[:-1], z[1:])[0, 1] if z.std() > 1e-8 else 0.0
    return np.array([len(vals), top.sum(), bot.sum(), len(s_top), len(s_bot),
                     (e_top - s_top).max(), (e_bot - s_bot).max(), np.median(entry) if entry else np.nan,
                     np.ptp(slow) / max(np.ptp(z), 1e-12), float((slow[top] >= z.max() - 1e-3).mean()),
                     float(np.percentile(r, 99.9)) / p90 if p90 > 1e-9 else np.nan,
                     np.sort(cnt)[-2:].sum() / len(z), z.std(), np.nan_to_num(lag1)], dtype=np.float64)


def normalize(w):
    """Normalize a window as in the evaluation, with half-precision rounding."""
    z = ((w - w.min()) / max(float(np.ptp(w)), BV.FLOOR)).astype(np.float16).astype(np.float64)
    return ((z - z.min()) / max(float(np.ptp(z)), BV.FLOOR)).astype(np.float16).astype(np.float64)


def dwell_raw(w):
    """Dwell measures of a raw window after normalization."""
    return dwell(normalize(np.asarray(w, dtype=np.float64)))


def kind(row):
    """Kind of stay at the extremes: isolated, long or short."""
    if min(row.at_max, row.at_min) <= 2:
        return "isolated"
    if max(row.longest_max, row.longest_min) >= 50:
        return "plateau"
    if max(row.runs_max, row.runs_min) >= 10:
        return "toggling"
    return "other"


def init(run):
    """Initialize the composition with the dwell measures."""
    A2.init(run)
    BV.features_raw = dwell_raw


def run_variant(args):
    """Compose the streams of one task with one chain variant."""
    return A2.run_variant(args)


def main(day):
    """Compare the stay at the extreme levels of real and composed nominal windows."""
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "diag_dwell_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t0 = time.time()
    run = os.path.join(A.BS, "longrun", f"day_seed{day}.mat")
    ch, starts, _ = BV.EP.load()
    allc = np.unique(ch.index.values)
    half = set(np.random.default_rng(BV.SPLIT).choice(allc, len(allc) // 2, replace=False))
    fit = [c for c in allc if c not in half]
    idx = pd.read_csv(os.path.join(BV.OUT, "eval", "window_eval_real_index.csv"))
    idx = idx[(idx.set == "fitting") & (idx.labeled == 0)]
    init(run)
    tasks = []
    for k, c in enumerate(fit):
        keep = idx[idx.channel == c].window.values
        if len(keep) and c in SC._G["src"]:
            tasks.append(dict(k=1000 + k, channel=c, source=c, starts=np.asarray(starts[c]), keep=np.sort(keep)))

    # Raw maxima of every Mission 1 window, for the saturation check of the real windows.
    win = SC.window_table()
    qraw = {c: SC._G["src"][c].get("qraw", 0.0) for c in SC._G["src"]}
    cmax = win.groupby("channel").raw_max.max()
    raw = win.set_index(["channel", "window"])[["raw_max", "raw_min"]]
    real_rows = []
    for t in tasks:
        sub = idx[idx.channel == t["channel"]]
        for wnd, f in zip(sub.window, sub.file):
            x = np.nan_to_num(np.load(f).astype(np.float64).ravel())
            rm = raw.loc[(t["channel"], wnd)] if (t["channel"], wnd) in raw.index else None
            tol = 0.5 * qraw.get(t["channel"], 0.0) + 1e-9 * max(abs(cmax[t["channel"]]), 1.0)
            on_max = float(rm is not None and rm.raw_max >= cmax[t["channel"]] - tol)
            real_rows.append([t["channel"], wnd, *dwell_raw(x), on_max])
    real = pd.DataFrame(real_rows, columns=["channel", "window"] + COLS + ["on_channel_max"]).assign(
        source="real fitting")
    log(f"{len(tasks)} fitting channels, {len(real)} real nominal windows ({time.time() - t0:.0f} s)")
    opt = dict(A.BASE, slow_factor=GAIN)
    with Pool(WORKERS, initializer=init, initargs=(run,)) as pool:
        out = pool.map(run_variant, [(t, opt) for t in tasks])
    comp = pd.DataFrame([[c, w, *m] for (c, M), t in zip(out, tasks) for w, m in zip(t["keep"], M)],
                        columns=["channel", "window"] + COLS).assign(source=f"composed, gain {GAIN}")
    log(f"composed ({time.time() - t0:.0f} s)")
    d = pd.concat([real, comp], ignore_index=True).assign(day=day)
    d["kind"] = d.apply(kind, axis=1)
    d.to_csv(os.path.join(OUT, "diag_dwell.csv"), index=False, encoding="utf-8", lineterminator="\n")
    s = d.groupby("source", sort=False)[COLS].median()
    shares = pd.crosstab(d.source, d.kind, normalize="index").reindex(columns=list(KINDS), fill_value=0.0)
    s = s.join(shares.add_prefix("share_"))
    s["on_channel_max"] = d.groupby("source", sort=False).on_channel_max.mean()
    s.to_csv(os.path.join(OUT, "diag_dwell_summary.csv"), encoding="utf-8", lineterminator="\n")
    per = d.groupby(["channel", "source"])[["at_max", "longest_max", "runs_max", "slow_range", "resid_tail",
                                           "levels"]].median().unstack("source")
    per.columns = [f"{a} | {b}" for a, b in per.columns]
    kinds = pd.crosstab([d.channel], [d.source, d.kind])
    kinds.columns = [f"n {a} | {b}" for a, b in kinds.columns]
    per = per.join(kinds).join(real.groupby("channel").on_channel_max.mean().rename("real on_channel_max"))
    per.to_csv(os.path.join(OUT, "diag_dwell_channels.csv"), encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 250)
    log(s.round(3).T.to_string())
    log("medians by kind (real):")
    log(d[d.source == "real fitting"].groupby("kind")[COLS].median().round(3).to_string())
    log("medians by kind (composed):")
    log(d[d.source != "real fitting"].groupby("kind")[COLS].median().round(3).to_string())
    log(f"done ({time.time() - t0:.0f} s)")
    logf.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
