"""
Diagnostic: size of the faults against the background, in raw units, real against
composed (fitting half, day 1, composition in use: slow-part gain 0.5).

The labeled-against-nominal contrast of diag_clean_contrast.py is computed on
min-max normalized windows, which hides how large a fault is with respect to the
background of its channel. Here, for every window, raw measures are taken before the
normalization:
  ptp        range of the window
  bulk       spread between the 5th and 95th percentiles
  core       spread between the 25th and 75th percentiles
For each channel the medians over its nominal windows are the background reference;
each labeled window is described by its ratios to these medians. Ratios are
dimensionless, so real channels and composed channels (whose background comes from a
source channel of the other fold) can be compared. The share of the labeled-window
range carried by the bulk (bulk / ptp) tells whether the fault widens the bulk or adds
isolated extremes.

Real windows: window_eval.real_windows(fit, "fitting"), raw values read again from
the window files. Composed windows: the same windows that fitting_downstream saves,
with stream_compose.windows_out replaced so that the raw measures are kept.

Outputs (new names, improve_data/results/fitclean): diag_amplitude_windows.csv,
diag_amplitude_summary.csv

Usage: python diag_amplitude.py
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
import chain_distance_gain as CDG  # noqa: E402
import fitting_clean_test as FC  # noqa: E402

FD, SB, SC, HS, W, EP = CDG.FD, CDG.SB, CDG.SC, CDG.HS, CDG.W, CDG.EP
DAY = 1


def raw_measures(w):
    """Peak-to-peak range and two quantile ranges of a raw window."""
    q = np.percentile(w, [5, 25, 75, 95])
    return np.array([float(np.ptp(w)), q[3] - q[0], q[2] - q[1]])


def windows_out_raw(x, st):
    """Keeps the raw measures of the windows listed in hybrid_streams._W['keep']."""
    for k in HS._W.get("keep", ()):
        HS._W["out"][k] = raw_measures(x[st[k]:st[k] + SC.WINDOW])
    return np.zeros((len(st), 1)), None


def init_worker(run_path, params):
    """Initialize a worker that keeps the raw stream windows."""
    CDG.init_worker(run_path, params)
    SC.windows_out = windows_out_raw


def composed_rows(fit, starts):
    """Raw measures of the composed fitting windows."""
    pl, mp = FD.plan(fit, starts)
    tasks = FD.tasks_of(fit, starts, pl, mp)
    SC.build_shapes(tasks, 0, np.random.default_rng(FD.SHAPE_SEED))
    run = os.path.join(BS, "longrun", f"day_seed{DAY}.mat")
    t0 = time.time()
    res = {}
    with Pool(min(FD.WORKERS, len(tasks)), initializer=init_worker,
              initargs=(run, CDG.VARIANTS["flat050"])) as p:
        for r in p.imap_unordered(HS.compose, tasks):
            res[r["channel"]] = r
    print(f"composed {len(res)} channels in {time.time() - t0:.0f}s", flush=True)
    rows = []
    for t in tasks:
        c = t["channel"]
        lab = EP.window_view(t["starts"], t["cat"], t["u0"], t["u1"])[0]
        for k in sorted(res[c]["windows"]):
            m = res[c]["windows"][k]
            rows.append(dict(set="composed", channel=c, window=int(k), labeled=int(lab[k] < EP.NOMINAL),
                             category=EP.CATS[int(lab[k])] if lab[k] < EP.NOMINAL else "nominal",
                             ptp=m[0], bulk=m[1], core=m[2]))
    return rows


def real_rows(fit, starts, events):
    """Raw measures of the real fitting windows."""
    _, yr, rows_r = W.real_windows(fit, "fitting")
    rows = []
    for q in rows_r:
        c, k = q["channel"], q["window"]
        lab = EP.window_view(starts[c], *events[c])[0]
        w = np.nan_to_num(np.load(q["file"]).astype(np.float64).ravel())
        m = raw_measures(w)
        rows.append(dict(set="real", channel=c, window=int(k), labeled=int(q["labeled"]),
                         category=EP.CATS[int(lab[k])] if lab[k] < EP.NOMINAL else "nominal",
                         ptp=m[0], bulk=m[1], core=m[2]))
    return rows


def ratios(df):
    """Ratio of labeled to nominal measures per set and channel."""
    out = []
    for (s, c), g in df.groupby(["set", "channel"]):
        nom = g[g.labeled == 0]
        if len(nom) < 3:
            continue
        ref = {k: max(float(np.median(nom[k])), 1e-12) for k in ("ptp", "bulk", "core")}
        g = g.copy()
        for k in ("ptp", "bulk", "core"):
            g[f"{k} ratio"] = g[k] / ref[k]
        g["bulk share"] = g["bulk"] / np.maximum(g["ptp"], 1e-12)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def main():
    """Compare the fault size against the background in real and composed windows."""
    ch, starts, events = EP.load()
    fit = FD.fitting_channels()
    df = pd.DataFrame(real_rows(fit, starts, events) + composed_rows(fit, starts))
    r = ratios(df)
    r.to_csv(os.path.join(FC.OUT, "diag_amplitude_windows.csv"), index=False, encoding="utf-8", lineterminator="\n")
    cols = ["ptp ratio", "bulk ratio", "core ratio", "bulk share"]
    summ = []
    for (s, lab), g in r.groupby(["set", "labeled"]):
        for k in cols:
            q = np.percentile(g[k], [25, 50, 75])
            summ.append(dict(set=s, labeled=lab, category="all", measure=k, n=len(g), q25=q[0], median=q[1], q75=q[2]))
    for (s, cat), g in r[r.labeled == 1].groupby(["set", "category"]):
        for k in cols:
            q = np.percentile(g[k], [25, 50, 75])
            summ.append(dict(set=s, labeled=1, category=cat, measure=k, n=len(g), q25=q[0], median=q[1], q75=q[2]))
    sm = pd.DataFrame(summ)
    sm.to_csv(os.path.join(FC.OUT, "diag_amplitude_summary.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 220)
    print(sm.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
