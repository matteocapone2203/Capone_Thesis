"""
Where the gap of the composed labeled windows comes from: fault part against
background part, on the fitting half only.

The composed labeled windows of fitting_downstream.py (background in use) have a
lower standard deviation and a lower lag-1 autocorrelation than the real
labeled windows. Two causes are possible: the background weighs too much
against the fault (the chain), or the composed fault is smaller or less regular
than the real fault (the shapes at source amplitude). The two are separated by
splitting every labeled window into the samples inside the labeled intervals
(fault part) and the samples outside them (background part).

Interval positions: real windows use the relabeled Mission 1 intervals of their
own channel; composed windows use the intervals of fitdown_plan.csv (partner
intervals) and the window indices of hybrid_streams.chosen_windows, which is
deterministic given the task, so the saved windows are matched again without
composing.

Per labeled window, on the normalized window (values between 0 and 1):
  cover        share of samples inside the intervals
  std, lag1    standard deviation and lag-1 autocorrelation of the whole window
  lag1 in      lag-1 autocorrelation over consecutive pairs inside the intervals
  lag1 out     the same outside the intervals
  lag1 near    the same outside the intervals but within NEAR samples of them
  lag1 far     the same farther than NEAR samples from the intervals
  range out    range of the background part (1 = the background alone sets the
               window range, small = the fault sets it)
  shift        |median inside - median outside| / standard deviation outside
  spread       standard deviation inside / standard deviation outside
  step out     standard deviation of the first difference outside (fast noise of
               the background in window units)
  step in      the same inside

Tables (improve_data/results/fitdown):
  diag_labwin_parts_day<d>.csv     medians per source and category, windows
                                   with both parts (cover between 0.02 and 0.98)
  diag_labwin_cover_day<d>.csv     cover distribution per source and category
  diag_labwin_channels_day<d>.csv  per channel: median lag1 and std of labeled
                                   windows of the composed channel, of the real
                                   channel and of the real partner (the channel
                                   whose intervals were copied), and the same for
                                   nominal windows
  diag_labwin_windows_day<d>.csv   every labeled window with its measures

Usage: python diag_labeled_windows.py <day>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, BS)
import fitting_downstream as FD  # noqa: E402

W, EP, HS = FD.W, FD.EP, FD.HS
MIN_PART = 200
MIN_PAIRS = 100
NEAR = 1000


def window_mask(start, u0, u1):
    """Samples of the window starting at `start` that fall inside the intervals [u0, u1]."""
    m = np.zeros(EP.WINDOW, bool)
    for lo, hi in zip(u0, u1):
        a = int(max(np.ceil(lo - start), 0))
        b = int(min(np.floor(hi - start), EP.WINDOW - 1))
        if b >= a:
            m[a:b + 1] = True
    return m


def lag1_pairs(x, m):
    """Lag-1 correlation over consecutive pairs whose two samples are both in mask m."""
    p = np.flatnonzero(m[:-1] & m[1:])
    if len(p) < MIN_PAIRS:
        return np.nan
    a, b = x[p], x[p + 1]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def step_sd(x, m):
    """Spread of the steps inside the fault part, or missing when too few pairs exist."""
    p = np.flatnonzero(m[:-1] & m[1:])
    return float(np.diff(x)[p].std()) if len(p) >= MIN_PAIRS else np.nan


def measures(x, m):
    """Measures of the fault part and of the background part of a labeled window."""
    x = x.astype(np.float64)
    o = ~m
    r = dict(cover=float(m.mean()), std=float(x.std()), lag1=lag1_pairs(x, np.ones_like(m)))
    both = m.sum() >= MIN_PART and o.sum() >= MIN_PART
    r["lag1 in"] = lag1_pairs(x, m)
    r["lag1 out"] = lag1_pairs(x, o)
    near = (np.convolve(m.astype(float), np.ones(2 * NEAR + 1), "same") > 0.5) & o
    r["lag1 near"] = lag1_pairs(x, near)
    r["lag1 far"] = lag1_pairs(x, o & ~near)
    r["step in"] = step_sd(x, m)
    r["step out"] = step_sd(x, o)
    if both:
        so = float(x[o].std())
        r["range out"] = float(np.ptp(x[o]))
        r["shift"] = abs(float(np.median(x[m]) - np.median(x[o]))) / max(so, 1e-6)
        r["spread"] = float(x[m].std()) / max(so, 1e-6)
    else:
        r["range out"] = r["shift"] = r["spread"] = np.nan
    return r


def composed_index(fit, starts, pl, mp):
    """Window indices and labels of the saved composed windows, channel by channel in the saved order."""
    tasks = FD.tasks_of(fit, starts, pl, mp)
    out = []
    for t in tasks:
        kk = HS.chosen_windows(t)
        lab = EP.window_view(t["starts"], t["cat"], t["u0"], t["u1"])[0]
        for k in kk:
            out.append(dict(channel=t["channel"], window=int(k), cat=int(lab[k]), u0=t["u0"], u1=t["u1"]))
    return out


def main(day):
    """Compare the fault and background parts of composed and real labeled windows."""
    ch, starts, events = EP.load()
    fit = FD.fitting_channels()
    pl = pd.read_csv(os.path.join(FD.OUT, "fitdown_plan.csv"))
    mp = pd.read_csv(os.path.join(FD.OUT, "fitdown_mapping.csv"))
    partner = mp.set_index("channel").source.to_dict()

    z = np.load(os.path.join(FD.OUT, f"fitdown_windows_gain_day{day}.npz"))
    Xg, yg, cg = z["x"].astype(np.float32), z["label"], z["channel"]
    idx = composed_index(fit, starts, pl, mp)
    assert len(idx) == len(yg), (len(idx), len(yg))
    assert all(q["channel"] == c for q, c in zip(idx, cg))
    assert all(int(q["cat"] < EP.NOMINAL) == int(v) for q, v in zip(idx, yg))

    Xr, yr, rows_r = W.real_windows(fit, "fitting")

    recs = []
    for i, q in enumerate(idx):
        c, k = q["channel"], q["window"]
        m = window_mask(starts[c][k], q["u0"], q["u1"])
        recs.append(dict(source="composed", channel=c, window=k, labeled=int(yg[i]),
                         category=EP.CATS[q["cat"]] if q["cat"] < EP.NOMINAL else "nominal", **measures(Xg[i], m)))
    for i, q in enumerate(rows_r):
        c, k = q["channel"], q["window"]
        cat, u0, u1 = events[c]
        lab = EP.window_view(starts[c], cat, u0, u1)[0]
        m = window_mask(starts[c][k], u0, u1)
        recs.append(dict(source="real", channel=c, window=k, labeled=int(yr[i]),
                         category=EP.CATS[lab[k]] if lab[k] < EP.NOMINAL else "nominal", **measures(Xr[i], m)))
    d = pd.DataFrame(recs)
    d.to_csv(os.path.join(FD.OUT, f"diag_labwin_windows_day{day}.csv"), index=False)

    cols = ["std", "lag1", "lag1 in", "lag1 out", "lag1 near", "lag1 far", "range out", "shift", "spread", "step in", "step out"]
    lab = d[d.labeled == 1]
    two = lab[(lab.cover > 0.02) & (lab.cover < 0.98)]
    parts = []
    for (s, g), e in list(two.groupby(["source", "category"])) + [((s, "all"), e) for s, e in two.groupby("source")]:
        parts.append(dict(source=s, category=g, windows=len(e), **{c: float(e[c].median()) for c in cols}))
    parts = pd.DataFrame(parts).sort_values(["category", "source"])
    parts.to_csv(os.path.join(FD.OUT, f"diag_labwin_parts_day{day}.csv"), index=False)

    cov = []
    for (s, g), e in list(lab.groupby(["source", "category"])) + [((s, "all"), e) for s, e in lab.groupby("source")]:
        cov.append(dict(source=s, category=g, windows=len(e), median_cover=float(e.cover.median()),
                        share_full=float((e.cover >= 0.98).mean()), share_small=float((e.cover <= 0.02).mean()),
                        median_std=float(e["std"].median()), median_lag1=float(e.lag1.median())))
    cov = pd.DataFrame(cov).sort_values(["category", "source"])
    cov.to_csv(os.path.join(FD.OUT, f"diag_labwin_cover_day{day}.csv"), index=False)

    chan = []
    for c in fit:
        row = dict(channel=c, partner=partner.get(c))
        for s in ("composed", "real"):
            e = d[(d.source == s) & (d.channel == c)]
            for g, v in (("labeled", 1), ("nominal", 0)):
                f = e[e.labeled == v]
                row[f"{s} {g} windows"] = len(f)
                row[f"{s} {g} lag1"] = float(f.lag1.median()) if len(f) else np.nan
                row[f"{s} {g} std"] = float(f["std"].median()) if len(f) else np.nan
            f = e[e.labeled == 1]
            row[f"{s} labeled lag1 far"] = float(f["lag1 far"].median()) if len(f) else np.nan
        chan.append(row)
    chan = pd.DataFrame(chan)
    pr = chan.set_index("channel")
    for g in ("lag1", "std"):
        chan[f"partner real labeled {g}"] = chan.partner.map(pr[f"real labeled {g}"])
    chan.to_csv(os.path.join(FD.OUT, f"diag_labwin_channels_day{day}.csv"), index=False)

    pd.set_option("display.width", 250)
    print(cov.round(3).to_string())
    print(parts.round(3).to_string())
    ok = chan.dropna(subset=["composed labeled lag1", "real labeled lag1", "partner real labeled lag1"])
    w = ok["composed labeled windows"]
    print("channels with all three:", len(ok))
    for ref in ("real labeled lag1", "partner real labeled lag1"):
        gap = ok["composed labeled lag1"] - ok[ref]
        print(f"lag1 composed minus {ref}: weighted mean {np.average(gap, weights=w):.3f}, "
              f"median {gap.median():.3f}, corr {np.corrcoef(ok['composed labeled lag1'], ok[ref])[0, 1]:.2f}")
    for s in ("real", "composed"):
        q = chan.dropna(subset=[f"{s} labeled lag1 far", f"{s} nominal lag1"])
        print(f"{s}: same channel, median lag1 far from intervals {q[f'{s} labeled lag1 far'].median():.3f} "
              f"against nominal windows {q[f'{s} nominal lag1'].median():.3f} ({len(q)} channels)")


if __name__ == "__main__":
    main(int(sys.argv[1]))
