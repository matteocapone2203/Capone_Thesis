"""
Lag-1 autocorrelation of the real nominal windows of the fitting half as a
function of their distance from the nearest labeled interval of the same
channel: does the slower background of the real labeled windows extend to the
nominal windows around the intervals?

Input: diag_labwin_windows_day1.csv of diag_labeled_windows.py (the real
windows do not depend on the day). Distance: samples between the window and
the nearest interval, in units of the window length.

Output (improve_data/results/fitdown): diag_labwin_distance.csv
Usage: python diag_labwin_distance.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitting_downstream as FD  # noqa: E402

EP = FD.EP
BINS = [0, 1, 3, 10, 30, np.inf]


def main():
    """Lag-1 autocorrelation of the real nominal windows against the distance from the faults."""
    ch, starts, events = EP.load()
    d = pd.read_csv(os.path.join(FD.OUT, "diag_labwin_windows_day1.csv"))
    rows = []
    for src in ("real", "composed"):
        e = d[d.source == src].copy()
        if src == "composed":
            pl = pd.read_csv(os.path.join(FD.OUT, "fitdown_plan.csv"))
            iv = {c: (g.u0.values, g.u1.values) for c, g in pl.groupby("channel")}
        else:
            iv = {c: (events[c][1], events[c][2]) for c in events}
        dist = []
        for c, k in zip(e.channel, e.window):
            u0, u1 = iv.get(c, (np.array([]), np.array([])))
            if len(u0) == 0:
                dist.append(np.inf)
                continue
            s = starts[c][k]
            t = s + EP.WINDOW - 1
            gap = np.maximum(np.maximum(u0 - t, s - u1), 0)
            dist.append(float(gap.min()) / EP.WINDOW)
        e["distance"] = dist
        e["bin"] = pd.cut(e.distance, BINS, right=False)
        for g, f in e[e.labeled == 0].groupby("bin", observed=True):
            rows.append(dict(source=src, distance_windows=str(g), windows=len(f),
                             median_lag1=float(f.lag1.median()), median_std=float(f["std"].median())))
        f = e[e.labeled == 1]
        rows.append(dict(source=src, distance_windows="labeled", windows=len(f),
                         median_lag1=float(f.lag1.median()), median_std=float(f["std"].median())))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(FD.OUT, "diag_labwin_distance.csv"), index=False)
    print(r.round(3).to_string())


if __name__ == "__main__":
    main()
