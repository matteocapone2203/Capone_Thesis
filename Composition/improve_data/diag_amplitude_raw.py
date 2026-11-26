"""
Diagnostic: size of the faults against the background in raw units, with the real
windows brought back to raw units.

The window files of the real data are stored normalized: (w - raw_min) / scale, with
scale = max(raw_max - raw_min, FLOOR) from stream_compose.window_table. The real side
of diag_amplitude.py measured these normalized files, so its real ratios describe the
normalized shape and not the raw size. Here the real window is restored as
raw_min + scale * file before the measures. The composed side of diag_amplitude.py
is already raw and is read back from results/fitclean/diag_amplitude_windows.csv.

Outputs (new names, improve_data/results/fitclean): diag_amplitude_raw_windows.csv,
diag_amplitude_raw_summary.csv

Usage: python diag_amplitude_raw.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, BS)
import diag_amplitude as DA  # noqa: E402

FD, SC, W, EP, FC = DA.FD, DA.SC, DA.W, DA.EP, DA.FC


def real_rows_raw(fit, starts, events):
    """Raw measures of the real fitting windows read from the original files."""
    win = SC.window_table().drop_duplicates("Filename").set_index("Filename")
    _, _, rows_r = W.real_windows(fit, "fitting")
    rows = []
    for q in rows_r:
        c, k = q["channel"], int(q["window"])
        lab = EP.window_view(starts[c], *events[c])[0]
        r = win.loc[q["file"]] if q["file"] in win.index else win.loc[os.path.basename(q["file"])]
        w = np.nan_to_num(np.load(q["file"]).astype(np.float64).ravel())
        m = DA.raw_measures(r.raw_min + r.scale * w)
        rows.append(dict(set="real", channel=c, window=k, labeled=int(q["labeled"]),
                         category=EP.CATS[int(lab[k])] if lab[k] < EP.NOMINAL else "nominal",
                         ptp=m[0], bulk=m[1], core=m[2]))
    return rows


def main():
    """Repeat the amplitude comparison with the real windows in raw units."""
    ch, starts, events = EP.load()
    fit = FD.fitting_channels()
    old = pd.read_csv(os.path.join(FC.OUT, "diag_amplitude_windows.csv"))
    comp = old[old.set == "composed"][["set", "channel", "window", "labeled", "category", "ptp", "bulk", "core"]]
    df = pd.concat([pd.DataFrame(real_rows_raw(fit, starts, events)), comp], ignore_index=True)
    r = DA.ratios(df)
    r.to_csv(os.path.join(FC.OUT, "diag_amplitude_raw_windows.csv"), index=False, encoding="utf-8",
             lineterminator="\n")
    cols = ["ptp ratio", "bulk ratio", "core ratio", "bulk share"]
    summ = []
    for (s, lab), g in r.groupby(["set", "labeled"]):
        for k in cols:
            q = np.percentile(g[k], [25, 50, 75, 90])
            summ.append(dict(set=s, labeled=lab, category="all", measure=k, n=len(g), q25=q[0], median=q[1],
                             q75=q[2], q90=q[3]))
    for (s, cat), g in r[r.labeled == 1].groupby(["set", "category"]):
        for k in cols:
            q = np.percentile(g[k], [25, 50, 75, 90])
            summ.append(dict(set=s, labeled=1, category=cat, measure=k, n=len(g), q25=q[0], median=q[1],
                             q75=q[2], q90=q[3]))
    sm = pd.DataFrame(summ)
    sm.to_csv(os.path.join(FC.OUT, "diag_amplitude_raw_summary.csv"), index=False, encoding="utf-8",
              lineterminator="\n")
    pd.set_option("display.width", 220)
    print(sm.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
