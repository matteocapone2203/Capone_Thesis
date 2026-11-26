"""
Clean fitting-half downstream test (fitting_clean_test.py, arrangement "clean") on
every set of composed windows already written by the fitting-half variant runs
(results/fitdown, distgain, rangeclip, periodic, bankblock).

All these runs share the plan, the pairing, the shapes and the random streams of
fitting_downstream.py, so that only the background differs. The original arrangement
("all") is repeated for reference.

Outputs (new names, improve_data/results/fitclean): fitclean_screen_rows.csv,
fitclean_screen_summary.csv

Usage: python fitting_clean_screen.py
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitting_clean_test as FC  # noqa: E402

FD, W = FC.FD, FC.W
FOLDERS = ("fitdown", "distgain", "rangeclip", "periodic", "bankblock")
DONE = set(FC.SOURCES.values())


def files():
    """Window files of every screened variant over the three days."""
    out = []
    for f in FOLDERS:
        for p in sorted(glob.glob(os.path.join(FC.R, f, "*_windows_*_day[123].npz"))):
            m = re.match(r".*?_windows_(.+)_day([123])\.npz$", os.path.basename(p))
            out.append((f, m.group(1), int(m.group(2)), p))
    return out


def main():
    """Run the clean downstream test on every screened variant."""
    import bs_common as B
    cu = B.cu
    os.makedirs(FC.OUT, exist_ok=True)
    fit = FD.fitting_channels()
    mp = pd.read_csv(os.path.join(FC.R, "fitdown", "fitdown_mapping.csv"))
    fold = mp.set_index("channel").fold
    Xr, yr, rows_r = W.real_windows(fit, "fitting")
    Fr = cu.extract_features(Xr)
    rfold = np.array([fold[q["channel"]] for q in rows_r])
    rows = []
    for folder, name, d, p in files():
        z = np.load(p, allow_pickle=True)
        X, y, ch = z["x"].astype(np.float32), z["label"].astype(int), z["channel"].astype(str)
        F = cu.extract_features(X)
        gfold = np.array([fold[c] for c in ch])
        base = dict(folder=folder, variant=name, day=d)
        FC.downstream(F, y, Fr, yr, rows, dict(base, arrangement="all", fold=-1))
        for f in (0, 1):
            g, t = gfold == f, rfold == f
            FC.downstream(F[g], y[g], Fr[t], yr[t], rows, dict(base, arrangement="clean", fold=f))
        print(folder, name, d, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(FC.OUT, "fitclean_screen_rows.csv"), index=False, encoding="utf-8", lineterminator="\n")
    m = df.groupby(["measure", "arrangement", "folder", "variant", "day"]).value.mean().unstack("day")
    m["mean"] = m.mean(axis=1)
    m.round(4).to_csv(os.path.join(FC.OUT, "fitclean_screen_summary.csv"), encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    print(m.round(3).to_string())


if __name__ == "__main__":
    main()
