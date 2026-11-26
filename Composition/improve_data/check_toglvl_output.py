"""
Comparison of the datasets generated with the slow-part gain and the toggles on a
fixed level (output/three_datasets_toglvl_split0_draws3_day1) with the datasets
of the frozen generator and with those generated with the slow-part gain only.

Checks: injection lists and dataset windows byte identical to the frozen
generator (same timing layer and same fault shapes); lag-1 autocorrelation,
standard deviation and number of distinct values of the windows without fault,
after the same normalization of every window to the range 0 to 1, on all
channels of every draw. Read-only on all three folders.

Usage: python check_toglvl_output.py
Output (new name): results/check_toglvl_output.csv
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
ROOTS = {
    "frozen": os.path.join(BS, "frozen_generator", "output", "three_datasets_split0_draws3_day1"),
    "gain": os.path.join(HERE, "output", "three_datasets_slowgain_split0_draws3_day1"),
    "toglvl": os.path.join(HERE, "output", "three_datasets_toglvl_split0_draws3_day1"),
}
WINDOW = 10000
STRIDE = 5


def sha(path):
    """SHA-256 digest of a file."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def window_stats(x, starts, width):
    """Lag-1 autocorrelation, standard deviation and distinct values of windows normalized to 0 to 1."""
    ac, sd, lv = [], [], []
    for s in starts[::STRIDE]:
        w = np.asarray(x[s:s + width], dtype=np.float64)
        span = np.ptp(w)
        if span <= 0:
            continue
        lv.append(len(np.unique(w)))
        w = (w - w.min()) / span
        d = w - w.mean()
        den = float(d @ d)
        if den > 0:
            ac.append(float(d[1:] @ d[:-1]) / den)
        sd.append(float(w.std()))
    return ac, sd, lv


if __name__ == "__main__":
    rows = []
    new = ROOTS["toglvl"]
    for draw in sorted(os.listdir(os.path.join(new, "split0"))):
        dirs = {k: os.path.join(r, "split0", draw) for k, r in ROOTS.items()}
        same = {f: sha(os.path.join(dirs["toglvl"], f)) == sha(os.path.join(dirs["frozen"], f))
                for f in ("schedule.csv", "windows.csv")}
        w = pd.read_csv(os.path.join(dirs["toglvl"], "windows.csv"))
        nom = w[w.label == "nominal"]
        stats = {k: ([], [], []) for k in ROOTS}
        for ch, g in nom.groupby("channel"):
            starts = g.start.values
            for key, root in dirs.items():
                x = np.load(os.path.join(root, "day1", f"{ch}.npy"), mmap_mode="r")
                for i, v in enumerate(window_stats(x, starts, WINDOW)):
                    stats[key][i].extend(v)
        row = dict(draw=draw, schedule_identical=same["schedule.csv"], windows_identical=same["windows.csv"],
                   nominal_windows=len(nom), labeled_windows=int((w.label != "nominal").sum()))
        for key in ROOTS:
            row[f"lag1_{key}"] = float(np.mean(stats[key][0]))
            row[f"std_{key}"] = float(np.mean(stats[key][1]))
            row[f"levels_median_{key}"] = float(np.median(stats[key][2]))
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = pd.DataFrame(rows)
    path = os.path.join(HERE, "results", "check_toglvl_output.csv")
    out.round(4).to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print(out.round(3).to_string(index=False))
    print("written", path)
