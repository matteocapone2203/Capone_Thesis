"""
Comparison of the datasets generated with the slow-part gain
(output/three_datasets_slowgain_split0_draws3_day1) with the datasets of the
frozen generator (frozen_generator/output/three_datasets_split0_draws3_day1).

Checks: injection lists and dataset windows byte identical (same timing layer);
lag-1 autocorrelation and standard deviation of the windows without fault,
after the same normalization of every window to the range 0 to 1, on all
channels of every draw. Read-only on both folders.

Usage: python check_slowgain_output.py
Output (new name): results/check_slowgain_output.csv
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
NEW = os.path.join(HERE, "output", "three_datasets_slowgain_split0_draws3_day1")
OLD = os.path.join(BS, "frozen_generator", "output", "three_datasets_split0_draws3_day1")
WINDOW = 10000
STRIDE = 5


def sha(path):
    """SHA-256 digest of a file."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def window_stats(x, starts, width):
    """Lag-1 autocorrelation and standard deviation of windows normalized to the range 0 to 1."""
    ac, sd = [], []
    for s in starts[::STRIDE]:
        w = np.asarray(x[s:s + width], dtype=np.float64)
        span = np.ptp(w)
        if span <= 0:
            continue
        w = (w - w.min()) / span
        d = w - w.mean()
        den = float(d @ d)
        if den > 0:
            ac.append(float(d[1:] @ d[:-1]) / den)
        sd.append(float(w.std()))
    return ac, sd


if __name__ == "__main__":
    rows = []
    for draw in sorted(os.listdir(os.path.join(NEW, "split0"))):
        a, b = os.path.join(NEW, "split0", draw), os.path.join(OLD, "split0", draw)
        same = {f: sha(os.path.join(a, f)) == sha(os.path.join(b, f)) for f in ("schedule.csv", "windows.csv")}
        w = pd.read_csv(os.path.join(a, "windows.csv"))
        width = WINDOW
        nom = w[w.label == "nominal"]
        stats = {"old": ([], []), "new": ([], [])}
        for ch, g in nom.groupby("channel"):
            starts = g.start.values
            for key, root in (("old", b), ("new", a)):
                x = np.load(os.path.join(root, "day1", f"{ch}.npy"), mmap_mode="r")
                ac, sd = window_stats(x, starts, width)
                stats[key][0].extend(ac)
                stats[key][1].extend(sd)
        rows.append(dict(draw=draw, schedule_identical=same["schedule.csv"], windows_identical=same["windows.csv"],
                         nominal_windows=len(nom), labeled_windows=int((w.label != "nominal").sum()),
                         lag1_frozen=np.mean(stats["old"][0]), lag1_gain=np.mean(stats["new"][0]),
                         std_frozen=np.mean(stats["old"][1]), std_gain=np.mean(stats["new"][1])))
        print(json.dumps(rows[-1]), flush=True)
    out = pd.DataFrame(rows)
    path = os.path.join(HERE, "results", "check_slowgain_output.csv")
    out.round(4).to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print(out.round(3).to_string(index=False))
    print("written", path)
