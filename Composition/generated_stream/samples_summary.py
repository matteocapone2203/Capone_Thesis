"""
Summary of the streams with generated marks and durations in samples on the
three Simulink days, next to the copied incidents and the beta-duration
generated marks.

Reads results/renorm_samples/day<n>/window_eval_rf.csv and
window_eval_tstr_rf.csv and writes results/renorm_samples/summary_samples.csv
(one row per source and day, plus the mean over the days).

Usage: python samples_summary.py
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results", "renorm_samples")


def summary():
    """Summary table of the streams with durations in samples over the three days."""
    rows = []
    for d in ("day1", "day2", "day3"):
        rf = pd.read_csv(os.path.join(R, d, "window_eval_rf.csv"))
        g = rf.groupby(["group", "source"])["disc"].mean().unstack(0)
        ts = pd.read_csv(os.path.join(R, d, "window_eval_tstr_rf.csv"))
        g = g.join(ts.groupby("source")[["balanced_accuracy", "AUC"]].mean())
        g["day"] = d
        rows.append(g.reset_index())
    a = pd.concat(rows, ignore_index=True)
    m = a.groupby("source", sort=False).mean(numeric_only=True).reset_index()
    m["day"] = "mean"
    return pd.concat([a, m], ignore_index=True)


if __name__ == "__main__":
    out = summary()
    path = os.path.join(R, "summary_samples.csv")
    out.round(4).to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print(out.round(3).to_string())
    print("written", path)
