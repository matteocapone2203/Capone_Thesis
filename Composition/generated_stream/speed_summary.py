"""
Summary of the streams in which the channel choice follows the incident duration
on the three Simulink days, next to the copied incidents and the generated marks
in use.

Reads results/renorm_speed/day<n>/window_eval_rf.csv and window_eval_tstr_rf.csv
and writes results/renorm_speed/summary_speed.csv (one row per source and day,
plus the mean over the days).

Usage: python speed_summary.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import samples_summary as SS  # noqa: E402

SS.R = os.path.join(HERE, "results", "renorm_speed")

if __name__ == "__main__":
    out = SS.summary()
    path = os.path.join(SS.R, "summary_speed.csv")
    out.round(4).to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print(out.round(3).to_string())
    print("written", path)
