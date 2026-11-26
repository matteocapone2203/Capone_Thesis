"""
Summary of the held-out measure of the streams with the distance gain and the range
saturation on the three Simulink days.

Reads results/renorm_distgain/day<n>/window_eval_rf.csv and window_eval_tstr_rf.csv
and writes results/renorm_distgain/summary_distgain.csv (one row per source and day,
plus the mean over the days).

Usage: python distgain_summary.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "generated_stream"))
import samples_summary as SS  # noqa: E402

SS.R = os.path.join(HERE, "results", "renorm_distgain")

if __name__ == "__main__":
    out = SS.summary()
    path = os.path.join(SS.R, "summary_distgain.csv")
    out.round(4).to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print(out.round(3).to_string())
    print("written", path)
