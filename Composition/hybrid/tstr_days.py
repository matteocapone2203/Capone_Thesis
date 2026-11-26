"""
Downstream check of window_eval.py (tstr mode) repeated on the streams of the
three simulated days (same event plans, different Simulink noise), for the
three event layers: channel renewal, incident plan with random channel pairing,
incident plan with matched channel pairing. The spread across days gives a
lower bound on the variability of the downstream scores between layers.

Outputs (new names): hybrid/results/tstr_days/<day>/window_eval_tstr_rf.csv,
hybrid/results/tstr_days/tstr_days_summary.csv

Usage: python tstr_days.py
"""
import os

import pandas as pd

import window_eval as W

SRC = W.OUT
_generated = W.generated
DAYS = {"day 1": "", "day 2": "_day_seed2", "day 3": "_day_seed3"}
BASE = {"stream, channel renewal": "renewal", "stream, hybrid incident plan": "hybrid",
        "stream, hybrid plan, matched pairing": "hybrid_matched"}


def main():
    """Repeat the downstream check on the streams of each day and write the table."""
    root = os.path.join(SRC, "tstr_days")
    rows = []
    for day, tag in DAYS.items():
        W.OUT = os.path.join(root, day.replace(" ", "_"))
        os.makedirs(W.OUT, exist_ok=True)
        W.LAYERS = {k: v + tag for k, v in BASE.items()}

        def generated(layer):
            """Generated windows read from the stream folder of this layer."""
            out, W.OUT = W.OUT, SRC
            try:
                return _generated(layer)
            finally:
                W.OUT = out

        W.generated = generated
        print(f"== {day}", flush=True)
        W.tstr()
        rows.append(pd.read_csv(os.path.join(W.OUT, "window_eval_tstr_rf.csv")).assign(day=day))
    d = pd.concat(rows, ignore_index=True)
    s = d.groupby(["source", "day"])[["balanced_accuracy", "F1", "AUC"]].mean()
    s.to_csv(os.path.join(root, "tstr_days_summary.csv"))
    pd.set_option("display.width", 200)
    print(s.round(3).to_string())
    print(s.groupby("source").agg(["mean", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
