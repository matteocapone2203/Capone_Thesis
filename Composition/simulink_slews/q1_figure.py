"""
Figure of question 1: lag-1 autocorrelation of the real nominal windows of
mission 1 (fitting half, windows of regular time span) against the distance to
the nearest fault, raw and after removing the mean of each channel.

Input: results/q1_m1_fault_bins.csv, results/q1_m1_fault_bins_within.csv
Output: results/fig_q1_fault_distance.png
Usage: python q1_figure.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
LABELS = ["< 1", "1-3", "3-10", "10-30", ">= 30"]


def main():
    """Draw the lag-1 autocorrelation of the real nominal windows against the distance from faults and telecommands."""
    raw = pd.read_csv(os.path.join(OUT, "q1_m1_fault_bins.csv"))
    wi = pd.read_csv(os.path.join(OUT, "q1_m1_fault_bins_within.csv"))
    raw = raw[raw.windows == "all regular"]
    wi = wi[(wi.windows == "all regular") & (wi.view == "minus channel mean")]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = range(len(LABELS))
    ax.plot(x, raw.mean_lag1.values, "o-", color="#b5502b", label="Raw mean")
    ax.plot(x, wi.mean_lag1.values, "s-", color="#2b6cb5", label="Minus channel mean")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(LABELS)
    ax.set_xlabel("Distance to the nearest fault (windows)")
    ax.set_ylabel("Lag-1 autocorrelation")
    ax.set_title("Mission 1: the slowdown near faults is between channels")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_q1_fault_distance.png"), dpi=150)


if __name__ == "__main__":
    main()
