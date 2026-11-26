"""
Whether the acquisition chain adds quantization levels or the source channel already
has them.

For every held-out channel of split 0, three sets of nominal windows: real windows of
the channel itself, real windows of its background source channel (fitting half, the
mapping of the frozen timing layer), and the generated stream windows of the channel
(three days pooled). Per set: median number of distinct values per window, median
number of samples at the window maximum and minimum, share of windows whose maximum or
minimum is a single sample, median standard deviation after the second normalization.

Outputs (results/): diag_source_levels.csv, diag_source_levels_run.log
Usage: python diag_source_levels.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_levels as L  # noqa: E402

D = L.D


def main():
    """Compare the quantization levels of the source channels and of the chain output."""
    logf = open(os.path.join(D.OUT, "diag_source_levels_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")

    mapping = pd.read_csv(L.MAPPING).set_index("channel").source
    t = pd.read_csv(os.path.join(D.OUT, "diag_levels.csv")).set_index("channel")
    sources = sorted(set(mapping.reindex(t.index).dropna()))
    Xs, ys, rows = D.W.real_windows(sources, "fitting")
    cs = np.array([r["channel"] for r in rows])
    src = L.per_channel(D.R.second_norm(Xs[ys == 0]), cs[ys == 0]).add_suffix(" source")
    t = t.join(src, on="source")
    keep = ["forest", "source", "levels real", "levels source", "levels generated",
            "at_max real", "at_max source", "at_max generated", "single_extreme real",
            "single_extreme source", "single_extreme generated", "std real", "std source", "std generated"]
    t = t[keep]
    t.to_csv(os.path.join(D.OUT, "diag_source_levels.csv"), encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    log(t.round(3).to_string())
    ok = t[t.forest.notna() & (t.forest < 0.45)]
    log("medians over channels that are not fully separable:")
    log(ok.drop(columns=["source"]).median().round(3).to_string())
    logf.close()


if __name__ == "__main__":
    main()
