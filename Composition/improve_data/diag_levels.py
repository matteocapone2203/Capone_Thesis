"""
Quantization levels of the nominal windows per channel: real held-out windows against
the generated stream windows (three days pooled), with the background source channel
of the frozen mapping of split 0.

Per channel: median number of distinct values per window, median number of samples at
the window maximum and minimum, share of windows whose maximum or minimum is a single
sample, median standard deviation, forest score of diag_features_channels.csv.

Outputs (results/): diag_levels.csv, diag_levels_run.log
Usage: python diag_levels.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_extremes as E  # noqa: E402

D = E.D
MAPPING = os.path.join(D.BS, "generated_stream", "results", "generated_samples_mapping_seed0.csv")


def per_channel(X, chans):
    """Quantization-level descriptors and spread of each window, with its channel."""
    d = E.describe(X)
    d["std"] = X.std(axis=1)
    d["channel"] = chans
    return d.groupby("channel").agg(windows=("levels", "size"), levels=("levels", "median"),
                                    at_max=("at_max", "median"), at_min=("at_min", "median"),
                                    single_extreme=("single_sample_extreme", "mean"), std=("std", "median"))


def main():
    """Compare the quantization levels of real and generated nominal windows per channel."""
    logf = open(os.path.join(D.OUT, "diag_levels_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")

    ch = D.W.EP.load()[0]
    allc = np.unique(ch.index.values)
    half = sorted(set(np.random.default_rng(0).choice(allc, len(allc) // 2, replace=False)))
    Xr, yr, rows = D.W.real_windows(half, "held-out")
    cr = np.array([r["channel"] for r in rows])
    real = per_channel(Xr[yr == 0], cr[yr == 0])
    Xs, cs = [], []
    for tag in D.DAY_TAGS:
        Xg, yg, cg = D.stream_windows(tag)
        Xs.append(Xg[yg == 0])
        cs.append(cg[yg == 0])
    gen = per_channel(np.concatenate(Xs), np.concatenate(cs))
    t = real.join(gen, lsuffix=" real", rsuffix=" generated", how="outer")
    t["source"] = t.index.map(pd.read_csv(MAPPING).set_index("channel").source)
    f = os.path.join(D.OUT, "diag_features_channels.csv")
    t["forest"] = t.index.map(pd.read_csv(f).groupby("channel").forest.mean())
    t = t.sort_values("forest", ascending=False)
    t.to_csv(os.path.join(D.OUT, "diag_levels.csv"), encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    log(t.round(3).to_string())
    logf.close()


if __name__ == "__main__":
    main()
