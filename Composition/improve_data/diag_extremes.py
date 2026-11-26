"""
Why the generated nominal windows have a lower standard deviation after normalization.

After min-max normalization the range is 1, so a low standard deviation means that a
few samples set the range while the bulk stays in a narrow band. Per nominal window:
  inner range       difference between the 99th and the 1st percentile (1 = no isolated extremes)
  central range     difference between the 90th and the 10th percentile
  levels            number of distinct values
  extreme share     share of samples above 0.9 or below 0.1
  slow share        share of the variance in a 101-sample moving average (slow part)
  at max, at min    number of samples at the window maximum (minimum)
  single sample extreme   the maximum or the minimum is reached by one sample only
  jump p99          99th percentile of the absolute step between consecutive samples
Real held-out windows against the generated windows of the three days, on the channels
that are not fully separable (diag_exclude.py) and on all channels.

Outputs (results/): diag_extremes.csv, diag_extremes_run.log
Usage: python diag_extremes.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_features as D  # noqa: E402

SEPARABLE = ["channel_42", "channel_45", "channel_46", "channel_57", "channel_58", "channel_59", "channel_60",
             "channel_65", "channel_75", "channel_76"]


def describe(X):
    """Quantiles and slow-part measures of each window."""
    q = np.quantile(X, [0.01, 0.10, 0.90, 0.99], axis=1)
    k = np.ones(101) / 101
    slow = np.array([np.convolve(x - x.mean(), k, mode="same") for x in X])
    var = X.var(axis=1)
    return pd.DataFrame(dict(inner_range=q[3] - q[0], central_range=q[2] - q[1],
                             levels=[len(np.unique(x)) for x in X],
                             extreme_share=((X > 0.9) | (X < 0.1)).mean(axis=1),
                             at_max=(X >= X.max(axis=1, keepdims=True) - 1e-3).sum(axis=1),
                             at_min=(X <= X.min(axis=1, keepdims=True) + 1e-3).sum(axis=1),
                             single_sample_extreme=((X >= X.max(axis=1, keepdims=True) - 1e-3).sum(axis=1) == 1)
                             | ((X <= X.min(axis=1, keepdims=True) + 1e-3).sum(axis=1) == 1),
                             jump_p99=np.quantile(np.abs(np.diff(X, axis=1)), 0.99, axis=1),
                             slow_share=np.where(var > 0, slow.var(axis=1) / np.maximum(var, 1e-12), np.nan)))


def main():
    """Compare the extremes of real and generated nominal windows."""
    logf = open(os.path.join(D.OUT, "diag_extremes_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")

    ch = D.W.EP.load()[0]
    allc = np.unique(ch.index.values)
    half = sorted(set(np.random.default_rng(0).choice(allc, len(allc) // 2, replace=False)))
    Xr, yr, rows = D.W.real_windows(half, "held-out")
    cr = np.array([r["channel"] for r in rows])
    parts = []
    for kind in ("all channels", "without separable channels"):
        keep = (yr == 0) & (np.isin(cr, SEPARABLE, invert=True) if kind != "all channels" else True)
        parts.append(describe(Xr[keep]).assign(source="real", channels=kind))
    for tag in D.DAY_TAGS:
        Xg, yg, cg = D.stream_windows(tag)
        for kind in ("all channels", "without separable channels"):
            keep = (yg == 0) & (np.isin(cg, SEPARABLE, invert=True) if kind != "all channels" else True)
            parts.append(describe(Xg[keep]).assign(source="generated " + D.R.DAYS[tag], channels=kind))
    d = pd.concat(parts, ignore_index=True)
    d.to_csv(os.path.join(D.OUT, "diag_extremes.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 220)
    log(d.groupby(["channels", "source"]).median(numeric_only=True).round(3).to_string())
    log("means:")
    log(d.groupby(["channels", "source"]).mean(numeric_only=True).round(3).to_string())
    logf.close()


if __name__ == "__main__":
    main()
