"""
Upper bound of the gain from fixing the background of the fully separable channels.

The forest score on nominal and labeled windows (as in diag_features.py) is computed
with all held-out channels and again without the channels whose nominal windows are
fully separable channel by channel (forest score 0.45 or more in
diag_features_channels.csv); the same channels are removed on the real side. The
difference bounds what a better background for those channels can give.

Outputs (results/): diag_exclude.csv, diag_exclude_run.log
Usage: python diag_exclude.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_features as D  # noqa: E402

THRESHOLD = 0.45


def main():
    """Recompute the scores without the fully separable channels."""
    logf = open(os.path.join(D.OUT, "diag_exclude_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")

    sys.path.insert(0, D.BS)
    import bs_common
    cu = bs_common.cu
    p = pd.read_csv(os.path.join(D.OUT, "diag_features_channels.csv")).groupby("channel").forest.mean()
    bad = set(p[p >= THRESHOLD].index)
    log(f"excluded channels ({len(bad)}): {sorted(bad)}")
    ch = D.W.EP.load()[0]
    allc = np.unique(ch.index.values)
    half = sorted(set(np.random.default_rng(0).choice(allc, len(allc) // 2, replace=False)))
    Xr, yr, rows = D.W.real_windows(half, "held-out")
    cr = np.array([r["channel"] for r in rows])
    Fr = cu.extract_features(Xr)
    out = []
    for tag in D.DAY_TAGS:
        Xg, yg, cg = D.stream_windows(tag)
        Fg = cu.extract_features(Xg)
        for g, val in (("nominal", 0), ("labeled", 1)):
            for kind in ("all channels", "without separable channels"):
                kr = (yr == val) & (~np.isin(cr, list(bad)) if kind != "all channels" else True)
                kg = (yg == val) & (~np.isin(cg, list(bad)) if kind != "all channels" else True)
                a, b = Fr[kr], Fg[kg]
                for r in range(D.REPEATS):
                    rng = np.random.default_rng([r, 11])
                    n = min(len(a), len(b))
                    F = np.concatenate([a[rng.choice(len(a), n, replace=False)], b[rng.choice(len(b), n, replace=False)]])
                    lab = np.r_[np.ones(n), np.zeros(n)]
                    out.append(dict(day=D.R.DAYS[tag], group=g, channels=kind, repeat=r, n_per_side=n,
                                    forest=D.forest_score(F, lab, r)[0]))
    d = pd.DataFrame(out)
    d.to_csv(os.path.join(D.OUT, "diag_exclude.csv"), index=False, encoding="utf-8", lineterminator="\n")
    log(d.groupby(["group", "channels"])[["n_per_side", "forest"]].mean().round(3).to_string())
    log(d.groupby(["group", "channels", "day"]).forest.mean().unstack().round(3).to_string())
    logf.close()


if __name__ == "__main__":
    main()
