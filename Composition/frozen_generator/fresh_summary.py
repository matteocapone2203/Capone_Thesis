"""
Summary of the evaluation of the frozen streams with segments from fresh pools.

Reads results/renorm_fresh/day<n>/window_eval_rf.csv, window_eval_tstr_rf.csv and,
when present, window_eval_cnn.csv, and writes per day and over the three days the
mean of every measure for the pools in use and for the fresh pools, with the
difference fresh minus in use.

Usage: python fresh_summary.py
Output (new name): results/renorm_fresh/summary_fresh.csv
"""
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "renorm_fresh")
IN_USE = "stream, generated marks in samples, corrected background"
FRESH = "stream, same, segments from fresh pools"


def rows_of(day, path, kind):
    """Rows of one result file of one day, for the downstream or discriminator tables."""
    d = pd.read_csv(path)
    out = []
    if kind == "tstr":
        for m in ("balanced_accuracy", "F1", "AUC"):
            g = d.groupby("source")[m].agg(["mean", "std"])
            out.append(dict(day=day, measure=f"downstream {m}", group="", in_use=g.loc[IN_USE, "mean"],
                            fresh=g.loc[FRESH, "mean"], std_in_use=g.loc[IN_USE, "std"],
                            std_fresh=g.loc[FRESH, "std"]))
    else:
        col = "disc" if "disc" in d.columns else [c for c in d.columns if c not in ("group", "source", "repeat",
                                                                                   "n_per_side", "cls", "class")][0]
        key = "group" if "group" in d.columns else ("cls" if "cls" in d.columns else "class")
        for grp, q in d.groupby(key):
            g = q.groupby("source")[col].agg(["mean", "std"])
            if IN_USE not in g.index or FRESH not in g.index:
                continue
            out.append(dict(day=day, measure=f"{kind} separation", group=grp, in_use=g.loc[IN_USE, "mean"],
                            fresh=g.loc[FRESH, "mean"], std_in_use=g.loc[IN_USE, "std"],
                            std_fresh=g.loc[FRESH, "std"]))
    return out


def main():
    """Collect the evaluation of the fresh-pool streams over all days into one table."""
    rows = []
    for ddir in sorted(glob.glob(os.path.join(RES, "day*"))):
        day = os.path.basename(ddir)
        for name, kind in (("window_eval_rf.csv", "forest"), ("window_eval_tstr_rf.csv", "tstr"),
                           ("window_eval_cnn.csv", "cnn")):
            p = os.path.join(ddir, name)
            if os.path.exists(p):
                rows += rows_of(day, p, kind)
    d = pd.DataFrame(rows)
    mean = d.groupby(["measure", "group"], as_index=False)[["in_use", "fresh"]].mean()
    mean["day"] = "mean over days"
    d = pd.concat([d, mean], ignore_index=True)
    d["fresh_minus_in_use"] = d.fresh - d.in_use
    d.to_csv(os.path.join(RES, "summary_fresh.csv"), index=False, lineterminator="\n")
    print(d.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
