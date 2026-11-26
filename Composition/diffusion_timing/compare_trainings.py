"""Comparison of two training runs of the timing diffusion model.

For each source, the script reports the seed mean, minimum and maximum of the
generated statistics of two summary files, the final held-out loss of every
seed and, when the generated incidents carry the column, the share of
incidents with exactly one level-1 group inside the system group set.
"""
import argparse
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
STATS = ["Mean level-1 groups generated", "Share with one level-1 group generated",
         "Share with no level-1 group generated", "Count ratio", "Median gap generated (days)",
         "Gap CV generated", "Median duration generated (s)"]
OUT_COL = "Level-1 groups switched on outside the system set"


def load_generated(tag, seeds):
    """Generated incidents of one run over the given seeds."""
    frames = []
    for seed in seeds:
        g = pd.read_csv(os.path.join(RES, f"generated_{tag}_seed{seed}.csv"))
        g["Seed"] = seed
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def group_count(text):
    """Number of groups in a semicolon-separated group string."""
    text = str(text)
    if text in ("", "nan"):
        return 0
    return len(text.split(";"))


def main():
    """Print the per-source comparison of two training runs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()
    rows = []
    for tag in (args.old, args.new):
        df = pd.read_csv(os.path.join(RES, f"train_{tag}_summary.csv"))
        for stat in STATS:
            g = df.groupby("Source")[stat]
            for source, mean in g.mean().items():
                rows.append({"Run": tag, "Statistic": stat, "Source": source, "Mean": mean,
                             "Min": g.min()[source], "Max": g.max()[source]})
        gen = load_generated(tag, args.seeds)
        if OUT_COL in gen.columns:
            n = gen["Groups level 1"].map(group_count)
            ok = (n == 1) & (gen[OUT_COL] == 0)
            per_seed = ok.groupby([gen["Source"], gen["Seed"]]).mean().unstack()
            for source in per_seed.index:
                v = per_seed.loc[source]
                rows.append({"Run": tag, "Statistic": "Share with one level-1 group inside the system set",
                             "Source": source, "Mean": v.mean(), "Min": v.min(), "Max": v.max()})
    table = pd.DataFrame(rows)
    path = os.path.join(RES, f"compare_{args.old}_{args.new}.csv")
    table.to_csv(path, index=False, encoding="utf-8")
    print(table.pivot_table(index=["Statistic", "Source"], columns="Run", values="Mean").round(3).to_string())
    for tag in (args.old, args.new):
        for seed in args.seeds:
            with open(os.path.join(RES, f"train_{tag}_seed{seed}.json"), encoding="utf-8") as fh:
                d = json.load(fh)
            last = d["held-out loss curve"][-1]
            loss = last.get("held-out loss, averaged weights", last)
            print(tag, seed, d["training steps"], {k: round(v, 3) for k, v in loss.items() if k != "step"})
    print("written", path)


if __name__ == "__main__":
    main()
