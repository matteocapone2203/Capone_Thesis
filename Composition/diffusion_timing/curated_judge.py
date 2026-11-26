"""Judgement of curated generation against the random draw from the same pool (rule in curated_generation.py).

Errors per source, averaged over seeds, then the median over sources:
  share quantities: absolute difference from the real test period (share with no group: real is 0);
  positive quantities: absolute log10 ratio, with log10(x + 1) for delays in seconds.
Diversity: ratio selected / random of the source mean; a drop larger than 10% fails.

Usage:
    python curated_judge.py --tag full2
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

UNUSED = [
    ("Share with one level-1 group", "Share with one level-1 group real", "Share with one level-1 group generated", "abs"),
    ("Share with no level-1 group", None, "Share with no level-1 group generated", "abs"),
    ("Gap coefficient of variation", "Gap CV real", "Gap CV generated", "log"),
    ("Gap 90th percentile", "Gap 90th percentile real (days)", "Gap 90th percentile generated (days)", "log"),
    ("Median duration", "Median duration real (s)", "Median duration generated (s)", "log"),
    ("Median level-1 delay", "Median level-1 delay real (s)", "Median level-1 delay generated (s)", "log1"),
    ("Count ratio", None, "Count ratio", "logratio"),
]
FILTERED = [
    ("Mean level-1 groups", "Mean level-1 groups real", "Mean level-1 groups generated", "log"),
    ("Median gap", "Median gap real (days)", "Median gap generated (days)", "log"),
]
DIVERSITY = ["Distinct level-1 patterns per window", "Spread of window mean log gap within a system"]


def error(d, real, gen, kind):
    """Error of a generated quantity against the real one, absolute or in log scale."""
    g = d[gen].astype(float)
    if kind == "abs":
        r = d[real].astype(float) if real else 0.0
        return (g - r).abs()
    if kind == "logratio":
        return np.log10(g).abs()
    r = d[real].astype(float)
    if kind == "log1":
        return (np.log10(g + 1) - np.log10(r + 1)).abs()
    return (np.log10(g) - np.log10(r)).abs()


def main():
    """Apply the fixed rule to the curated and random sets and print the verdict."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    t = pd.read_csv(os.path.join(RESULTS, f"curated_{a.tag}_comparison.csv"))
    rows, per_source = [], []
    for group, items in (("not used by the filter", UNUSED), ("used by the filter", FILTERED)):
        for name, real, gen, kind in items:
            if gen not in t.columns or (real and real not in t.columns):
                continue
            e = t.assign(err=error(t, real, gen, kind)).dropna(subset=["err"])
            e = e.groupby(["Draw", "Source"])["err"].mean().unstack(0)
            e = e.dropna()
            for source, r in e.iterrows():
                per_source.append({"Quantity": name, "Source": source, "Random": r["random"],
                                   "Selected": r["selected"]})
            med = e.median()
            rows.append({"Group": group, "Quantity": name, "Sources": len(e),
                         "Median error, random": med["random"], "Median error, selected": med["selected"],
                         "Sources improved": int((e["selected"] < e["random"]).sum()),
                         "Selected better": bool(med["selected"] < med["random"])})
    div = []
    for q in DIVERSITY:
        m = t.groupby(["Draw", "Source"])[q].mean().unstack(0).dropna()
        ratio = (m["selected"] / m["random"]).median()
        div.append({"Quantity": q, "Median ratio selected / random": ratio, "Drop above 10%": bool(ratio < 0.9)})
    res = pd.DataFrame(rows)
    dv = pd.DataFrame(div)
    unused = res[res["Group"] == "not used by the filter"]
    helps = int(unused["Selected better"].sum()) > len(unused) / 2 and not dv["Drop above 10%"].any()
    pd.DataFrame(per_source).to_csv(os.path.join(RESULTS, f"curated_{a.tag}_errors_by_source.csv"), index=False,
                                    encoding="utf-8", lineterminator="\n")
    res.to_csv(os.path.join(RESULTS, f"curated_{a.tag}_judgement.csv"), index=False, encoding="utf-8",
               lineterminator="\n")
    dv.to_csv(os.path.join(RESULTS, f"curated_{a.tag}_diversity.csv"), index=False, encoding="utf-8",
              lineterminator="\n")
    pd.set_option("display.width", 250)
    print(res.round(3).to_string())
    print(dv.round(3).to_string())
    print("selection helps by the fixed rule:", helps)


if __name__ == "__main__":
    main()
