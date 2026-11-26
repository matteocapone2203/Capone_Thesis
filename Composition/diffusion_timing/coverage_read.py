r"""Reading of the coverage test (part 1): counts per family of quantities and per source.

Reads statistical_layer\coverage\coverage_summary.csv written by coverage_check.py and writes
coverage_by_family.csv and coverage_by_source.csv in the same folder (never overwritten). The expected
counts assume a calibrated generator: 90% of the real values inside the 5% to 95% band of the draws,
95% of the real periods covered by the one-sided distance test.

Usage:
    python coverage_read.py
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "statistical_layer", "coverage")

FAMILY = {
    "Count ratio": "counts and timing", "Count error": "counts and timing",
    "Counts per 30 days, mean": "counts and timing", "Counts per 30 days, W1": "counts and timing",
    "Counts per 30 days, paired error": "counts and timing", "Dispersion of counts per 30 days": "counts and timing",
    "Inter-event distance": "counts and timing", "Median gap (days)": "counts and timing", "Gap CV": "counts and timing",
    "Level-1 groups per incident": "groups", "Share with one level-1 group": "groups",
    "Share with no level-1 group": "groups", "Level-2 groups per incident": "groups", "Copied share": "groups",
    "Group frequency distance, level 1": "groups", "Group frequency distance, level 2": "groups",
    "Co-presence distance, level 1": "groups", "Co-presence distance, level 2": "groups",
    "Duration distance": "durations", "Median duration (s)": "durations",
    "Delay distance": "delays", "Median positive delay (s)": "delays",
}


def table(summ, key):
    """Coverage counts grouped by family of quantities or by source."""
    rows = []
    for k, d in summ.groupby(key, sort=False):
        v = d[d["Value test"].notna()]
        t = d[d["Distance test"].notna()]
        rows.append({key: k,
                     "Values tested": len(v), "Values inside": int((v["Value test"] == "inside").sum()),
                     "Values expected inside": round(0.90 * len(v), 1),
                     "Real above": int((v["Value test"] == "real above").sum()),
                     "Real below": int((v["Value test"] == "real below").sum()),
                     "Distances tested": len(t), "Distances covered": int((t["Distance test"] == "covered").sum()),
                     "Distances expected covered": round(0.95 * len(t), 1)})
    return pd.DataFrame(rows)


def main():
    """Write the coverage counts by family and by source."""
    out = {k: os.path.join(FOLDER, f"coverage_by_{k}.csv") for k in ("family", "source")}
    for p in out.values():
        if os.path.exists(p):
            raise FileExistsError(p)
    summ = pd.read_csv(os.path.join(FOLDER, "coverage_summary.csv"))
    missing = sorted(set(summ["Quantity"]) - set(FAMILY))
    if missing:
        raise KeyError(f"quantities without a family: {missing}")
    summ["Family"] = summ["Quantity"].map(FAMILY)
    fam = table(summ, "Family")
    src = table(summ, "Source")
    fam.to_csv(out["family"], index=False, encoding="utf-8", lineterminator="\n")
    src.to_csv(out["source"], index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(fam.to_string(index=False))
    print()
    print(src.to_string(index=False))
    v = summ[summ["Value test"].notna()]
    print("\nvalue rank histogram (10 bins):")
    print(pd.cut(v["Value rank"], [i / 10 for i in range(11)], include_lowest=True).value_counts(sort=False).to_string())


if __name__ == "__main__":
    main()
