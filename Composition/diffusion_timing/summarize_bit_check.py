"""Per-source summary of the bit diagnostic (bit_check.py), weighted by generated incidents.

Usage:
    python summarize_bit_check.py --tag full1
"""
import argparse
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def summarize(tag):
    """Per-source summary of the bit diagnostic, weighted by generated incidents."""
    files = sorted(glob.glob(os.path.join(RESULTS, f"bitcheck_{tag}_seed*_ddim*.csv")))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    w = d["Generated incidents"]
    skip = {"Seed", "DDIM steps", "Source", "System", "Generated incidents", "Real test incidents"}
    num = [c for c in d.columns if c not in skip and pd.api.types.is_numeric_dtype(d[c])]
    rows = []
    for (steps, src), g in d.groupby(["DDIM steps", "Source"]):
        ww = g["Generated incidents"]
        rec = {"DDIM steps": steps, "Source": src, "Seeds": g["Seed"].nunique(), "Systems": g["System"].nunique()}
        for c in num:
            rec[c] = float((g[c] * ww).sum() / ww.sum())
        rows.append(rec)
    out = pd.DataFrame(rows)
    path = os.path.join(RESULTS, f"bitcheck_{tag}_summary.csv")
    if os.path.exists(path):
        raise FileExistsError(path)
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    res = summarize(a.tag)
    pd.set_option("display.width", 250)
    for steps, g in res.groupby("DDIM steps"):
        print("DDIM steps", steps)
        print(g.drop(columns=["DDIM steps"]).set_index("Source").round(3).T.to_string())
