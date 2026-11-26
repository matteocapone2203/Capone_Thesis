"""Spread of the window mean log gap within a system, measured on real incidents.

Real incidents are cut into non-overlapping blocks of 64 consecutive gaps per system; the spread is the
standard deviation of the block means of log10(gap + 1), averaged over systems with at least two blocks.
The result is set beside the generated spread of the curated comparison.

Usage:
    python curated_real_spread.py --tag full2
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
BLOCK = 64
SPREAD = "Spread of window mean log gap within a system"


def real_spread():
    """Spread of the window mean log gap within each system on real training incidents."""
    inc = pd.read_csv(os.path.join(HERE, "data", "incidents.csv"), low_memory=False)
    inc = inc[inc["Default training set"].astype(bool) & inc["Gaps usable"].astype(bool)]
    rows = []
    for split, p in inc.groupby("Split"):
        for source, ds in p.groupby("Source"):
            sds = []
            for _, d in ds.groupby("System"):
                on = np.sort(d["Onset (s)"].values.astype(float))
                lg = np.log10(np.diff(on) + 1.0)
                k = len(lg) // BLOCK
                if k >= 2:
                    sds.append(np.std([lg[i * BLOCK:(i + 1) * BLOCK].mean() for i in range(k)], ddof=1))
            rows.append({"Source": source, "Split": split, "Systems with two or more blocks": len(sds),
                         "Real spread": float(np.mean(sds)) if sds else np.nan})
    return pd.DataFrame(rows)


def main():
    """Compare the within-system spread of real, curated and random windows."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    real = real_spread().pivot(index="Source", columns="Split", values="Real spread")
    real.columns = [f"Real, {c} period" for c in real.columns]
    t = pd.read_csv(os.path.join(RESULTS, f"curated_{a.tag}_comparison.csv"))
    gen = t.groupby(["Source", "Draw"])[SPREAD].mean().unstack(1)
    gen.columns = [f"Generated, {c} draw" for c in gen.columns]
    out = real.join(gen, how="outer").reset_index()
    out.to_csv(os.path.join(RESULTS, f"curated_{a.tag}_real_spread.csv"), index=False, encoding="utf-8",
               lineterminator="\n")
    pd.set_option("display.width", 200)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
