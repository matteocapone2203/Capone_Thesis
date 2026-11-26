"""First per-source summary of a full training run: generated test-period sequences against the real test period.

For every system with usable gaps, the horizon is the span of its real test onsets. The generated
count is the number of generated incidents whose cumulative onset falls inside that horizon.

Usage:
    python summarize_training.py --tag full1 --seeds 1 2 3
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
DAY = 86400.0


def n_groups(s):
    """Number of groups in each semicolon-separated group string."""
    s = s.fillna("").astype(str)
    return s.map(lambda v: 0 if v in ("", "nan") else len(v.split(";")))


def real_test():
    """Real test-period incidents of the default training set."""
    inc = pd.read_csv(os.path.join(DATA, "incidents.csv"), low_memory=False)
    inc = inc[(inc["Split"] == "test") & inc["Default training set"].astype(bool)].copy()
    return inc


def summarize(tag, seeds):
    """Per-source summary of the generated test periods against the real one."""
    real = real_test()
    rows = []
    for seed in seeds:
        gen = pd.read_csv(os.path.join(RESULTS, f"generated_{tag}_seed{seed}.csv"), low_memory=False)
        gen["n1"] = n_groups(gen["Groups level 1"])
        for source, rs in real.groupby("Source"):
            gs = gen[gen["Source"] == source]
            usable = bool(rs["Gaps usable"].astype(bool).all())
            rec = {"Seed": seed, "Source": source, "Systems": rs["System"].nunique(), "Real incidents": len(rs)}
            if usable:
                real_count, gen_count, short = 0, 0, 0
                gaps_r = []
                gaps_g = []
                for system, d in rs.groupby("System"):
                    on = np.sort(d["Onset (s)"].values.astype(float))
                    horizon = on[-1] - on[0]
                    real_count += len(on)
                    g = gs[gs["System"] == system]
                    # The first real onset opens the horizon, so it is counted on both sides.
                    gen_count += 1 + int((g["Onset (s)"].values <= horizon).sum())
                    if len(g) and g["Onset (s)"].values[-1] < horizon:
                        short += 1
                    if len(on) > 1:
                        gaps_r.append(np.diff(on))
                    gaps_g.append(g["Gap (s)"].values)
                gaps_r = np.concatenate(gaps_r) if gaps_r else np.array([])
                gaps_g = np.concatenate(gaps_g)
                rec.update({
                    "Real count in horizon": real_count, "Generated count in horizon": gen_count,
                    "Count ratio": gen_count / real_count,
                    "Systems where generation ends before the horizon": short,
                    "Median gap real (days)": float(np.median(gaps_r) / DAY) if len(gaps_r) else None,
                    "Median gap generated (days)": float(np.median(gaps_g) / DAY),
                    "Gap CV real": float(gaps_r.std() / gaps_r.mean()) if len(gaps_r) else None,
                    "Gap CV generated": float(gaps_g.std() / gaps_g.mean()),
                })
            dur_r = rs["Duration (s)"].dropna().values
            if len(dur_r):
                rec["Median duration real (s)"] = float(np.median(dur_r))
                rec["Median duration generated (s)"] = float(np.median(gs["Duration (s)"].values))
            rec.update({
                "Mean level-1 groups real": float(rs["Groups level 1"].mean()),
                "Mean level-1 groups generated": float(gs["n1"].mean()),
                "Share with one level-1 group real": float((rs["Groups level 1"] == 1).mean()),
                "Share with one level-1 group generated": float((gs["n1"] == 1).mean()),
                "Share with no level-1 group generated": float((gs["n1"] == 0).mean()),
            })
            rows.append(rec)
    out = pd.DataFrame(rows)
    path = os.path.join(RESULTS, f"train_{tag}_summary.csv")
    if os.path.exists(path):
        raise FileExistsError(path)
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    res = summarize(a.tag, a.seeds)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    num = res.select_dtypes("number").columns.drop("Seed")
    print(res.groupby("Source")[list(num)].mean().round(3).T.to_string())
