r"""Held-out loss of the leave-one-source-out trainings.

For every training the last point of the held-out loss curve (averaged weights) is read for the three cases
recorded by timing_diffusion_loso.py: kept sources with the true condition, kept sources with the unknown
condition, left-out source with the unknown condition. The gap between the last two says how much harder the
unseen source is than a seen source given the same uninformative condition.

Output (folder results\leave_one_out, never overwritten): loso_losses.csv

Usage:
    python loso_losses.py
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "results", "leave_one_out")
TAGS = {"none": "loso_ref", "ALFA": "loso_alfa", "BGL": "loso_bgl", "CATS": "loso_cats", "ESA": "loso_esa",
        "Hill of Towie": "loso_hot", "Kelmarsh": "loso_kel", "NASA": "loso_nasa", "NOAA": "loso_noaa",
        "NOAA TDRS-1 upsets": "loso_tdrs", "RflyMAD": "loso_rfly"}
CASES = ["kept sources, true condition", "kept sources, unknown condition", "left-out source, unknown condition"]
NOISE_STEPS = ["50", "250", "500"]


def main():
    """Collect the held-out losses of the leave-one-source-out trainings into one table."""
    out = os.path.join(FOLDER, "loso_losses.csv")
    if os.path.exists(out):
        raise FileExistsError(out)
    rows = []
    for source, tag in TAGS.items():
        path = os.path.join(FOLDER, f"train_{tag}_seed1.json")
        if not os.path.exists(path):
            print(f"missing, skipped: {path}")
            continue
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
        last = j["held-out loss curve"][-1]["held-out loss, averaged weights"]
        row = {"Left-out source": source, "Training steps": j["training steps"],
               "Training windows": j["training windows"], "Left-out test windows": j.get("left-out test windows"),
               "Generated finite share": j["generated finite share"]}
        for case in CASES:
            for t in NOISE_STEPS:
                row[f"{case}, step {t}"] = last.get(case, {}).get(t, float("nan"))
        for t in NOISE_STEPS:
            row[f"left-out minus kept unknown, step {t}"] = (row[f"{CASES[2]}, step {t}"]
                                                             - row[f"{CASES[1]}, step {t}"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["Left-out source", "Training steps"] + [f"{c}, step 50" for c in CASES] + \
           ["left-out minus kept unknown, step 50", "left-out minus kept unknown, step 250"]
    print(df[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
