r"""Checks on the leave-one-source-out test.

1. Generated values (not only distances) of the left-out source next to the real test period and the references.
2. Whether the unknown condition still identifies a seen source: the group set of the unknown condition is the
   whole vocabulary of the window, so its size pair (level-1 slots, level-2 slots) may single out the source.
3. Whether the change of the training (unknown condition in 10% of the windows) altered the model on seen
   sources: the reference with the true condition against the three seeds of the corrected training.

Inputs: results\leave_one_out\loso_compare_left_out.csv and loso_compare_rows.csv (from loso_compare.py),
statistical_layer\step3_compare_table.csv, data\incidents.csv, data\vocabulary.csv.
Output (never overwritten): results\leave_one_out\loso_checks_log.txt

Usage:
    python loso_checks.py
"""
import os

import pandas as pd

import timing_diffusion as td

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "results", "leave_one_out")
STEP3 = os.path.join(HERE, "statistical_layer", "step3_compare_table.csv")
VALUES = ["Count ratio", "Median gap (days)", "Gap CV", "Level-1 groups per incident", "Share with one level-1 group",
          "Level-2 groups per incident", "Median duration (s)", "Share with no level-1 group"]
JUDGED = ["Count ratio", "Count error", "Counts per 30 days, W1", "Dispersion of counts per 30 days",
          "Inter-event distance", "Median gap (days)", "Gap CV", "Level-1 groups per incident",
          "Share with one level-1 group", "Share with no level-1 group", "Level-2 groups per incident",
          "Duration distance", "Median duration (s)", "Delay distance"]


def main():
    """Checks on the leave-one-source-out results, written to a log file."""
    out = os.path.join(FOLDER, "loso_checks_log.txt")
    if os.path.exists(out):
        raise FileExistsError(out)
    lines = []

    def log(msg):
        """Print a line and keep it for the log file."""
        print(msg, flush=True)
        lines.append(str(msg))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    # 1. Generated values.
    w = pd.read_csv(os.path.join(FOLDER, "loso_compare_left_out.csv"))
    cols = ["Real", "left out, generated", "reference, true condition, generated",
            "reference, unknown condition, generated", "statistical layer, generated", "training replay, generated"]
    log("1. generated values of the left-out source")
    for q in VALUES:
        d = w[w["Quantity"] == q].set_index("Source")[cols]
        d.columns = ["real", "left out", "reference true", "reference unknown", "statistical layer", "replay"]
        log(f"\n{q}")
        log(d.round(3).to_string())

    # 2. Size pair of the vocabulary per source.
    inc = pd.read_csv(os.path.join(td.DATA, "incidents.csv"), low_memory=False)
    inc = inc[inc["Default training set"].astype(bool)]
    voc = pd.read_csv(os.path.join(td.DATA, "vocabulary.csv"))
    vs = voc.groupby(["Vocabulary key", "Level"])["Index"].max().add(1)
    rows = []
    for (key, src), d in inc.groupby(["Vocabulary key", "Source"]):
        rows.append({"Source": src, "Vocabulary key": key, "Level-1 slots": int(vs.get((key, 1), 0)),
                     "Level-2 slots": int(vs.get((key, 2), 0)), "Incidents": len(d)})
    t = pd.DataFrame(rows)
    t["pair"] = list(zip(t["Level-1 slots"], t["Level-2 slots"]))
    owners = t.groupby("pair")["Source"].nunique()
    log("\n2. vocabulary size pair per source (default set)")
    log(t.drop(columns="pair").to_string(index=False))
    log(f"size pairs shared by more than one source: {owners[owners > 1].to_dict()}")
    share = t[t["pair"].map(owners) == 1]["Incidents"].sum() / t["Incidents"].sum()
    log(f"incident share whose size pair belongs to a single source: {share:.3f}")

    # 3. Reference with the true condition against the three seeds of the corrected training.
    res = pd.read_csv(os.path.join(FOLDER, "loso_compare_rows.csv"))
    s3 = pd.read_csv(STEP3)
    s3 = s3[(s3["Generator"] == "diffusion") & s3["Quantity"].isin(JUDGED)].set_index(["Source", "Quantity"])
    ref = res[(res["Generator"] == "reference, true condition") & res["Quantity"].isin(JUDGED)]
    ref = ref.set_index(["Source", "Quantity"])["Distance"].rename("reference")
    j = s3.join(ref, how="inner").dropna(subset=["reference", "Distance"])
    log("\n3. reference (true condition) against the three seeds of the corrected training")
    log(f"pairs {len(j)}: better than all three seeds {(j['reference'] < j['Distance min']).sum()}, "
        f"inside the seed range {((j['reference'] >= j['Distance min']) & (j['reference'] <= j['Distance max'])).sum()}, "
        f"worse than all three seeds {(j['reference'] > j['Distance max']).sum()}")
    log(f"closer than the three-seed mean: {(j['reference'] < j['Distance']).sum()} of {len(j)}")
    log("median of (reference distance minus three-seed mean distance) per source")
    log((j["reference"] - j["Distance"]).groupby(level=0).median().round(3).to_string())

    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
