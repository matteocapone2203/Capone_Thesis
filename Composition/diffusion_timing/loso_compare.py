r"""Leave-one-source-out test of the joint diffusion model: same measures as the comparison with the statistical layer.

For every source of the default training set the real test period is compared with:
  left out                       the model trained without the source, generated with the unknown condition
  reference, true condition      the model trained on all sources with the same change, true condition
  reference, unknown condition   the same model, generated with the unknown condition
and, read from the existing comparison (statistical_layer\step3_compare_table.csv, mean over three seeds),
  statistical layer              fitted on the training period of the source itself
  training replay                the training period of the system replayed as it is
The measures are computed by statistical_layer_compare.compare, unchanged. The left-out source has no
training incidents in its own model, so its copied share and group frequency distances only say whether
the generated groups look like the real ones by chance; the judged quantities are counts, gaps, durations,
delays and the number of groups per incident.

A second table measures the kept sources of every left-out model, to see whether removing one source
changes the others (distance of the left-out model minus distance of the reference, true condition).

Inputs: results\leave_one_out\generated_<tag>_seed1.csv for the eleven trainings.
Outputs (folder results\leave_one_out, existing files are never overwritten):
  loso_compare_rows.csv      one row per source, generator and quantity
  loso_compare_left_out.csv  the left-out source against the references (wide table)
  loso_compare_kept.csv      effect on the kept sources
  loso_compare_log.txt       printed output

Usage:
    python loso_compare.py
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import statistical_layer_compare as slc

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "results", "leave_one_out")
STEP3 = os.path.join(HERE, "statistical_layer", "step3_compare_table.csv")
WORKERS = 4
SEED = 1
TAGS = {"ALFA": "loso_alfa", "BGL": "loso_bgl", "CATS": "loso_cats", "ESA": "loso_esa",
        "Hill of Towie": "loso_hot", "Kelmarsh": "loso_kel", "NASA": "loso_nasa", "NOAA": "loso_noaa",
        "NOAA TDRS-1 upsets": "loso_tdrs", "RflyMAD": "loso_rfly"}
REFERENCE = "loso_ref"
LEFT = "left out"
REF_TRUE = "reference, true condition"
REF_UNK = "reference, unknown condition"
JUDGED = ["Count ratio", "Count error", "Counts per 30 days, W1", "Dispersion of counts per 30 days",
          "Inter-event distance", "Median gap (days)", "Gap CV", "Level-1 groups per incident",
          "Share with one level-1 group", "Share with no level-1 group", "Level-2 groups per incident", "Duration distance", "Median duration (s)",
          "Delay distance"]

REAL = None


def init(real):
    """Store the real profile in the worker process."""
    global REAL
    REAL = real


def job(args):
    """Comparison of one leave-one-source-out generation with the real test period."""
    label, path = args
    prof, negative = slc.load_generated(path, REAL)
    return label, slc.compare_all(REAL, prof, label, SEED), negative


def main():
    """Run the comparison of every left-out source and write the tables."""
    out = {k: os.path.join(FOLDER, f"loso_compare_{k}") for k in ("rows.csv", "left_out.csv", "kept.csv", "log.txt")}
    for p in out.values():
        if os.path.exists(p):
            raise FileExistsError(p)
    lines = []

    def log(msg):
        """Print a line and keep it for the log file."""
        print(msg, flush=True)
        lines.append(str(msg))

    jobs = [(REF_TRUE, os.path.join(FOLDER, f"generated_{REFERENCE}_seed{SEED}.csv")),
            (REF_UNK, os.path.join(FOLDER, f"generated_{REFERENCE}unk_seed{SEED}.csv"))]
    for source, tag in TAGS.items():
        jobs.append((f"{LEFT}: {source}", os.path.join(FOLDER, f"generated_{tag}_seed{SEED}.csv")))
    missing = [p for _, p in jobs if not os.path.exists(p)]
    for p in missing:
        log(f"missing, skipped: {p}")
    jobs = [j for j in jobs if os.path.exists(j[1])]

    real = slc.load_real()
    log(f"real test systems {len(real)}, real test incidents {sum(r['n'] for r in real.values())}")
    with Pool(WORKERS, initializer=init, initargs=(real,)) as pool:
        parts = pool.map(job, jobs, chunksize=1)
    rows = []
    for label, r, negative in parts:
        rows.extend(r)
        log(f"{label}: negative gaps set to zero {negative}")
    res = pd.DataFrame(rows)

    # Rows of the existing comparison: statistical layer and training replay, mean over seeds.
    step3 = pd.read_csv(STEP3)
    # Seed spread of the corrected training (three seeds): the scale of differences between single trainings.
    spread = step3[step3["Generator"] == "diffusion"].set_index(["Source", "Quantity"])
    spread = (spread["Distance max"] - spread["Distance min"]).rename("Seed range")
    step3 = step3[step3["Generator"].isin(["statistical layer", "training replay"])]
    step3 = step3[["Source", "Generator", "Quantity", "Real", "Generated", "Distance", "Systems"]].assign(Seed=0)
    res = pd.concat([res, step3], ignore_index=True)
    res.to_csv(out["rows.csv"], index=False, encoding="utf-8", lineterminator="\n")

    # Left-out source against the references.
    wide = []
    for source in TAGS:
        left = f"{LEFT}: {source}"
        d = res[res["Source"] == source]
        for q in JUDGED:
            dq = d[d["Quantity"] == q]
            if dq.empty:
                continue
            row = {"Source": source, "Quantity": q, "Real": dq["Real"].iloc[0]}
            for label, name in [(left, LEFT), (REF_TRUE, REF_TRUE), (REF_UNK, REF_UNK),
                                ("statistical layer", "statistical layer"), ("training replay", "training replay")]:
                g = dq[dq["Generator"] == label]
                row[f"{name}, generated"] = g["Generated"].iloc[0] if len(g) else np.nan
                row[f"{name}, distance"] = g["Distance"].iloc[0] if len(g) else np.nan
            row["Seed range of the corrected training"] = spread.get((source, q), np.nan)
            wide.append(row)
    wide = pd.DataFrame(wide)
    wide.to_csv(out["left_out.csv"], index=False, encoding="utf-8", lineterminator="\n")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 500)
    cols = ["Real"] + [f"{n}, distance" for n in (LEFT, REF_TRUE, REF_UNK, "statistical layer", "training replay")]
    cols.append("Seed range of the corrected training")
    for source, d in wide.groupby("Source", sort=True):
        log(f"\n{source}: distance to the real test period")
        log(d.set_index("Quantity")[cols].round(3).to_string())

    def tally(a, b):
        """Number of rows where the first column is smaller, and number of comparable rows."""
        ok = wide[[a, b]].notna().all(axis=1)
        return int((wide.loc[ok, a] < wide.loc[ok, b]).sum()), int(ok.sum())

    log("")
    for b in (REF_TRUE, REF_UNK, "statistical layer", "training replay"):
        k, n = tally(f"{LEFT}, distance", f"{b}, distance")
        log(f"left out closer than {b}: {k} of {n} source-quantity pairs")
    k, n = tally(f"{REF_UNK}, distance", f"{REF_TRUE}, distance")
    log(f"reference unknown condition closer than reference true condition: {k} of {n}")

    # Effect of leaving one source out on the kept sources.
    ref = res[res["Generator"] == REF_TRUE].set_index(["Source", "Quantity"])["Distance"]
    kept = []
    for source in TAGS:
        d = res[(res["Generator"] == f"{LEFT}: {source}") & (res["Source"] != source)
                & (res["Quantity"].isin(JUDGED))]
        for _, r in d.iterrows():
            key = (r["Source"], r["Quantity"])
            if key in ref.index:
                kept.append({"Left-out source": source, "Source": r["Source"], "Quantity": r["Quantity"],
                             "Distance, left-out model": r["Distance"], "Distance, reference": ref[key],
                             "Difference": r["Distance"] - ref[key],
                             "Seed range of the corrected training": spread.get(key, np.nan)})
    kept = pd.DataFrame(kept)
    if len(kept):
        rng_ = kept["Seed range of the corrected training"]
        kept["Worse beyond seed range"] = kept["Difference"] > rng_
        kept["Better beyond seed range"] = kept["Difference"] < -rng_
    kept.to_csv(out["kept.csv"], index=False, encoding="utf-8", lineterminator="\n")
    if len(kept):
        s = kept.groupby("Left-out source").agg(pairs=("Difference", "size"),
                                                worse=("Difference", lambda v: int((v > 0).sum())),
                                                worse_beyond_seed_range=("Worse beyond seed range", "sum"),
                                                better_beyond_seed_range=("Better beyond seed range", "sum"),
                                                median_difference=("Difference", "median"))
        log("\nkept sources: distance of the left-out model minus distance of the reference")
        log(s.round(3).to_string())
    with open(out["log.txt"], "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
