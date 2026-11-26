r"""Coverage of the real test period by many draws of the statistical incident layer.

Part 1 of the coverage test. The comparison of step 3 (statistical_layer_compare.py) measures the
distance between one real test period and three generated draws. For a stochastic generator the
question is different: does the real test period look like one more draw? This script answers it on
the current split (training 70% and test 30% of the time of every system), with the layer already
fitted by statistical_layer_fit.py. Nothing is refitted and no existing file is modified.

Draws: N_DRAWS draws of the test period (seeds 1 to N_DRAWS) made by generate_system of
statistical_layer_generate.py, in memory, with the same conventions. Draws 1 to 3 must reproduce the
files generated_stat_seed1-3.csv; the script checks draw 1 and stops otherwise.

Two tests, fixed before the run:
  value test      for every quantity with a real value (counts per 30 days, median gap, gap CV,
                  dispersion, groups per incident, shares, copied share, median duration, median
                  delay, count ratio), the rank of the real value among the generated values:
                  share of draws below the real value, ties counted half. The real value is inside
                  the band when the rank lies between 0.05 and 0.95; otherwise it is above or below
                  the band of the draws.
  distance test   for every quantity, distance quantities included (their real value is 0 by
                  construction, so the value test does not apply), the mean distance of the real
                  test period to all draws is compared with the mean distance of each draw to the
                  other draws. A draw used as reference is measured exactly as the real test period:
                  its onsets inside the real horizon, its first n marks, durations and delays. The
                  rank is the share of draws whose mean distance is below that of the real period;
                  the real period is covered when the rank is at most 0.95 (one-sided: only a real
                  period further from the draws than the draws are from each other is a failure).

Checks: the real test period against itself gives zero distances; a reference built from the real
test profile by the same function reproduces it; draw 1 reproduces generated_stat_seed1.csv.

Outputs (folder statistical_layer\coverage, existing files are never overwritten):
  coverage_values.csv      one row per draw, source and quantity (Real, Generated, Distance)
  coverage_references.csv  mean distance to the draws for the real period and for every draw
  coverage_summary.csv     one row per source and quantity: band, ranks and verdicts
  coverage_log.txt         printed output

Usage:
    python coverage_check.py [--draws N] [--out FOLDER]
"""
import argparse
import io
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import statistical_layer_compare as sc  # noqa: E402
import statistical_layer_generate as sg  # noqa: E402

DATA = os.path.join(HERE, "data")
FIT = os.path.join(HERE, "statistical_layer")
OUT_DEFAULT = os.path.join(FIT, "coverage")
N_DRAWS = 100
WORKERS = 4
LOW, HIGH = 0.05, 0.95
GENERATOR = "statistical layer"
TOL = 1e-9
SKIP = {"Systems without generated incidents"}
DISTANCE_ONLY = {
    "Count error", "Counts per 30 days, W1", "Counts per 30 days, paired error", "Inter-event distance",
    "Group frequency distance, level 1", "Group frequency distance, level 2",
    "Co-presence distance, level 1", "Co-presence distance, level 2", "Duration distance", "Delay distance",
}

REAL = None
JOBS = None
PROFS = None
SEEDS = None
INTERN = {}


# ---------------------------------------------------------------------------------------- generation

def build_jobs():
    """Per-system arguments of generate_system, built as in statistical_layer_generate.main."""
    with open(os.path.join(FIT, "stat_fit_models.pkl"), "rb") as f:
        fit = pickle.load(f)
    timing_df = fit["timing"].set_index("System")
    models = fit["marks"]
    inc = pd.read_csv(os.path.join(DATA, "incidents.csv"), low_memory=False)
    grp = pd.read_csv(os.path.join(DATA, "incident_groups.csv"), low_memory=False)
    inc = inc[inc["Default training set"].astype(bool)]
    test = inc[inc["Split"] == "test"]
    idx = grp[["Vocabulary key", "Level", "Group", "Index"]].drop_duplicates()
    if idx.duplicated(["Vocabulary key", "Level", "Group"]).sum():
        raise ValueError("group names with more than one index")
    index_by_key = {}
    for (key, lv, g, i) in idx.itertuples(index=False):
        index_by_key.setdefault(key, {})[(int(lv), g)] = int(i)
    jobs = []
    for system, d in test.groupby("System", sort=True):
        source = d["Source"].values[0]
        key = d["Vocabulary key"].values[0]
        model = models[system] if system in models else models[f"{source} (all training incidents)"]
        t = timing_df.loc[system]
        timing = None
        if t["Timing"] == "fitted":
            timing = {"tbar": float(t["Mean gap (days)"]) * sg.DAY, "par": {c: float(t[c]) for c in sg.sf.SHAPE}}
        jobs.append((source, system, len(d), timing, model, index_by_key[key],
                     model.delay["l1"]["n"] > 0, model.delay["l2"]["n"] > 0))
    return jobs


def intern_marks(prof):
    """Share identical mark strings across systems to save memory."""
    for p in prof.values():
        p["marks"] = [INTERN.setdefault(m, m) for m in p["marks"]]


def generate_profile(seed):
    """Generate the test period of every system with one seed."""
    rows = []
    for j in JOBS:
        rows.extend(sg.generate_system((seed,) + j))
    gen = pd.DataFrame.from_records(rows)
    buf = io.StringIO()
    gen.to_csv(buf, index=False, lineterminator="\n")
    buf.seek(0)
    prof, negative = sc.load_generated(buf, REAL)
    intern_marks(prof)
    return prof, negative, int((~gen["Finite"]).sum()), len(gen)


# --------------------------------------------------------------------------------------------- workers

def init_draws(real, jobs):
    """Store the real profile and the generation jobs in the worker process."""
    global REAL, JOBS
    REAL, JOBS = real, jobs


def draw_job(seed):
    """One draw of the statistical layer and its comparison with the real test period."""
    prof, negative, not_finite, n_rows = generate_profile(seed)
    rows = sc.compare_all(REAL, prof, GENERATOR, seed)
    return seed, prof, rows, negative, not_finite, n_rows


def pseudo_real(prof):
    """A profile measured as the real test period: onsets inside the real horizon, first n marks."""
    out = {}
    for s, r in REAL.items():
        if s not in prof:
            raise KeyError(f"system {s} missing from a draw")
        p = prof[s]
        if r["usable"]:
            t = np.asarray(p["times"], float)
            t = t[t <= r["H"]]
            g, n = np.diff(t), len(t)
        else:
            t = g = None
            n = r["n"]
        out[s] = {"source": r["source"], "usable": r["usable"], "H": r["H"], "n": n,
                  "train sets": r["train sets"], "test": sc.profile(t, g, p["marks"], p["dur"], p["delays"])}
    return out


def init_refs(real, profs, seeds):
    """Store the real profile and all draws in the worker process for the reference distances."""
    global REAL, PROFS, SEEDS
    REAL, PROFS, SEEDS = real, profs, seeds


def ref_job(j):
    """Distances of one draw, used as pseudo-real, to every other draw."""
    ref = pseudo_real(PROFS[j])
    acc = {}
    for i, p in enumerate(PROFS):
        if i == j:
            continue
        for row in sc.compare_all(ref, p, GENERATOR, SEEDS[i]):
            if np.isfinite(row["Distance"]):
                acc.setdefault((row["Source"], row["Quantity"]), []).append(row["Distance"])
    return [{"Reference": f"draw {SEEDS[j]}", "Source": k[0], "Quantity": k[1],
             "Mean distance": float(np.mean(v)), "Draws": len(v)} for k, v in acc.items()]


# ----------------------------------------------------------------------------------------------- summary

def summarize(values, refs):
    """Coverage summary per source and quantity: real value and distance against the band of the draws."""
    out = []
    real_ref = refs[refs["Reference"] == "real"].set_index(["Source", "Quantity"])
    draw_ref = refs[refs["Reference"] != "real"]
    for (source, q), d in values.groupby(["Source", "Quantity"], sort=False):
        if q in SKIP:
            continue
        row = {"Source": source, "Quantity": q, "Draws": int(np.isfinite(d["Generated"]).sum())}
        if q not in DISTANCE_ONLY:
            real_v = float(d["Real"].iloc[0])
            g = d["Generated"].to_numpy(float)
            g = g[np.isfinite(g)]
            rank = (np.sum(g < real_v) + 0.5 * np.sum(g == real_v)) / len(g) if len(g) else np.nan
            band = "inside" if LOW <= rank <= HIGH else ("real above" if rank > HIGH else "real below")
            row.update({"Real": real_v, "Generated 5%": float(np.quantile(g, LOW)),
                        "Generated median": float(np.median(g)), "Generated 95%": float(np.quantile(g, HIGH)),
                        "Value rank": float(rank), "Value test": band})
        if (source, q) in real_ref.index:
            a = float(real_ref.loc[(source, q), "Mean distance"])
            b = draw_ref[(draw_ref["Source"] == source) & (draw_ref["Quantity"] == q)]["Mean distance"].to_numpy(float)
            rank = (np.sum(b < a) + 0.5 * np.sum(b == a)) / len(b) if len(b) else np.nan
            row.update({"Real mean distance": a, "Draw mean distance, median": float(np.median(b)) if len(b) else np.nan,
                        "Draw mean distance, 95%": float(np.quantile(b, HIGH)) if len(b) else np.nan,
                        "Distance rank": float(rank),
                        "Distance test": "covered" if rank <= HIGH else "not covered"})
        out.append(row)
    return pd.DataFrame(out)


def main():
    """Run the draws, the references and the summary of the coverage test."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    paths = {k: os.path.join(args.out, f"coverage_{k}") for k in
             ("values.csv", "references.csv", "summary.csv", "log.txt")}
    for p in paths.values():
        if os.path.exists(p):
            raise FileExistsError(p)
    lines = []

    def log(msg):
        """Print a line and keep it for the log file."""
        print(msg, flush=True)
        lines.append(str(msg))

    t0 = time.time()
    real = sc.load_real()
    global REAL
    REAL = real
    log(f"real test systems {len(real)}, real test incidents {sum(r['n'] for r in real.values())}")

    check = pd.DataFrame(sc.compare_all(real, {s: r["test"] for s, r in real.items()}, "real", 0))
    if (check["Distance"].abs() > TOL).any():
        raise RuntimeError("the real test period against itself gives non-zero distances")
    ref_real = pseudo_real({s: r["test"] for s, r in real.items()})
    for s, r in real.items():
        a, b = r["test"], ref_real[s]["test"]
        if r["usable"] and (len(a["times"]) != len(b["times"]) or np.abs(a["times"] - b["times"]).max() > 0):
            raise RuntimeError(f"reference built from the real profile differs for {s}")
        if ref_real[s]["n"] != r["n"]:
            raise RuntimeError(f"reference count differs for {s}")
    log("checks passed: real against itself zero, reference built from the real profile identical")

    jobs = build_jobs()
    seeds = list(range(1, args.draws + 1))
    with Pool(WORKERS, initializer=init_draws, initargs=(real, jobs)) as pool:
        parts = pool.map(draw_job, seeds, chunksize=1)
    log(f"draws generated and measured: {len(parts)} in {time.time() - t0:.0f} s")
    profs, rows = [], []
    for seed, prof, r, negative, not_finite, n_rows in parts:
        intern_marks(prof)
        profs.append(prof)
        rows.extend(r)
        if not_finite or negative:
            log(f"draw {seed}: rows {n_rows}, not finite {not_finite}, negative gaps {negative}")
    values = pd.DataFrame(rows)

    # Draw 1 must reproduce the file of step 2.
    f_prof, _ = sc.load_generated(os.path.join(FIT, "generated_stat_seed1.csv"), real)
    f_rows = pd.DataFrame(sc.compare_all(real, f_prof, GENERATOR, 1))
    m_rows = values[values["Seed"] == 1].reset_index(drop=True)
    diff = np.nanmax(np.abs(f_rows["Generated"].to_numpy(float) - m_rows["Generated"].to_numpy(float)))
    same_nan = (f_rows["Generated"].isna().to_numpy() == m_rows["Generated"].isna().to_numpy()).all()
    if len(f_rows) != len(m_rows) or diff > TOL or not same_nan:
        raise RuntimeError(f"draw 1 does not reproduce generated_stat_seed1.csv (max difference {diff})")
    log(f"draw 1 reproduces generated_stat_seed1.csv: {len(f_rows)} quantities, max difference {diff:.2e}")
    values.to_csv(paths["values.csv"], index=False, encoding="utf-8", lineterminator="\n")

    real_ref = (values[np.isfinite(values["Distance"])].groupby(["Source", "Quantity"], sort=False)["Distance"]
                .agg(["mean", "size"]).reset_index()
                .rename(columns={"mean": "Mean distance", "size": "Draws"}))
    real_ref.insert(0, "Reference", "real")
    with Pool(WORKERS, initializer=init_refs, initargs=(real, profs, seeds)) as pool:
        ref_parts = pool.map(ref_job, range(len(profs)), chunksize=1)
    refs = pd.concat([real_ref, pd.DataFrame([r for p in ref_parts for r in p])], ignore_index=True)
    refs.to_csv(paths["references.csv"], index=False, encoding="utf-8", lineterminator="\n")
    log(f"distance test done in {time.time() - t0:.0f} s")

    summ = summarize(values, refs)
    summ.to_csv(paths["summary.csv"], index=False, encoding="utf-8", lineterminator="\n")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 500)
    v = summ[summ["Value test"].notna()]
    log("\nValue test per source (inside / real above / real below):")
    log(v.groupby("Source")["Value test"].value_counts().unstack(fill_value=0).to_string())
    d = summ[summ["Distance test"].notna()]
    log("\nDistance test per source (covered / not covered):")
    log(d.groupby("Source")["Distance test"].value_counts().unstack(fill_value=0).to_string())
    log(f"\nTotal: value test inside {int((v['Value test'] == 'inside').sum())} of {len(v)}; "
        f"distance test covered {int((d['Distance test'] == 'covered').sum())} of {len(d)}")
    cols = ["Source", "Quantity", "Real", "Generated 5%", "Generated median", "Generated 95%", "Value rank",
            "Value test", "Distance rank", "Distance test"]
    bad = summ[(summ["Value test"].fillna("inside") != "inside") | (summ["Distance test"] == "not covered")]
    log("\nQuantities outside the band or not covered:")
    log(bad[cols].round(4).to_string(index=False))
    log(f"\ntotal time {time.time() - t0:.0f} s")
    with open(paths["log.txt"], "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
