r"""Coverage of the real test period by the statistical layer at other training shares.

Part 3 of the coverage test. Part 1 (coverage_check.py) measured the coverage on the current split,
training 70% and test 30% of the observed time of every system. This script repeats the same
measurement with the training share set to 50%, 60% and 80%: for every share the split is rebuilt,
the statistical layer is fitted again on the new training period (statistical_layer_fit.main, same
code and seed), N_DRAWS draws of the new test period are generated (seeds 1 to N_DRAWS) and the two
tests of part 1 are applied with the same quantities and thresholds (value test and distance test).
No existing file is modified; the fitted layer in use is not touched.

Split, same rule as build_common_format.py with TRAIN_SHARE replaced by the share:
  systems with usable gaps     split time = obs start + share * (obs end - obs start); an incident
                               is in training when its onset is before the split time
  systems without usable gaps  the first floor(share * m) incidents of the system, in row order
Only the columns "Split" (incidents) and "Split time (s)", "Train", "Test" (systems) change; the group
table is copied unchanged.

Checks, before the long run (option --check): the split rebuilt at 70% reproduces the columns of
data\incidents.csv and data\systems.csv exactly; with share 0.70 the whole chain (split, fit,
generation) reproduces generated_stat_seed1.csv of step 2 in draw 1.

Outputs (folder statistical_layer\coverage_cuts, existing files are never overwritten):
  cut50\, cut60\, cut80\    data\ (rebuilt split), stat_fit_* (refitted layer), coverage_values.csv,
                            coverage_references.csv, coverage_summary.csv, coverage_log.txt
  cuts_summary.csv          summaries of all shares, with part 1 as share 0.70
  cuts_by_family.csv        counts per family of quantities and share
  cuts_by_source.csv        counts per source and share
  cuts_log.txt              printed output

Usage:
    python coverage_cuts.py [--cuts 0.5 0.6 0.8] [--draws N] [--out FOLDER] [--check] [--split-only]
"""
import argparse
import os
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import coverage_check as cc  # noqa: E402
import coverage_read as cr  # noqa: E402
import statistical_layer_compare as sc  # noqa: E402
import statistical_layer_fit as sf  # noqa: E402

DATA = os.path.join(HERE, "data")
FIT = os.path.join(HERE, "statistical_layer")
OUT_DEFAULT = os.path.join(FIT, "coverage_cuts")
PART1 = os.path.join(FIT, "coverage", "coverage_summary.csv")
CUTS = (0.5, 0.6, 0.8)
CURRENT = 0.70
N_DRAWS = 100
WORKERS = 4
TOL = 1e-9


def write_new(df, path):
    """Write a table as UTF-8 CSV with LF line endings, refusing to overwrite an existing file."""
    if os.path.exists(path):
        raise FileExistsError(path)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def resplit(inc, sy, share):
    """Split columns rebuilt with the given training share (rule of build_common_format.py)."""
    sy = sy.copy()
    inc = inc.copy()
    t0, t1 = sy["Obs start (s)"].astype(float), sy["Obs end (s)"].astype(float)
    sy["Split time (s)"] = t0 + share * (t1 - t0)
    split_time = inc[["Source", "System"]].merge(sy[["Source", "System", "Split time (s)"]],
                                                 on=["Source", "System"], how="left")["Split time (s)"].to_numpy()
    if np.isnan(split_time).any():
        raise KeyError("incidents of systems missing from the system table")
    inc = inc.sort_values("Row", kind="mergesort").reset_index(drop=True)
    split_time = inc[["Source", "System"]].merge(sy[["Source", "System", "Split time (s)"]],
                                                 on=["Source", "System"], how="left")["Split time (s)"].to_numpy()
    usable = inc["Gaps usable"].astype(bool).to_numpy()
    pos = inc.groupby(["Source", "System"]).cumcount().to_numpy()
    size = inc.groupby(["Source", "System"])["Row"].transform("size").to_numpy()
    split = np.where(inc["Onset (s)"].to_numpy(float) < split_time, "train", "test")
    split[~usable] = np.where(pos[~usable] < np.floor(share * size[~usable]), "train", "test")
    inc["Split"] = split
    cnt = inc.groupby(["Source", "System"])["Split"].agg(
        Train=lambda s: int((s == "train").sum()), Test=lambda s: int((s == "test").sum())).reset_index()
    sy = sy.drop(columns=["Train", "Test"]).merge(cnt, on=["Source", "System"], how="left")
    sy[["Train", "Test"]] = sy[["Train", "Test"]].fillna(0).astype(int)
    return inc, sy


def check_current(inc, sy):
    """The split rebuilt at the current share must reproduce the common format."""
    inc2, sy2 = resplit(inc, sy, CURRENT)
    a = inc.sort_values("Row", kind="mergesort").reset_index(drop=True)
    if not (a["Split"].to_numpy() == inc2["Split"].to_numpy()).all():
        raise RuntimeError("the split rebuilt at 70% differs from data\\incidents.csv")
    m = sy.merge(sy2, on=["Source", "System"], suffixes=("", " rebuilt"))
    if len(m) != len(sy):
        raise RuntimeError("system table rebuilt with a different number of rows")
    d = np.abs(m["Split time (s)"] - m["Split time (s) rebuilt"]).max()
    if d > 1e-6 or (m["Train"] != m["Train rebuilt"]).any() or (m["Test"] != m["Test rebuilt"]).any():
        raise RuntimeError(f"system table rebuilt at 70% differs (split time difference {d})")
    return d


def training_counts(inc, sy, share):
    """Per source: systems, systems with usable gaps and fewer than two training incidents, and so on."""
    inc2, _ = resplit(inc, sy, share)
    inc2 = inc2[inc2["Default training set"].astype(bool)]
    rows = []
    for src, d in inc2.groupby("Source"):
        per = d.groupby("System").agg(train=("Split", lambda s: int((s == "train").sum())),
                                      test=("Split", lambda s: int((s == "test").sum())),
                                      usable=("Gaps usable", "all"))
        u = per[per["usable"].astype(bool)]
        rows.append({"Training share": share, "Source": src, "Systems": len(per),
                     "Training incidents": int(per["train"].sum()), "Test incidents": int(per["test"].sum()),
                     "Systems with test incidents": int((per["test"] > 0).sum()),
                     "Systems without training incidents": int((per["train"] == 0).sum()),
                     "Timed systems": len(u),
                     "Timed systems with at least two training incidents": int((u["train"] >= 2).sum()),
                     "Timed systems with an own timing fit": int((u["train"] >= sf.MIN_OWN).sum())})
    return pd.DataFrame(rows)


def coverage_for(folder, draws, log, compare_original):
    """Tests of coverage_check.py on the data and fit of one folder."""
    t0 = time.time()
    data = os.path.join(folder, "data")
    paths = {k: os.path.join(folder, f"coverage_{k}") for k in ("values.csv", "references.csv", "summary.csv")}
    for p in paths.values():
        if os.path.exists(p):
            raise FileExistsError(p)
    sc.DATA = data
    cc.DATA, cc.FIT = data, folder
    real = sc.load_real()
    cc.REAL = real
    log(f"  real test systems {len(real)}, real test incidents {sum(r['n'] for r in real.values())}")
    check = pd.DataFrame(sc.compare_all(real, {s: r["test"] for s, r in real.items()}, "real", 0))
    if (check["Distance"].abs() > TOL).any():
        raise RuntimeError("the real test period against itself gives non-zero distances")
    jobs = cc.build_jobs()
    seeds = list(range(1, draws + 1))
    with Pool(WORKERS, initializer=cc.init_draws, initargs=(real, jobs)) as pool:
        parts = pool.map(cc.draw_job, seeds, chunksize=1)
    log(f"  draws generated and measured: {len(parts)} in {time.time() - t0:.0f} s")
    profs, rows = [], []
    for seed, prof, r, negative, not_finite, n_rows in parts:
        cc.intern_marks(prof)
        profs.append(prof)
        rows.extend(r)
        if not_finite or negative:
            log(f"  draw {seed}: rows {n_rows}, not finite {not_finite}, negative gaps {negative}")
    values = pd.DataFrame(rows)
    if compare_original:
        f_prof, _ = sc.load_generated(os.path.join(FIT, "generated_stat_seed1.csv"), real)
        f_rows = pd.DataFrame(sc.compare_all(real, f_prof, cc.GENERATOR, 1))
        m_rows = values[values["Seed"] == 1].reset_index(drop=True)
        diff = np.nanmax(np.abs(f_rows["Generated"].to_numpy(float) - m_rows["Generated"].to_numpy(float)))
        same_nan = (f_rows["Generated"].isna().to_numpy() == m_rows["Generated"].isna().to_numpy()).all()
        if len(f_rows) != len(m_rows) or diff > TOL or not same_nan:
            raise RuntimeError(f"draw 1 of the refitted chain does not reproduce generated_stat_seed1.csv ({diff})")
        log(f"  check passed: split, fit and draw 1 at 70% reproduce generated_stat_seed1.csv "
            f"({len(f_rows)} quantities, max difference {diff:.2e})")
    write_new(values, paths["values.csv"])

    real_ref = (values[np.isfinite(values["Distance"])].groupby(["Source", "Quantity"], sort=False)["Distance"]
                .agg(["mean", "size"]).reset_index().rename(columns={"mean": "Mean distance", "size": "Draws"}))
    real_ref.insert(0, "Reference", "real")
    with Pool(WORKERS, initializer=cc.init_refs, initargs=(real, profs, seeds)) as pool:
        ref_parts = pool.map(cc.ref_job, range(len(profs)), chunksize=1)
    refs = pd.concat([real_ref, pd.DataFrame([r for p in ref_parts for r in p])], ignore_index=True)
    write_new(refs, paths["references.csv"])
    summ = cc.summarize(values, refs)
    write_new(summ, paths["summary.csv"])
    v = summ[summ["Value test"].notna()]
    d = summ[summ["Distance test"].notna()]
    log(f"  value test inside {int((v['Value test'] == 'inside').sum())} of {len(v)}; "
        f"distance test covered {int((d['Distance test'] == 'covered').sum())} of {len(d)}; "
        f"{time.time() - t0:.0f} s")
    return summ


def main():
    """Run the coverage test at each training share given on the command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuts", type=float, nargs="+", default=list(CUTS))
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--check", action="store_true", help="run the chain at 70%% and compare with step 2")
    ap.add_argument("--split-only", action="store_true", help="only print the training counts per share")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lines = []

    def log(msg):
        """Print a line and keep it for the log file."""
        print(msg, flush=True)
        lines.append(str(msg))

    t_all = time.time()
    inc = pd.read_csv(os.path.join(DATA, "incidents.csv"), low_memory=False)
    sy = pd.read_csv(os.path.join(DATA, "systems.csv"))
    d = check_current(inc, sy)
    log(f"check passed: split rebuilt at 70% identical to the common format (split time difference {d:.1e} s)")
    shares = [CURRENT] if args.check else list(args.cuts)
    counts = pd.concat([training_counts(inc, sy, s) for s in sorted(set(shares) | {CURRENT})], ignore_index=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    log(counts.to_string(index=False))
    if args.split_only:
        return
    tag = "cuts_check" if args.check else "cuts"
    final = {k: os.path.join(args.out, f"{tag}_{k}") for k in
             ("summary.csv", "by_family.csv", "by_source.csv", "training_counts.csv", "log.txt")}
    for p in final.values():
        if os.path.exists(p):
            raise FileExistsError(p)

    summaries = []
    for share in shares:
        name = f"cut{int(round(share * 100))}"
        folder = os.path.join(args.out, name)
        data = os.path.join(folder, "data")
        if os.path.exists(folder):
            raise FileExistsError(folder)
        os.makedirs(data)
        t0 = time.time()
        inc2, sy2 = resplit(inc, sy, share)
        inc2.to_csv(os.path.join(data, "incidents.csv"), index=False, encoding="utf-8", lineterminator="\n")
        sy2.to_csv(os.path.join(data, "systems.csv"), index=False, encoding="utf-8", lineterminator="\n")
        shutil.copyfile(os.path.join(DATA, "incident_groups.csv"), os.path.join(data, "incident_groups.csv"))
        log(f"\n=== training share {share:.2f} ({name})")
        sf.DATA, sf.OUT = data, folder
        sf.main()
        log(f"  layer refitted in {time.time() - t0:.0f} s")
        summ = coverage_for(folder, args.draws, log, compare_original=abs(share - CURRENT) < 1e-12)
        summ.insert(0, "Training share", share)
        summaries.append(summ)
        with open(os.path.join(folder, "coverage_log.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")

    if not args.check:
        p1 = pd.read_csv(PART1)
        p1.insert(0, "Training share", CURRENT)
        summaries.append(p1)
    allsum = pd.concat(summaries, ignore_index=True).sort_values("Training share", kind="mergesort")
    missing = sorted(set(allsum["Quantity"]) - set(cr.FAMILY))
    if missing:
        raise KeyError(f"quantities without a family: {missing}")
    allsum["Family"] = allsum["Quantity"].map(cr.FAMILY)
    fam = pd.concat([cr.table(d, "Family").assign(**{"Training share": s})
                     for s, d in allsum.groupby("Training share")], ignore_index=True)
    src = pd.concat([cr.table(d, "Source").assign(**{"Training share": s})
                     for s, d in allsum.groupby("Training share")], ignore_index=True)
    fam = fam[["Training share"] + [c for c in fam.columns if c != "Training share"]]
    src = src[["Training share"] + [c for c in src.columns if c != "Training share"]]
    write_new(allsum, final["summary.csv"])
    write_new(fam, final["by_family.csv"])
    write_new(src, final["by_source.csv"])
    write_new(counts, final["training_counts.csv"])
    tot = cr.table(allsum, "Training share")
    log("\nTotals per training share:")
    log(tot.to_string(index=False))
    log("\nPer family:")
    log(fam.to_string(index=False))
    log(f"\ntotal time {time.time() - t_all:.0f} s")
    with open(final["log.txt"], "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
