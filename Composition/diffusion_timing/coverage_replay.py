r"""Coverage of the real test period by block versions of the training replay.

Part 2 of the coverage test. The training replay of step 3 (statistical_layer_compare.py) is one
sequence: the training onsets of every system as they are, and the marks, durations and delays of the
last n training incidents (n = real test incidents). This script builds N_VERSIONS versions of the
replay by a circular block bootstrap of the training period of every system, so that the replay also
has a band, and measures the real test period with the two tests of part 1 (coverage_check.py):
value test and distance test, same quantities, same thresholds. The result is set beside the coverage
of the statistical layer (statistical_layer\coverage\coverage_summary.csv).

Block bootstrap, fixed before the run:
  units           timed systems: the training gaps in onset order (m - 1 gaps for m incidents) for
                  the times, the training incidents in onset order for marks, durations and delays;
                  systems without usable gaps: the training incidents in row order
  block length    timed systems: the mean number of training incidents in 30 days (the block of the
                  count measures), (m - 1) * 30 days / training span, rounded, at least 1 and at most
                  (m - 1) // 10 (at least 10 distinct blocks); systems without usable gaps:
                  round(m ** (1/3)), at least 1. The length therefore differs between sources: dense
                  sources (turbines, BGL) get long blocks, sparse ones (ESA) blocks of one incident.
  blocks          start drawn uniformly over the units, circular wrap at the end, blocks joined until
                  the length is reached, then cut
  times           as many gaps as the training period has (m - 1), so that a version spans about the
                  training time as the plain replay does; onsets are the cumulative sums from 0
  marks           min(n, m) incidents, the same number as the plain replay
  seeds           version v uses numpy default_rng(v), systems in sorted order

Version 0, the plain replay rebuilt by the same code without resampling, must reproduce the replay of
statistical_layer_compare.load_real; the script stops otherwise.

Outputs (folder statistical_layer\coverage_replay, existing files are never overwritten):
  replay_blocks.csv       block length and number of training units per system
  replay_values.csv       one row per version, source and quantity (Real, Generated, Distance)
  replay_references.csv   mean distance to the versions for the real period and for every version
  replay_summary.csv      one row per source and quantity: band, ranks and verdicts
  replay_side_by_side.csv statistical layer (part 1) and replay for every source and quantity
  replay_by_family.csv    counts per family of quantities, both generators
  replay_by_source.csv    counts per source, both generators
  replay_log.txt          printed output

Usage:
    python coverage_replay.py [--versions N] [--out FOLDER]
"""
import argparse
import os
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

DATA = os.path.join(HERE, "data")
FIT = os.path.join(HERE, "statistical_layer")
OUT_DEFAULT = os.path.join(FIT, "coverage_replay")
PART1 = os.path.join(FIT, "coverage", "coverage_summary.csv")
N_VERSIONS = 100
WORKERS = 4
GENERATOR = sc.REPLAY
STAT = "statistical layer"
TOL = 1e-6

REAL = None


# ----------------------------------------------------------------------------------- training periods

def load_train(real):
    """Training incidents of every test system, in the order used by load_real."""
    inc = pd.read_csv(os.path.join(DATA, "incidents.csv"), low_memory=False)
    inc = inc[inc["Default training set"].astype(bool)]
    grp = pd.read_csv(os.path.join(DATA, "incident_groups.csv"), low_memory=False)
    grp = grp[grp["Row"].isin(inc["Row"])]
    sets = grp.groupby(["Row", "Level"])["Index"].agg(lambda s: frozenset(int(x) for x in s))
    l1 = {r: v for (r, lv), v in sets.items() if lv == 1}
    l2 = {r: v for (r, lv), v in sets.items() if lv == 2}
    k = grp[(grp["Level"] == 1) & grp["Delay known"].astype(bool)]
    delays = {r: sc.relative_positive(d.values) for r, d in k.groupby("Row")["Delay (s)"]}
    empty = np.array([])
    out = {}
    for system, d in inc.groupby("System", sort=True):
        if system not in real:
            continue
        tr = d[d["Split"] == "train"]
        usable = real[system]["usable"]
        key = "Onset (s)" if usable else "Row"
        tr = tr.sort_values([key, "Row"], kind="mergesort")
        rows = tr["Row"].to_numpy()
        out[system] = {
            "marks": [(l1.get(r, frozenset()), l2.get(r, frozenset())) for r in rows],
            "dur": tr["Duration (s)"].to_numpy(float),
            "delays": [delays.get(r, empty) for r in rows],
            "onsets": tr["Onset (s)"].to_numpy(float) if usable else None,
            "usable": usable,
        }
    return out


def block_length(t):
    """Block length of the circular block bootstrap of one training sequence."""
    m = len(t["marks"])
    if m <= 1:
        return 1
    if t["usable"]:
        span = float(t["onsets"][-1] - t["onsets"][0])
        if span <= 0:
            return 1
        L = int(round((m - 1) * sc.BLOCK / span))
        return int(np.clip(L, 1, max(1, (m - 1) // 10)))
    return max(1, int(round(m ** (1.0 / 3.0))))


def circular_blocks(rng, length, L, need):
    """Indices of a circular block bootstrap of the given length."""
    idx = []
    while len(idx) < need:
        s = int(rng.integers(length))
        idx.extend(((s + np.arange(L)) % length).tolist())
    return np.asarray(idx[:need], int)


def build_profile(t, n, rng, L):
    """One version of the replay; rng None gives the plain replay."""
    m = len(t["marks"])
    k = min(n, m)
    if rng is None:
        mi = np.arange(m - k, m, dtype=int)
    else:
        mi = circular_blocks(rng, m, L, k) if k else np.array([], int)
    marks = [t["marks"][i] for i in mi]
    dur = t["dur"][mi]
    dl = np.concatenate([t["delays"][i] for i in mi]) if len(mi) else np.array([])
    if t["usable"]:
        on = t["onsets"]
        if m == 0:
            times, gaps = np.array([0.0]), np.array([])
        else:
            g = np.diff(on)
            if rng is not None and len(g):
                g = g[circular_blocks(rng, len(g), L, len(g))]
            times = on - on[0] if rng is None else np.r_[0.0, np.cumsum(g)]
            gaps = g
    else:
        times = gaps = None
    return sc.profile(times, gaps, marks, dur[np.isfinite(dur)], dl)


def build_version(train, real, lengths, v):
    """One version of the training replay: the original when v is zero, a block bootstrap otherwise."""
    rng = None if v == 0 else np.random.default_rng(v)
    return {s: build_profile(train[s], real[s]["n"], rng, lengths[s]) for s in sorted(real)}


def same_profile(a, b):
    """True when two profiles are identical."""
    for key in ("times", "gaps"):
        if (a[key] is None) != (b[key] is None):
            return False
        if a[key] is not None and (len(a[key]) != len(b[key]) or
                                   (len(a[key]) and np.abs(a[key] - b[key]).max() > TOL)):
            return False
    if a["marks"] != b["marks"]:
        return False
    for key in ("dur", "delays"):
        if len(a[key]) != len(b[key]) or (len(a[key]) and np.abs(a[key] - b[key]).max() > TOL):
            return False
    return True


# --------------------------------------------------------------------------------------------- workers

def init_values(real, profs):
    """Store the real profile and the replay versions in the worker process."""
    global REAL, PROFS
    REAL, PROFS = real, profs


def value_job(j):
    """Comparison of one replay version with the real test period."""
    v, prof = PROFS[j]
    return sc.compare_all(REAL, prof, GENERATOR, v)


# ----------------------------------------------------------------------------------------------- summary

def side_by_side(stat, rep):
    """Coverage of the statistical layer and of the replay side by side."""
    keys = ["Source", "Quantity"]
    cols = ["Real", "Generated 5%", "Generated 95%", "Value test", "Real mean distance", "Distance test"]
    a = stat[keys + cols].rename(columns={c: f"{c}, statistical layer" for c in cols if c != "Real"})
    b = rep[keys + cols].rename(columns={c: f"{c}, replay" for c in cols if c != "Real"})
    b = b.rename(columns={"Real": "Real (replay file)"})
    m = a.merge(b, on=keys, how="outer")
    da, db = m["Real mean distance, statistical layer"], m["Real mean distance, replay"]
    m["Closer to the real period"] = np.where(
        ~(np.isfinite(da) & np.isfinite(db)), "not measured",
        np.where(np.abs(da - db) <= 1e-12, "tie", np.where(da < db, STAT, GENERATOR)))
    return m


def main():
    """Run the replay versions, their coverage summary and the comparison with the statistical layer."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", type=int, default=N_VERSIONS)
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = ("blocks.csv", "values.csv", "references.csv", "summary.csv", "side_by_side.csv",
             "by_family.csv", "by_source.csv", "log.txt")
    paths = {k: os.path.join(args.out, f"replay_{k}") for k in names}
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
    log(f"real test systems {len(real)}, real test incidents {sum(r['n'] for r in real.values())}")
    train = load_train(real)
    missing = sorted(set(real) - set(train))
    if missing:
        raise KeyError(f"systems without a training entry: {missing[:5]}")
    lengths = {s: block_length(train[s]) for s in real}

    plain = build_version(train, real, lengths, 0)
    bad = [s for s in real if not same_profile(plain[s], real[s]["replay"])]
    if bad:
        raise RuntimeError(f"the rebuilt plain replay differs from load_real for {len(bad)} systems: {bad[:5]}")
    log(f"check passed: plain replay rebuilt identically for {len(real)} systems")

    blocks = pd.DataFrame([{"Source": real[s]["source"], "System": s, "Gaps usable": real[s]["usable"],
                            "Training incidents": len(train[s]["marks"]), "Block length": lengths[s],
                            "Real test incidents": real[s]["n"]} for s in sorted(real)])
    blocks.to_csv(paths["blocks.csv"], index=False, encoding="utf-8", lineterminator="\n")
    bl = blocks.groupby("Source").agg(Systems=("System", "size"),
                                      **{"Training incidents, median": ("Training incidents", "median"),
                                         "Block length, median": ("Block length", "median"),
                                         "Block length, min": ("Block length", "min"),
                                         "Block length, max": ("Block length", "max")})
    log("\nBlock length per source (incidents):")
    log(bl.to_string())

    seeds = list(range(1, args.versions + 1))
    profs = []
    for v in seeds:
        prof = build_version(train, real, lengths, v)
        cc.intern_marks(prof)
        profs.append(prof)
    log(f"\nversions built: {len(profs)} in {time.time() - t0:.0f} s")

    with Pool(WORKERS, initializer=init_values, initargs=(real, list(zip(seeds, profs)))) as pool:
        parts = pool.map(value_job, range(len(profs)), chunksize=1)
    values = pd.DataFrame([r for p in parts for r in p])
    values.to_csv(paths["values.csv"], index=False, encoding="utf-8", lineterminator="\n")
    log(f"versions measured in {time.time() - t0:.0f} s")

    real_ref = (values[np.isfinite(values["Distance"])].groupby(["Source", "Quantity"], sort=False)["Distance"]
                .agg(["mean", "size"]).reset_index()
                .rename(columns={"mean": "Mean distance", "size": "Draws"}))
    real_ref.insert(0, "Reference", "real")
    with Pool(WORKERS, initializer=cc.init_refs, initargs=(real, profs, seeds)) as pool:
        ref_parts = pool.map(cc.ref_job, range(len(profs)), chunksize=1)
    refs = pd.concat([real_ref, pd.DataFrame([r for p in ref_parts for r in p])], ignore_index=True)
    refs["Reference"] = refs["Reference"].str.replace("draw ", "version ", regex=False)
    refs.to_csv(paths["references.csv"], index=False, encoding="utf-8", lineterminator="\n")
    log(f"distance test done in {time.time() - t0:.0f} s")

    summ = cc.summarize(values, refs)
    summ.to_csv(paths["summary.csv"], index=False, encoding="utf-8", lineterminator="\n")

    stat = pd.read_csv(PART1)
    sbs = side_by_side(stat, summ)
    sbs.to_csv(paths["side_by_side.csv"], index=False, encoding="utf-8", lineterminator="\n")

    missing = sorted((set(summ["Quantity"]) | set(stat["Quantity"])) - set(cr.FAMILY))
    if missing:
        raise KeyError(f"quantities without a family: {missing}")
    fam, src = [], []
    for name, d in ((STAT, stat), (GENERATOR, summ)):
        d = d.copy()
        d["Family"] = d["Quantity"].map(cr.FAMILY)
        f, s = cr.table(d, "Family"), cr.table(d, "Source")
        f.insert(0, "Generator", name)
        s.insert(0, "Generator", name)
        fam.append(f)
        src.append(s)
    fam, src = pd.concat(fam, ignore_index=True), pd.concat(src, ignore_index=True)
    fam.to_csv(paths["by_family.csv"], index=False, encoding="utf-8", lineterminator="\n")
    src.to_csv(paths["by_source.csv"], index=False, encoding="utf-8", lineterminator="\n")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 500)
    log("\nPer family:")
    log(fam.to_string(index=False))
    log("\nPer source:")
    log(src.to_string(index=False))
    log("\nCloser to the real period (mean distance to the versions or draws):")
    log(sbs["Closer to the real period"].value_counts().to_string())
    v = summ[summ["Value test"].notna()]
    d = summ[summ["Distance test"].notna()]
    log(f"\nTotal replay: value test inside {int((v['Value test'] == 'inside').sum())} of {len(v)}; "
        f"distance test covered {int((d['Distance test'] == 'covered').sum())} of {len(d)}")
    log("\nvalue rank histogram, replay (10 bins):")
    log(pd.cut(v["Value rank"], [i / 10 for i in range(11)], include_lowest=True).value_counts(sort=False).to_string())
    log(f"\ntotal time {time.time() - t0:.0f} s")
    with open(paths["log.txt"], "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
