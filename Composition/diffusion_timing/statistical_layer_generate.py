"""Test-period generation with the statistical incident layer fitted by statistical_layer_fit.py.

Step 2 of the comparison between the joint diffusion model and the statistical layer. For every
system of the default training set with test incidents, the statistical layer generates as many
incidents as the diffusion model does (ceil(2 n_real / 64) windows of 64 incidents), in the same
table format, so that both are measured by the same code.

Timing: onsets start after the first real test onset (time 0), as in the diffusion generation. The
rate is the training rate of the system; the block multipliers of the base rate are drawn afresh,
so no test information enters. Training incidents do not excite the test period (no history
carried over), as in the diffusion model, which generates windows without the training history.
Systems whose gaps are not usable get no gaps or onsets (incident order only).

Marks: one draw of the fitted nested restaurant model per incident. Delays are written only for
levels with known delays in training; elsewhere they are "nan" (the start group keeps delay 0).
Durations are written only where training durations exist.

Outputs (folder statistical_layer, existing files are never overwritten):
  generated_stat_seed1.csv, seed2, seed3   same columns as generated_full2_seed*.csv
  train_stat_summary.csv                    per-source summary by summarize_training.py

Usage:
    python statistical_layer_generate.py
"""
import math
import os
import pickle
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "apriori_timing"))
sys.path.insert(0, os.path.join(BASE, "generated_marks"))
sys.path.insert(0, HERE)

import marks_model as mm  # noqa: E402,F401  (needed to unpickle the fitted models)
import statistical_layer_fit as sf  # noqa: E402
import summarize_training as st  # noqa: E402

DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "statistical_layer")
DAY = 86400.0
WINDOW = 64
FACTOR = 2.0
SEEDS = (1, 2, 3)
WORKERS = 4
TAG = "stat"


def simulate_onsets(n_gen, tbar, par, rng):
    """First n_gen onsets after time 0 of the fitted process at mean gap tbar."""
    out, offset = [], 0.0
    while sum(len(o) for o in out) < n_gen:
        n_target = max(int(1.5 * n_gen), 40)
        S = n_target * tbar
        t = sf.simulate_weibull(S, n_target, par, rng)
        out.append(offset + t)
        offset += S
    t = np.concatenate(out)[:n_gen]
    return t


def generate_system(args):
    """Generate the test-period incidents of one system with the fitted statistical layer."""
    seed, source, system, n_real, timing, model, index_of, has_l1, has_l2 = args
    rng = np.random.default_rng([seed, zlib.crc32(system.encode("utf-8"))])
    n_gen = max(1, int(math.ceil(FACTOR * n_real / WINDOW))) * WINDOW
    if timing is not None:
        onsets = simulate_onsets(n_gen, timing["tbar"], timing["par"], rng)
        gaps = np.diff(np.r_[0.0, onsets])
    else:
        onsets = gaps = np.full(n_gen, np.nan)
    rows = []
    for pos in range(n_gen):
        r = model.sample(rng)
        l1 = sorted(((index_of[(1, u)], u) for u in r["l1"]))
        d1 = []
        for _, u in l1:
            v = r["l1"][u]
            d1.append("0.000" if u == r["start"] else (f"{v:.3f}" if has_l1 else "nan"))
        on2 = {}
        for name, t in r["lags"]:
            g = name.split("\t", 1)[1]
            if g != "(none)":
                on2[g] = min(t, on2.get(g, np.inf))
        l2 = sorted((index_of[(2, g)], g) for g in on2)
        # A level-2 group has a known delay when it opens its subsystem (same onset as the subsystem)
        # or when level-2 delays are known in training.
        firsts = {v["first"].split("\t", 1)[1] for v in r["l2"].values()}
        d2 = [f"{on2[g]:.3f}" if (has_l2 or (g in firsts and (has_l1 or on2[g] == 0.0))) else "nan"
              for _, g in l2]
        rows.append({
            "Source": source, "System": system, "Position": pos, "Real test incidents": n_real,
            "Gap (s)": float(gaps[pos]), "Onset (s)": float(onsets[pos]),
            "Duration (s)": float(r["D"]) if model.has_d else np.nan,
            "Groups level 1": ";".join(str(i) for i, _ in l1),
            "Groups level 2": ";".join(str(i) for i, _ in l2),
            "Delays level 1 (s)": ";".join(d1), "Delays level 2 (s)": ";".join(d2),
            "Level-1 groups switched on outside the system set": 0,
            "Finite": bool(timing is None or (np.isfinite(gaps[pos]) and np.isfinite(onsets[pos]))),
        })
    return rows


def main():
    """Generate the test period of every system for each seed and write the files."""
    paths = [os.path.join(OUT, f"generated_{TAG}_seed{s}.csv") for s in SEEDS]
    paths.append(os.path.join(OUT, f"train_{TAG}_summary.csv"))
    for p in paths:
        if os.path.exists(p):
            raise FileExistsError(p)
    with open(os.path.join(OUT, "stat_fit_models.pkl"), "rb") as f:
        fit = pickle.load(f)
    timing_df = fit["timing"].set_index("System")
    models = fit["marks"]
    inc = pd.read_csv(os.path.join(DATA, "incidents.csv"), low_memory=False)
    grp = pd.read_csv(os.path.join(DATA, "incident_groups.csv"), low_memory=False)
    inc = inc[inc["Default training set"].astype(bool)]
    test = inc[inc["Split"] == "test"]
    tr = inc[inc["Split"] == "train"]

    # Vocabulary index of every group name, per vocabulary key; must be unique.
    idx = grp[["Vocabulary key", "Level", "Group", "Index"]].drop_duplicates()
    dup = idx.duplicated(["Vocabulary key", "Level", "Group"]).sum()
    if dup:
        raise ValueError(f"{dup} group names with more than one index")
    index_by_key = {}
    for (key, lv, g, i) in idx.itertuples(index=False):
        index_by_key.setdefault(key, {})[(int(lv), g)] = int(i)

    known = grp[grp["Row"].isin(tr["Row"]) & grp["Delay known"].astype(bool)]
    jobs_base = []
    for system, d in test.groupby("System", sort=True):
        source = d["Source"].values[0]
        key = d["Vocabulary key"].values[0]
        model = models[system] if system in models else models[f"{source} (all training incidents)"]
        t = timing_df.loc[system]
        timing = None
        if t["Timing"] == "fitted":
            timing = {"tbar": float(t["Mean gap (days)"]) * DAY, "par": {c: float(t[c]) for c in sf.SHAPE}}
        jobs_base.append((source, system, len(d), timing, model, index_by_key[key],
                          model.delay["l1"]["n"] > 0, model.delay["l2"]["n"] > 0))
    print("systems", len(jobs_base), "known delay rows in training", len(known), flush=True)

    for seed, path in zip(SEEDS, paths):
        jobs = [(seed,) + j for j in jobs_base]
        with Pool(WORKERS) as pool:
            parts = pool.map(generate_system, jobs, chunksize=4)
        gen = pd.DataFrame.from_records([r for p in parts for r in p])
        gen.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        print("seed", seed, "rows", len(gen), "not finite", int((~gen["Finite"]).sum()), flush=True)

    st.RESULTS = OUT
    res = st.summarize(TAG, list(SEEDS))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    num = res.select_dtypes("number").columns.drop("Seed")
    print(res.groupby("Source")[list(num)].mean().round(3).T.to_string())


if __name__ == "__main__":
    main()
