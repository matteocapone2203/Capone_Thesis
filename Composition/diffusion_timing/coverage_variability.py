r"""Coverage of the real test period when the statistical layer carries more variability.

The coverage test (coverage_check.py, coverage_cuts.py, coverage_ranks.py) found the statistical
incident layer centered on the real test period but overconfident: the value ranks form a symmetric U
and the real period is further from the draws than the draws are from each other. Two variants add
the variability that a single fit leaves out. Neither changes the fitted layer in use, the frozen
timing layer or any existing file.

Variant A, parameter uncertainty. The layer is refitted N_REFITS times on resampled training data
and every refit gives PER_REFIT of the draws (seeds 1 to N_REFITS * PER_REFIT, as in part 1):
  systems with usable gaps     moving blocks: the training span is cut into K_BOOT blocks of equal
                               length and K_BOOT blocks are drawn with replacement and laid end to
                               end, onsets shifted with their block; the span length is unchanged
  systems without usable gaps  the training incidents are drawn with replacement (marks only)
Test incidents, systems and groups are unchanged; resampled incidents take new row numbers and
their groups are copied. The fit is statistical_layer_fit.main with its own seed. Its two check
loops, which only fill report columns, are shortened (N_CHECK_FAST, N_MARK_FAST); the check option
verifies that this leaves the fitted models unchanged.

Variant B, A plus a level of the rate per draw. In every draw and source the mean gap of all systems
of the source is divided by a common factor exp(s z - s^2 / 2), z standard normal, so that the mean
factor is 1. The width s of a source comes from its training data only: every timed system with at
least MIN_OWN training incidents is cut into K blocks of about the test length (K = max(2, round of
training span over test span)), the excess dispersion of the block counts is
phi = max(0, (variance - mean) / mean^2), and s^2 = log(1 + median phi of the source). Sources
without such a system take the median over all systems. The factor is drawn from a fixed seed per
draw and source, so A and B share refits and generation seeds and differ only by the factor.

The two tests of part 1 (value test and distance test) and the rank histograms of part 4 are applied
unchanged to every variant.

Judging rule, fixed before the run, for the training share 0.70 against the layer in use (part 1):
  1 value ranks, all quantities: share in the two outer bins not above the 95% control quantile
    (the U is gone)
  2 distance test: more quantities covered than the layer in use
  3 ESA: value test inside and distance test covered, each not lower than the layer in use
  4 the comparison of section 8.4 is not worse: median over source and quantity of the ratio
    (mean distance of the real period to the draws, variant over layer in use) at most 1.05
A variant passes when all four hold. The other training shares are run only for a variant that
passes.

Outputs (folder statistical_layer\coverage_variability unless --out is given, existing files are
never overwritten):
  cut70\data\                         split of the share (identical to data\ at 0.70)
  cut70\refits\refitNN\               resampled data and refitted layer of every refit
  cut70\rate_width.csv                width s per source, with the excess dispersion per system
  cut70\A\, cut70\B\                  coverage_values.csv, coverage_references.csv, coverage_summary.csv
  cut70\judge.csv                     the four criteria per variant
  cut70\ranks_histograms.csv          rank histograms of the variants (part 4 method)
  cut70\variability_log.txt           printed output

Usage:
    python coverage_variability.py [--cut 0.7] [--refits 20] [--per-refit 5] [--out FOLDER] [--check]
"""
import argparse
import io
import os
import shutil
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import coverage_check as cc  # noqa: E402
import coverage_cuts as cu  # noqa: E402
import coverage_ranks as rk  # noqa: E402
import statistical_layer_compare as sc  # noqa: E402
import statistical_layer_fit as sf  # noqa: E402
import statistical_layer_generate as sg  # noqa: E402

DATA = os.path.join(HERE, "data")
FIT = os.path.join(HERE, "statistical_layer")
OUT_DEFAULT = os.path.join(FIT, "coverage_variability")
PART1 = os.path.join(FIT, "coverage")
PART4_HIST = os.path.join(FIT, "coverage_ranks", "ranks_histograms.csv")
N_REFITS = 20
PER_REFIT = 5
K_BOOT = 8
N_CHECK_FAST = 1
N_MARK_FAST = 10
SEED_BOOT = 20261123
SEED_LEVEL = 20261124
SEED_RANKS = 20261125
WORKERS = 4
TOL = 1e-9
RATIO_MAX = 1.05

REAL = None
JOBS_BY_REFIT = None
FACTORS = None
PER = None


def write_new(df, path):
    """Write a table as UTF-8 CSV with LF line endings, refusing to overwrite an existing file."""
    if os.path.exists(path):
        raise FileExistsError(path)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def rng_for(seed, *keys):
    """Random generator seeded by a seed and a list of keys."""
    return np.random.default_rng([seed] + [zlib.crc32(str(k).encode("utf-8")) for k in keys])


# ------------------------------------------------------------------------------------------- refits

def fit_init(n_check, n_mark):
    """Pool initializer of the refits: shortened report loops in the worker processes."""
    sf.N_CHECK = n_check
    sf.N_MARK_DRAWS = n_mark


def fast_pool(n):
    """Worker pool with shortened internal checks, used for the many refits."""
    return Pool(n, initializer=fit_init, initargs=(N_CHECK_FAST, N_MARK_FAST))


def resample(inc, grp, sy, refit):
    """Training incidents resampled by moving blocks (timed systems) or one by one (order only)."""
    default = inc["Default training set"].astype(bool)
    is_train = default & (inc["Split"] == "train")
    keep = inc[~is_train]
    syi = sy.set_index("System")
    next_row = int(inc["Row"].max()) + 1
    parts, old_rows = [], []
    for system, d in inc[is_train].groupby("System", sort=True):
        rng = rng_for(SEED_BOOT, refit, system)
        if d["Gaps usable"].astype(bool).all():
            lo = float(syi.loc[system, "Obs start (s)"])
            S = float(syi.loc[system, "Split time (s)"]) - lo
            L = S / K_BOOT
            on = d["Onset (s)"].to_numpy(float) - lo
            blk = np.clip(np.floor(on / L).astype(int), 0, K_BOOT - 1)
            for j, b in enumerate(rng.integers(K_BOOT, size=K_BOOT)):
                sel = d[blk == b].copy()
                sel["Onset (s)"] = lo + j * L + (on[blk == b] - b * L)
                parts.append(sel)
        else:
            idx = np.sort(rng.integers(len(d), size=len(d)))
            parts.append(d.iloc[idx].copy())
    tr = pd.concat(parts, ignore_index=True)
    tr = tr.sort_values(["System", "Onset (s)"], kind="mergesort").reset_index(drop=True)
    old_rows = tr["Row"].to_numpy(int)
    tr["Row"] = np.arange(next_row, next_row + len(tr))
    mapping = pd.DataFrame({"Old row": old_rows, "New row": tr["Row"].to_numpy(int)})
    g_new = grp.merge(mapping, left_on="Row", right_on="Old row", how="inner")
    g_new = g_new.drop(columns=["Row", "Old row"]).rename(columns={"New row": "Row"})[grp.columns]
    g_keep = grp[grp["Row"].isin(keep["Row"])]
    inc2 = pd.concat([keep, tr[inc.columns]], ignore_index=True).sort_values("Row", kind="mergesort")
    grp2 = pd.concat([g_keep, g_new], ignore_index=True).sort_values(["Row", "Level", "Slot"], kind="mergesort")
    return inc2.reset_index(drop=True), grp2.reset_index(drop=True)


def refit(folder, inc, grp, sy):
    """Refit the statistical layer on one resampled training set in a new folder."""
    data = os.path.join(folder, "data")
    os.makedirs(data)
    inc.to_csv(os.path.join(data, "incidents.csv"), index=False, encoding="utf-8", lineterminator="\n")
    grp.to_csv(os.path.join(data, "incident_groups.csv"), index=False, encoding="utf-8", lineterminator="\n")
    sy.to_csv(os.path.join(data, "systems.csv"), index=False, encoding="utf-8", lineterminator="\n")
    sf.DATA, sf.OUT = data, folder
    sf.N_CHECK, sf.N_MARK_DRAWS = N_CHECK_FAST, N_MARK_FAST
    sf.Pool = fast_pool
    sf.main()


def jobs_of(fit_folder, base_data):
    """Generation jobs of one fitted layer."""
    cc.DATA, cc.FIT = base_data, fit_folder
    return cc.build_jobs()


# ------------------------------------------------------------------------------------- rate level

def rate_width(inc, sy):
    """Width s of the common level factor per source, from the block counts of the training period."""
    inc = inc[inc["Default training set"].astype(bool) & (inc["Split"] == "train")]
    syi = sy.set_index("System")
    rows = []
    for system, d in inc.groupby("System", sort=True):
        if not d["Gaps usable"].astype(bool).all() or len(d) < sf.MIN_OWN:
            continue
        lo = float(syi.loc[system, "Obs start (s)"])
        S = float(syi.loc[system, "Split time (s)"]) - lo
        H = float(syi.loc[system, "Obs end (s)"]) - float(syi.loc[system, "Split time (s)"])
        K = max(2, int(round(S / H))) if H > 0 else 2
        c, _ = np.histogram(d["Onset (s)"].to_numpy(float) - lo, np.linspace(0.0, S, K + 1))
        m = c.mean()
        phi = max(0.0, (c.var(ddof=1) - m) / m ** 2) if m > 0 else np.nan
        rows.append({"Source": d["Source"].values[0], "System": system, "Training incidents": len(d),
                     "Blocks": K, "Block counts": ";".join(str(int(x)) for x in c), "Excess dispersion": phi})
    per = pd.DataFrame(rows)
    all_med = float(np.nanmedian(per["Excess dispersion"])) if len(per) else 0.0
    width = {}
    for src in sorted(inc["Source"].unique()):
        v = per.loc[per["Source"] == src, "Excess dispersion"].to_numpy(float) if len(per) else np.array([])
        v = v[np.isfinite(v)]
        med, frm = (float(np.median(v)), "own systems") if len(v) else (all_med, "median over all systems")
        width[src] = (float(np.sqrt(np.log1p(med))), frm, len(v))
    tab = pd.DataFrame([{"Source": s, "Width s": w, "Width from": f, "Systems used": n}
                        for s, (w, f, n) in width.items()])
    return {s: w for s, (w, _, _) in width.items()}, tab, per


def factors_for(seeds, sources, width):
    """Rate-level factor per draw and source, log-normal with the given width."""
    out = {}
    for seed in seeds:
        out[seed] = {}
        for src in sources:
            s = width.get(src, 0.0)
            z = rng_for(SEED_LEVEL, seed, src).standard_normal()
            out[seed][src] = float(np.exp(s * z - 0.5 * s * s))
    return out


# --------------------------------------------------------------------------------------- draws

def init_draws(real, jobs_by_refit, factors, per):
    """Store the real profile, the refits and the rate factors in the worker process."""
    global REAL, JOBS_BY_REFIT, FACTORS, PER
    REAL, JOBS_BY_REFIT, FACTORS, PER = real, jobs_by_refit, factors, per
    cc.REAL = real


def draw_job(seed):
    """One draw of a variant: the refit of its group and the optional rate factor."""
    jobs = JOBS_BY_REFIT[(seed - 1) // PER]
    rows = []
    for j in jobs:
        source, timing = j[0], j[3]
        if FACTORS is not None and timing is not None:
            f = FACTORS[seed][source]
            timing = {"tbar": timing["tbar"] / f, "par": timing["par"]}
            j = j[:3] + (timing,) + j[4:]
        rows.extend(sg.generate_system((seed,) + j))
    gen = pd.DataFrame.from_records(rows)
    buf = io.StringIO()
    gen.to_csv(buf, index=False, lineterminator="\n")
    buf.seek(0)
    prof, negative = sc.load_generated(buf, REAL)
    cc.intern_marks(prof)
    r = sc.compare_all(REAL, prof, cc.GENERATOR, seed)
    return seed, prof, r, negative, int((~gen["Finite"]).sum()), len(gen)


def run_variant(name, folder, real, jobs_by_refit, factors, per, seeds, log):
    """Run all draws of one variant and write its coverage summary."""
    os.makedirs(folder)
    t0 = time.time()
    with Pool(WORKERS, initializer=init_draws, initargs=(real, jobs_by_refit, factors, per)) as pool:
        parts = pool.map(draw_job, seeds, chunksize=1)
    t_draws = time.time() - t0
    profs, rows = [], []
    for seed, prof, r, negative, not_finite, n_rows in parts:
        cc.intern_marks(prof)
        profs.append(prof)
        rows.extend(r)
        if not_finite or negative:
            log(f"  variant {name}, draw {seed}: rows {n_rows}, not finite {not_finite}, negative gaps {negative}")
    values = pd.DataFrame(rows)
    write_new(values, os.path.join(folder, "coverage_values.csv"))
    real_ref = (values[np.isfinite(values["Distance"])].groupby(["Source", "Quantity"], sort=False)["Distance"]
                .agg(["mean", "size"]).reset_index().rename(columns={"mean": "Mean distance", "size": "Draws"}))
    real_ref.insert(0, "Reference", "real")
    t1 = time.time()
    with Pool(WORKERS, initializer=cc.init_refs, initargs=(real, profs, seeds)) as pool:
        ref_parts = pool.map(cc.ref_job, range(len(profs)), chunksize=1)
    t_refs = time.time() - t1
    refs = pd.concat([real_ref, pd.DataFrame([r for p in ref_parts for r in p])], ignore_index=True)
    write_new(refs, os.path.join(folder, "coverage_references.csv"))
    summ = cc.summarize(values, refs)
    write_new(summ, os.path.join(folder, "coverage_summary.csv"))
    v = summ[summ["Value test"].notna()]
    d = summ[summ["Distance test"].notna()]
    log(f"  variant {name}: value test inside {int((v['Value test'] == 'inside').sum())} of {len(v)}; "
        f"distance test covered {int((d['Distance test'] == 'covered').sum())} of {len(d)}; "
        f"draws {t_draws:.0f} s, distance test {t_refs:.0f} s")
    return values, refs, summ


# ---------------------------------------------------------------------------------------- judge

def counts(summ, source=None):
    """Coverage counts of a summary, optionally for one source."""
    s = summ if source is None else summ[summ["Source"] == source]
    v = s[s["Value test"].notna()]
    d = s[s["Distance test"].notna()]
    return (int((v["Value test"] == "inside").sum()), len(v),
            int((d["Distance test"] == "covered").sum()), len(d))


def judge(variants, cur_summ, cur_refs, cur_hist_row, log):
    """Compare the variants with the current layer on coverage, rank shape and median error."""
    rows, hists = [], []
    cur = counts(cur_summ)
    cur_esa = counts(cur_summ, "ESA")
    cur_real = cur_refs[cur_refs["Reference"] == "real"].set_index(["Source", "Quantity"])["Mean distance"]
    rng = np.random.default_rng(SEED_RANKS)
    for name, (values, refs, summ) in variants.items():
        setting = f"variant {name}"
        val, dist = rk.item_tables(values, refs)
        real = rk.real_ranks(setting, val, dist, summ, rng)
        ctrl = rk.control_ranks(setting, val, dist, rng)
        hist = rk.histograms(real, ctrl)
        hists.append(hist)
        h = hist[(hist["Kind"] == "value") & (hist["Grouping"] == "all")].iloc[0]
        new = counts(summ)
        esa = counts(summ, "ESA")
        var_real = refs[refs["Reference"] == "real"].set_index(["Source", "Quantity"])["Mean distance"]
        both = cur_real.index.intersection(var_real.index)
        a, b = var_real.loc[both].to_numpy(float), cur_real.loc[both].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
        ratio = float(np.median(a[ok] / b[ok]))
        c1 = bool(h["Outer share"] <= h["Outer share, control 95%"])
        c2 = new[2] > cur[2]
        c3 = esa[0] >= cur_esa[0] and esa[2] >= cur_esa[2]
        c4 = ratio <= RATIO_MAX
        rows.append({"Variant": name,
                     "Value inside": f"{new[0]} of {new[1]}", "Value inside, layer in use": f"{cur[0]} of {cur[1]}",
                     "Outer share": float(h["Outer share"]), "Outer share, control 95%": float(h["Outer share, control 95%"]),
                     "Outer share, layer in use": float(cur_hist_row["Outer share"]),
                     "Mean value rank": float(h["Mean rank"]), "Shape": h["Shape"],
                     "1 U gone": c1,
                     "Distance covered": f"{new[2]} of {new[3]}",
                     "Distance covered, layer in use": f"{cur[2]} of {cur[3]}", "2 more covered": c2,
                     "ESA value inside": f"{esa[0]} of {esa[1]}", "ESA value inside, layer in use": f"{cur_esa[0]} of {cur_esa[1]}",
                     "ESA covered": f"{esa[2]} of {esa[3]}", "ESA covered, layer in use": f"{cur_esa[2]} of {cur_esa[3]}",
                     "3 ESA not worse": c3,
                     "Median distance ratio to layer in use": ratio, "Quantities in the ratio": int(ok.sum()),
                     "4 comparison not worse": c4,
                     "Passes": bool(c1 and c2 and c3 and c4)})
    out = pd.DataFrame(rows)
    log("\nJudging rule:")
    log(out.T.to_string(header=False))
    return out, pd.concat(hists, ignore_index=True)


# ----------------------------------------------------------------------------------------- main

def main():
    """Run the refits, the two variants and their judgement."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", type=float, default=0.70)
    ap.add_argument("--refits", type=int, default=N_REFITS)
    ap.add_argument("--per-refit", type=int, default=PER_REFIT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--check", action="store_true",
                    help="refit without resampling and compare draw 1 with generated_stat_seed1.csv (share 0.70)")
    args = ap.parse_args()
    name = f"cut{int(round(args.cut * 100))}"
    root = os.path.join(args.out, name)
    if os.path.exists(root):
        raise FileExistsError(root)
    os.makedirs(os.path.join(root, "refits"))
    lines = []

    def log(msg):
        """Print a line and keep it for the log file."""
        print(msg, flush=True)
        lines.append(str(msg))

    def save_log():
        """Write the kept lines to the log file."""
        with open(os.path.join(root, "variability_log.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")

    t_all = time.time()
    inc0 = pd.read_csv(os.path.join(DATA, "incidents.csv"), low_memory=False)
    grp0 = pd.read_csv(os.path.join(DATA, "incident_groups.csv"), low_memory=False)
    sy0 = pd.read_csv(os.path.join(DATA, "systems.csv"))
    d = cu.check_current(inc0, sy0)
    log(f"check passed: split rebuilt at 70% identical to the common format (split time difference {d:.1e} s)")
    inc, sy = cu.resplit(inc0, sy0, args.cut)
    base = os.path.join(root, "data")
    os.makedirs(base)
    inc.to_csv(os.path.join(base, "incidents.csv"), index=False, encoding="utf-8", lineterminator="\n")
    sy.to_csv(os.path.join(base, "systems.csv"), index=False, encoding="utf-8", lineterminator="\n")
    shutil.copyfile(os.path.join(DATA, "incident_groups.csv"), os.path.join(base, "incident_groups.csv"))
    sc.DATA = base
    real = sc.load_real()
    global REAL
    REAL = real
    cc.REAL = real
    log(f"training share {args.cut:.2f}: real test systems {len(real)}, "
        f"real test incidents {sum(r['n'] for r in real.values())}")

    if args.check:
        if abs(args.cut - 0.70) > 1e-12:
            raise ValueError("the check runs at the share 0.70 only")
        t0 = time.time()
        folder = os.path.join(root, "refits", "refit00_no_resampling")
        refit(folder, inc, grp0, sy)
        log(f"refit without resampling, shortened report loops: {time.time() - t0:.0f} s")
        jobs = jobs_of(folder, base)
        init_draws(real, [jobs], None, 1)
        _, prof, r, _, _, _ = draw_job(1)
        f_prof, _ = sc.load_generated(os.path.join(FIT, "generated_stat_seed1.csv"), real)
        f_rows = pd.DataFrame(sc.compare_all(real, f_prof, cc.GENERATOR, 1))
        m_rows = pd.DataFrame(r)
        diff = np.nanmax(np.abs(f_rows["Generated"].to_numpy(float) - m_rows["Generated"].to_numpy(float)))
        same_nan = (f_rows["Generated"].isna().to_numpy() == m_rows["Generated"].isna().to_numpy()).all()
        if len(f_rows) != len(m_rows) or diff > TOL or not same_nan:
            raise RuntimeError(f"the shortened refit does not reproduce generated_stat_seed1.csv ({diff})")
        log(f"check passed: refit with shortened report loops reproduces generated_stat_seed1.csv "
            f"({len(f_rows)} quantities, max difference {diff:.2e})")
        save_log()

    width, wtab, wper = rate_width(inc, sy)
    write_new(wtab, os.path.join(root, "rate_width.csv"))
    write_new(wper, os.path.join(root, "rate_width_systems.csv"))
    log("\nWidth of the level factor per source (variant B):")
    log(wtab.round(3).to_string(index=False))

    jobs_by_refit = []
    t0 = time.time()
    for k in range(1, args.refits + 1):
        t1 = time.time()
        inc_k, grp_k = resample(inc, grp0, sy, k)
        folder = os.path.join(root, "refits", f"refit{k:02d}")
        refit(folder, inc_k, grp_k, sy)
        jobs_by_refit.append(jobs_of(folder, base))
        n_tr = int((inc_k["Default training set"].astype(bool) & (inc_k["Split"] == "train")).sum())
        log(f"refit {k}: training incidents {n_tr}, {time.time() - t1:.0f} s")
        save_log()
    t_refits = time.time() - t0
    log(f"refits done: {args.refits} in {t_refits:.0f} s")

    seeds = list(range(1, args.refits * args.per_refit + 1))
    sources = sorted({j[0] for jobs in jobs_by_refit for j in jobs})
    factors = factors_for(seeds, sources, width)
    variants = {}
    t0 = time.time()
    variants["A"] = run_variant("A", os.path.join(root, "A"), real, jobs_by_refit, None, args.per_refit, seeds, log)
    save_log()
    variants["B"] = run_variant("B", os.path.join(root, "B"), real, jobs_by_refit, factors, args.per_refit, seeds, log)
    t_variants = time.time() - t0
    save_log()

    if len(seeds) >= 20 and abs(args.cut - 0.70) < 1e-12:
        cur_summ = pd.read_csv(os.path.join(PART1, "coverage_summary.csv"))
        cur_refs = pd.read_csv(os.path.join(PART1, "coverage_references.csv"))
        h = pd.read_csv(PART4_HIST)
        cur_h = h[(h["Setting"] == "statistical layer, 70%") & (h["Kind"] == "value") & (h["Grouping"] == "all")].iloc[0]
        jt, hist = judge(variants, cur_summ, cur_refs, cur_h, log)
        write_new(jt, os.path.join(root, "judge.csv"))
        write_new(hist, os.path.join(root, "ranks_histograms.csv"))
        cols = ["Setting", "Kind", "Grouping", "Group", "Ranks", "Mean rank", "Outer share",
                "Outer share, control 5%", "Outer share, control 95%", "Shape"]
        log("\nRank histograms per family and source:")
        log(hist[hist["Grouping"] != "source"][cols].round(3).to_string(index=False))
        log(hist[hist["Grouping"] == "source"][cols].round(3).to_string(index=False))
    else:
        log("judging rule not applied (fewer than 20 draws or share other than 0.70)")
    log(f"\nrefits {t_refits:.0f} s, variants {t_variants:.0f} s, total time {time.time() - t_all:.0f} s")
    save_log()


if __name__ == "__main__":
    main()
