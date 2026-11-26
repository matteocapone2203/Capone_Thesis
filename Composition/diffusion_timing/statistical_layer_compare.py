r"""Same measures for the real test period, the joint diffusion model and the statistical layer.

Step 3 of the comparison between the joint diffusion model (corrected training, three seeds) and the
statistical incident layer (statistical_layer_fit.py and statistical_layer_generate.py, three seeds).
Every quantity is computed by the same function for the real test incidents and for each generated
table, per source of the default training set. A control is added: the training period of every
system replayed as it is (training replay), which shows how far the test period is from a plain copy
of the past.

Conventions, shared by all generators:
  time 0        the first real test incident of the system; generated onsets are measured from it
                and the first real incident is counted on both sides, as in summarize_training.py
  horizon       last minus first real test onset of the system
  marks         the first n generated incidents of the system, n = real test incidents, so that the
                mark measures do not depend on the count error
  weights       measures computed per system are averaged with the number of real test incidents of
                the system, so that systems with many generated incidents but few real ones (NOAA)
                do not dominate
  not computed  a quantity is left out for a source when the real data does not have it (gaps in
                ALFA, CATS, NASA, RflyMAD; durations in NOAA, TDRS-1 and the experiments; delays
                outside ESA, ALFA, CATS, RflyMAD) or when no system has enough values

Quantities (Real = value of the real test period, Generated = value of the generator, Distance = the
gap between the two, 0 for the real test period against itself):
  Count ratio                       generated over real incidents in the horizon, summed over systems
  Count error                       sum over systems of |generated - real| / sum of real
  Counts per 30 days, mean          mean count in 30-day blocks of the horizon (one block scaled to
                                    30 days when the horizon is shorter)
  Counts per 30 days, W1            Wasserstein-1 between real and generated block counts, divided
                                    by the mean real block count
  Counts per 30 days, paired error  sum over blocks of |generated - real| / sum of real
  Dispersion of counts per 30 days  variance over mean of the block counts, median over systems with
                                    at least 3 blocks (1 for a Poisson process)
  Inter-event distance              Wasserstein-1 between log10(1 + gap in s) of real test gaps and of
                                    all generated gaps of the system (decades), weighted mean
  Median gap (days)                 weighted geometric mean of the per-system medians
  Gap CV                            standard deviation over mean of the gaps, weighted mean
  Level-1 groups per incident, share with one level-1 group, share with no level-1 group,
  level-2 groups per incident       pooled over incidents
  Copied share                      share of incidents whose pair (level-1 set, level-2 set) occurs
                                    in the training incidents of the same system; the real value is
                                    the share of real test incidents that repeat a training set
  Group frequency distance (level 1 and 2)
                                    per system, sum over groups of |share of incidents touching the
                                    group, real - generated| over the same sum for real, weighted mean
  Co-presence distance (level 1 and 2)
                                    per system, sum over group pairs of |share of incidents touching
                                    both, real - generated| over the same sum for real, weighted mean;
                                    only systems where real incidents touch at least one pair
  Duration distance                 Wasserstein-1 between log10(1 + duration in s), weighted mean
  Median duration (s)               weighted geometric mean of the per-system medians
  Delay distance                    Wasserstein-1 between log10(1 + delay in s) of the positive
                                    level-1 delays, measured from the earliest known delay of the
                                    incident, pooled per source
  Median positive delay (s)         pooled per source

Before the comparison the real test period is measured against itself; every distance must be 0,
otherwise the script stops.

Inputs: data\incidents.csv, data\incident_groups.csv, results\generated_full2_seed1-3.csv,
statistical_layer\generated_stat_seed1-3.csv.
Outputs (folder statistical_layer, existing files are never overwritten):
  step3_compare_seeds.csv   one row per source, generator, seed and quantity
  step3_compare_table.csv   mean, minimum and maximum over the seeds
  step3_compare_log.txt     printed output

Usage:
    python statistical_layer_compare.py
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "statistical_layer")
DAY = 86400.0
BLOCK = 30.0 * DAY
MIN_GAPS = 2
MIN_VALUES = 3
MIN_BLOCKS = 3
WORKERS = 4
SEEDS = (1, 2, 3)
GENERATORS = [("diffusion", RESULTS, "full2"), ("statistical layer", OUT, "stat")]
REPLAY = "training replay"
PREFIX = "step3_compare"
TOL = 1e-9
STR_COLS = {"Groups level 1": str, "Groups level 2": str, "Delays level 1 (s)": str}

REAL = None


# ------------------------------------------------------------------------------------------ parsing

def parse_set(s):
    """Parse a semicolon-separated set of integer codes."""
    if not isinstance(s, str) or not s.strip():
        return frozenset()
    return frozenset(int(float(x)) for x in s.split(";") if x.strip())


def relative_positive(v):
    """Positive delays measured from the earliest known delay of the incident."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return v
    v = v - v.min()
    return v[v > 0]


def parse_delays(s):
    """Parse semicolon-separated delays and keep them relative and positive."""
    if not isinstance(s, str) or not s.strip():
        return np.array([])
    return relative_positive([float(x) for x in s.split(";") if x.strip()])


def profile(times, gaps, marks, durations, delays):
    """Profile of one system: onset times, gaps, marks, durations and delays."""
    return {"times": times, "gaps": gaps, "marks": marks, "dur": np.asarray(durations, float),
            "delays": np.asarray(delays, float)}


# ------------------------------------------------------------------------------------------ real data

def load_real():
    """Real test-period profiles of every system, with the training replay."""
    inc = pd.read_csv(os.path.join(DATA, "incidents.csv"), low_memory=False)
    inc = inc[inc["Default training set"].astype(bool)]
    grp = pd.read_csv(os.path.join(DATA, "incident_groups.csv"), low_memory=False)
    grp = grp[grp["Row"].isin(inc["Row"])]
    sets = grp.groupby(["Row", "Level"])["Index"].agg(lambda s: frozenset(int(x) for x in s))
    l1 = {r: v for (r, lv), v in sets.items() if lv == 1}
    l2 = {r: v for (r, lv), v in sets.items() if lv == 2}
    k = grp[(grp["Level"] == 1) & grp["Delay known"].astype(bool)]
    delays = {r: relative_positive(d.values) for r, d in k.groupby("Row")["Delay (s)"]}
    empty = np.array([])

    def part(d):
        """Marks of one part of the incidents."""
        rows = d["Row"].to_numpy()
        marks = [(l1.get(r, frozenset()), l2.get(r, frozenset())) for r in rows]
        dur = d["Duration (s)"].to_numpy(float)
        dl = np.concatenate([delays.get(r, empty) for r in rows]) if len(rows) else empty
        return marks, dur[np.isfinite(dur)], dl

    real = {}
    for system, d in inc.groupby("System", sort=True):
        te = d[d["Split"] == "test"]
        if len(te) == 0:
            continue
        tr = d[d["Split"] == "train"]
        usable = bool(d["Gaps usable"].astype(bool).all())
        key = "Onset (s)" if usable else "Row"
        te = te.sort_values([key, "Row"], kind="mergesort")
        tr = tr.sort_values([key, "Row"], kind="mergesort")
        n = len(te)
        m_te, dur_te, dl_te = part(te)
        tail = tr.iloc[max(0, len(tr) - n):]
        m_rp, dur_rp, dl_rp = part(tail)
        if usable:
            on = te["Onset (s)"].to_numpy(float)
            t_te, g_te, H = on - on[0], np.diff(on), float(on[-1] - on[0])
            on_tr = tr["Onset (s)"].to_numpy(float)
            t_rp = on_tr - on_tr[0] if len(on_tr) else np.array([0.0])
            g_rp = np.diff(on_tr)
        else:
            t_te = g_te = t_rp = g_rp = None
            H = np.nan
        m_tr, _, _ = part(tr)
        real[system] = {"source": d["Source"].values[0], "usable": usable, "H": H, "n": n,
                        "train sets": set(m_tr),
                        "test": profile(t_te, g_te, m_te, dur_te, dl_te),
                        "replay": profile(t_rp, g_rp, m_rp, dur_rp, dl_rp)}
    return real


# ------------------------------------------------------------------------------------- generated data

def load_generated(path, real):
    """Profiles of a generated file and the count of negative values found."""
    g = pd.read_csv(path, dtype=STR_COLS, low_memory=False)
    out, negative = {}, 0
    for system, d in g.groupby("System", sort=False):
        if system not in real:
            continue
        r = real[system]
        d = d.sort_values("Position", kind="mergesort")
        head = d.iloc[:r["n"]]
        marks = [(parse_set(a), parse_set(b)) for a, b in zip(head["Groups level 1"], head["Groups level 2"])]
        if r["usable"]:
            on = d["Onset (s)"].to_numpy(float)
            on = np.sort(on[np.isfinite(on)])
            gaps = d["Gap (s)"].to_numpy(float)
            gaps = gaps[np.isfinite(gaps)]
            negative += int((gaps < 0).sum())
            times, gaps = np.r_[0.0, on], np.clip(gaps, 0.0, None)
        else:
            times = gaps = None
        dur = head["Duration (s)"].to_numpy(float)
        dl = [parse_delays(s) for s in head["Delays level 1 (s)"]]
        out[system] = profile(times, gaps, marks, dur[np.isfinite(dur)],
                              np.concatenate(dl) if dl else np.array([]))
    return out, negative


# -------------------------------------------------------------------------------------------- measures

def log1p10(x):
    """Base-10 logarithm of one plus the value."""
    return np.log10(1.0 + np.asarray(x, float))


def block_counts(times, H):
    """Incident counts in blocks of fixed length over a span H."""
    if not H > 0:
        return None
    if H >= BLOCK:
        nb = int(H // BLOCK)
        return np.histogram(times, bins=nb, range=(0.0, nb * BLOCK))[0].astype(float)
    return np.array([np.sum(times <= H) * BLOCK / H])


def wmean(values, weights):
    """Weighted mean over finite values."""
    v, w = np.asarray(values, float), np.asarray(weights, float)
    ok = np.isfinite(v)
    return float(np.sum(v[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else np.nan


def incidence(marks, level, size):
    """Binary incidence matrix of the groups touched by each incident at one level."""
    X = np.zeros((len(marks), size))
    for i, m in enumerate(marks):
        if m[level]:
            X[i, list(m[level])] = 1.0
    return X


def group_distances(rm, gm, level):
    """Relative L1 of group frequencies and of pair co-presence for one system and one level."""
    idx = [i for m in rm + gm for i in m[level]]
    if not idx:
        return np.nan, np.nan
    size = max(idx) + 1
    Xr, Xg = incidence(rm, level, size), incidence(gm, level, size)
    fr, fg = Xr.mean(0), Xg.mean(0)
    freq = np.abs(fr - fg).sum() / fr.sum() if fr.sum() > 0 else np.nan
    iu = np.triu_indices(size, 1)
    Cr = (Xr.T @ Xr / len(Xr))[iu]
    Cg = (Xg.T @ Xg / len(Xg))[iu]
    cop = np.abs(Cr - Cg).sum() / Cr.sum() if Cr.sum() > 0 else np.nan
    return freq, cop


def compare(real, prof, systems):
    """Quantities of one source: rows with Real, Generated and Distance."""
    rows = []

    def add(q, rv, gv, dist, n_sys):
        """Append one comparison row."""
        rows.append({"Quantity": q, "Real": rv, "Generated": gv, "Distance": dist, "Systems": n_sys})

    present = [s for s in systems if s in prof and len(prof[s]["marks"])]
    add("Systems without generated incidents", 0, len(systems) - len(present), len(systems) - len(present),
        len(systems))
    timed = [s for s in present if real[s]["usable"]]

    # Counts and inter-event times.
    if timed:
        nr = np.array([real[s]["n"] for s in timed], float)
        ng = np.array([np.sum(prof[s]["times"] <= real[s]["H"]) for s in timed], float)
        ratio = ng.sum() / nr.sum()
        add("Count ratio", 1.0, ratio, abs(ratio - 1.0), len(timed))
        err = np.abs(ng - nr).sum() / nr.sum()
        add("Count error", 0.0, err, err, len(timed))
        br, bg, disp_r, disp_g = [], [], [], []
        for s in timed:
            a = block_counts(real[s]["test"]["times"], real[s]["H"])
            b = block_counts(prof[s]["times"], real[s]["H"])
            if a is None:
                continue
            br.append(a)
            bg.append(b)
            if len(a) >= MIN_BLOCKS and a.mean() > 0 and b.mean() > 0:
                disp_r.append(a.var() / a.mean())
                disp_g.append(b.var() / b.mean())
        if br:
            br, bg = np.concatenate(br), np.concatenate(bg)
            add("Counts per 30 days, mean", br.mean(), bg.mean(), abs(bg.mean() - br.mean()), len(timed))
            w1 = wasserstein_distance(br, bg) / br.mean() if br.mean() > 0 else np.nan
            add("Counts per 30 days, W1", 0.0, w1, w1, len(timed))
            pe = np.abs(br - bg).sum() / br.sum() if br.sum() > 0 else np.nan
            add("Counts per 30 days, paired error", 0.0, pe, pe, len(timed))
        if disp_r:
            mr, mg = float(np.median(disp_r)), float(np.median(disp_g))
            add("Dispersion of counts per 30 days", mr, mg, abs(mg - mr), len(disp_r))
        w, d1, medr, medg, cvr, cvg = [], [], [], [], [], []
        for s in timed:
            gr, gg = real[s]["test"]["gaps"], prof[s]["gaps"]
            if len(gr) < MIN_GAPS or len(gg) < MIN_GAPS:
                continue
            w.append(real[s]["n"])
            d1.append(wasserstein_distance(log1p10(gr), log1p10(gg)))
            medr.append(np.log10(np.median(gr) / DAY + 1.0 / DAY))
            medg.append(np.log10(np.median(gg) / DAY + 1.0 / DAY))
            cvr.append(gr.std() / gr.mean() if gr.mean() > 0 else np.nan)
            cvg.append(gg.std() / gg.mean() if gg.mean() > 0 else np.nan)
        if w:
            dist = wmean(d1, w)
            add("Inter-event distance", 0.0, dist, dist, len(w))
            a, b = 10 ** wmean(medr, w), 10 ** wmean(medg, w)
            add("Median gap (days)", a, b, abs(np.log10(b / a)), len(w))
            a, b = wmean(cvr, w), wmean(cvg, w)
            add("Gap CV", a, b, abs(b - a), len(w))

    # Marks.
    if present:
        rm_all = [m for s in present for m in real[s]["test"]["marks"]]
        gm_all = [m for s in present for m in prof[s]["marks"]]
        for q, f in [("Level-1 groups per incident", lambda m: len(m[0])),
                     ("Share with one level-1 group", lambda m: float(len(m[0]) == 1)),
                     ("Share with no level-1 group", lambda m: float(len(m[0]) == 0)),
                     ("Level-2 groups per incident", lambda m: len(m[1]))]:
            a = float(np.mean([f(m) for m in rm_all]))
            b = float(np.mean([f(m) for m in gm_all]))
            add(q, a, b, abs(b - a), len(present))
        cr = np.mean([m in real[s]["train sets"] for s in present for m in real[s]["test"]["marks"]])
        cg = np.mean([m in real[s]["train sets"] for s in present for m in prof[s]["marks"]])
        add("Copied share", float(cr), float(cg), abs(float(cg) - float(cr)), len(present))
        for level, name in [(0, "level 1"), (1, "level 2")]:
            fw, fv, cw, cv = [], [], [], []
            for s in present:
                fq, cp = group_distances(real[s]["test"]["marks"], prof[s]["marks"], level)
                if np.isfinite(fq):
                    fw.append(real[s]["n"])
                    fv.append(fq)
                if np.isfinite(cp):
                    cw.append(real[s]["n"])
                    cv.append(cp)
            if fw:
                v = wmean(fv, fw)
                add(f"Group frequency distance, {name}", 0.0, v, v, len(fw))
            if cw:
                v = wmean(cv, cw)
                add(f"Co-presence distance, {name}", 0.0, v, v, len(cw))

    # Durations.
    w, d1, medr, medg = [], [], [], []
    for s in present:
        dr, dg = real[s]["test"]["dur"], prof[s]["dur"]
        if len(dr) < MIN_VALUES or len(dg) < MIN_VALUES:
            continue
        w.append(real[s]["n"])
        d1.append(wasserstein_distance(log1p10(dr), log1p10(dg)))
        medr.append(np.log10(np.median(dr) + 1.0))
        medg.append(np.log10(np.median(dg) + 1.0))
    if w:
        dist = wmean(d1, w)
        add("Duration distance", 0.0, dist, dist, len(w))
        a, b = 10 ** wmean(medr, w), 10 ** wmean(medg, w)
        add("Median duration (s)", a, b, abs(np.log10(b / a)), len(w))

    # Delays.
    dr = np.concatenate([real[s]["test"]["delays"] for s in present]) if present else np.array([])
    dg = np.concatenate([prof[s]["delays"] for s in present]) if present else np.array([])
    if len(dr) >= MIN_VALUES and len(dg) >= MIN_VALUES:
        dist = wasserstein_distance(log1p10(dr), log1p10(dg))
        add("Delay distance", 0.0, dist, dist, len(present))
        a, b = float(np.median(dr)), float(np.median(dg))
        add("Median positive delay (s)", a, b, abs(np.log10((b + 1.0) / (a + 1.0))), len(present))
    return rows


def compare_all(real, prof, generator, seed):
    """All comparison rows between the real test period and one generated profile."""
    by_source = {}
    for s, r in real.items():
        by_source.setdefault(r["source"], []).append(s)
    rows = []
    for source in sorted(by_source):
        for row in compare(real, prof, by_source[source]):
            rows.append({"Source": source, "Generator": generator, "Seed": seed, **row})
    return rows


# --------------------------------------------------------------------------------------------- workers

def init(real):
    """Store the real profiles in the worker process."""
    global REAL
    REAL = real


def job(args):
    """Comparison of one generator and seed with the real test period."""
    generator, seed, path = args
    if generator == REPLAY:
        prof, negative = {s: r["replay"] for s, r in REAL.items()}, 0
    else:
        prof, negative = load_generated(path, REAL)
    return compare_all(REAL, prof, generator, seed), (generator, seed, negative)


def main():
    """Compare the joint diffusion model, the statistical layer and the replay and write the tables."""
    paths = {k: os.path.join(OUT, f"{PREFIX}_{k}") for k in ("seeds.csv", "table.csv", "log.txt")}
    for p in paths.values():
        if os.path.exists(p):
            raise FileExistsError(p)
    lines = []

    def log(msg):
        """Print a line and keep it for the log file."""
        print(msg, flush=True)
        lines.append(str(msg))

    real = load_real()
    log(f"real test systems {len(real)}, real test incidents {sum(r['n'] for r in real.values())}")

    # The real test period against itself: every distance must be zero.
    check = pd.DataFrame(compare_all(real, {s: r["test"] for s, r in real.items()}, "real", 0))
    bad = check[check["Distance"].abs() > TOL]
    if len(bad):
        log(bad.to_string())
        raise RuntimeError("the real test period against itself gives non-zero distances")
    log(f"self check passed: {len(check)} quantities, all distances zero")

    jobs = [(REPLAY, 0, None)]
    for generator, folder, tag in GENERATORS:
        for seed in SEEDS:
            p = os.path.join(folder, f"generated_{tag}_seed{seed}.csv")
            if not os.path.exists(p):
                raise FileNotFoundError(p)
            jobs.append((generator, seed, p))
    with Pool(WORKERS, initializer=init, initargs=(real,)) as pool:
        parts = pool.map(job, jobs, chunksize=1)
    rows = [r for p in parts for r in p[0]]
    for generator, seed, negative in (p[1] for p in parts):
        log(f"{generator} seed {seed}: negative gaps set to zero {negative}")

    res = pd.DataFrame(rows)
    res.to_csv(paths["seeds.csv"], index=False, encoding="utf-8", lineterminator="\n")
    keys = ["Source", "Quantity", "Generator"]
    tab = res.groupby(keys, sort=False).agg(
        Real=("Real", "first"), Generated=("Generated", "mean"), Generated_min=("Generated", "min"),
        Generated_max=("Generated", "max"), Distance=("Distance", "mean"), Distance_min=("Distance", "min"),
        Distance_max=("Distance", "max"), Systems=("Systems", "max")).reset_index()
    tab = tab.rename(columns={"Generated_min": "Generated min", "Generated_max": "Generated max",
                              "Distance_min": "Distance min", "Distance_max": "Distance max"})
    tab.to_csv(paths["table.csv"], index=False, encoding="utf-8", lineterminator="\n")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 500)
    for source, d in tab.groupby("Source", sort=True):
        piv = d.pivot(index="Quantity", columns="Generator", values="Distance")
        real_col = d.groupby("Quantity")["Real"].first()
        piv.insert(0, "Real value", real_col)
        log(f"\n{source}: distance to the real test period (mean over seeds)")
        log(piv.round(3).to_string())
    with open(paths["log.txt"], "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
