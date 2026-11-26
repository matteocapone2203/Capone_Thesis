"""Statistical incident layer fitted on the training period of every system of the common format.

Step 1 of the comparison between the joint diffusion model and the statistical layer: fit only, no
test-period generation. Every system of the default training set is fitted on its training split.

Timing (systems whose gaps are usable):
  Hawkes process with exponential kernel (branching ratio n, kernel scale kappa in units of the mean
  gap) on a base rate that varies slowly (block multipliers, log-normal with lag-one correlation rho
  and spread sigma). Base events follow a Weibull renewal process with shape k; k is calibrated on
  the local variation of the training gaps. The Hawkes fit is fit_hawkes of apriori_timing/when_model.py.
  Systems with fewer than MIN_OWN training incidents keep their own mean rate and take the shape
  parameters from the median of the fitted systems of their source, or of all sources when their
  source has none. Systems with fewer than two training incidents take the median mean gap of their
  source as well.

Marks (every system):
  level-1 and level-2 group sets from the nested Chinese restaurant processes of
  generated_marks/marks_model.py, with the catalogue restricted to the groups touched by the system
  in training, as in the diffusion model. Delays between groups and incident durations are fitted
  only where the data contain them; unknown delays are dropped, never filled. Dimensionless
  parameters (restaurant concentrations, delay laws, spread of the log duration) are pooled
  towards the median of the other systems of the same source, or of all systems when the source
  has fewer than three. Systems without training incidents use a model fitted on all training
  incidents of their source.

Outputs (new folder statistical_layer, existing files are never overwritten):
  stat_fit_timing.csv, stat_fit_marks.csv, stat_fit_coverage.csv, stat_fit_models.pkl

Usage:
    python statistical_layer_fit.py
"""
import os
import pickle
import sys
import zlib
from math import gamma as gamma_fn
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "apriori_timing"))
sys.path.insert(0, os.path.join(BASE, "generated_marks"))

import marks_model as mm  # noqa: E402
import when_model as wm  # noqa: E402
import when_model2 as w2  # noqa: E402

DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "statistical_layer")
DAY = 86400.0
MIN_OWN = 20
K_GRID = w2.K_GRID
N_CAL = 8
N_CHECK = 20
N_MARK_DRAWS = 1000
WORKERS = 4
SEED = 20261119
SHAPE = ["n", "kappa", "sigma", "rho", "k"]


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings, refusing to overwrite an existing file."""
    path = os.path.join(OUT, name)
    if os.path.exists(path):
        raise FileExistsError(path)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def rng_for(*keys):
    """Random generator seeded by the global seed and a list of keys."""
    return np.random.default_rng([SEED] + [zlib.crc32(str(k).encode("utf-8")) for k in keys])


# ----------------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------------

def simulate_weibull(S, n_target, par, rng):
    """Hawkes process on a slowly varying base rate whose base events form a Weibull renewal process.

    Same construction as simulate of when_model2.py, with Weibull instead of gamma increments of
    unit mean in the time change of the base rate.
    """
    n = float(np.clip(par["n"], 0.0, 0.95))
    kappa, sigma, rho, k = float(par["kappa"]), float(par["sigma"]), float(par["rho"]), float(par["k"])
    tbar = S / n_target
    B = max(2, int(n_target // wm.EVENTS_PER_BLOCK))
    L = S / B
    z = np.empty(B)
    z[0] = rng.standard_normal()
    for b in range(1, B):
        z[b] = rho * z[b - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal()
    mu = (1.0 - n) / tbar * np.exp(sigma * z - 0.5 * sigma ** 2)
    cum = np.r_[0.0, np.cumsum(mu * L)]
    total = cum[-1]
    scale = 1.0 / gamma_fn(1.0 + 1.0 / k)
    m = int(total * 1.3 + 10 * np.sqrt(total) + 10)
    u = np.cumsum(rng.weibull(k, m) * scale) - rng.uniform(0, 1)
    while u[-1] < total:
        u = np.r_[u, u[-1] + np.cumsum(rng.weibull(k, m) * scale)]
    u = u[(u >= 0) & (u < total)]
    b = np.clip(np.searchsorted(cum, u, side="right") - 1, 0, B - 1)
    gen = b * L + (u - cum[b]) / mu[b]
    events = [gen]
    cap, tot = 50 * n_target, len(gen)
    while len(gen) and n > 0 and tot < cap:
        kk = rng.poisson(n, len(gen))
        if kk.sum() == 0:
            break
        child = np.repeat(gen, kk) + rng.exponential(kappa * tbar, int(kk.sum()))
        gen = child[child <= S]
        events.append(gen)
        tot += len(gen)
    return np.sort(np.concatenate(events))


def gap_cv(t):
    """Coefficient of variation of the gaps of an onset sequence."""
    g = np.diff(np.sort(t))
    return float(g.std() / g.mean()) if len(g) > 2 and g.mean() > 0 else np.nan


def fit_timing_job(args):
    """Own fit of one system with at least MIN_OWN training incidents."""
    source, system, t, S = args
    rng = rng_for("timing", system)
    par = wm.fit_hawkes(t, S)
    target = w2.local_variation(t)
    N = len(t)
    lv = []
    for k in K_GRID:
        p = dict(par, k=float(k))
        lv.append(np.nanmean([w2.local_variation(simulate_weibull(S, N, p, rng)) for _ in range(N_CAL)]))
    lv = np.array(lv)
    i = int(np.nanargmin(np.abs(lv - target)))
    par["k"] = float(K_GRID[i])
    return {"Source": source, "System": system, **{c: par[c] for c in SHAPE}, "Hawkes blocks": par["blocks"],
            "Local variation real": target, "Local variation at chosen k": float(lv[i])}


def check_timing_job(args):
    """Training-period simulation with the final parameters: gap CV and local variation, not used in the fit."""
    system, t, S, par = args
    rng = rng_for("check", system)
    N = len(t)
    cv, lv, cnt = [], [], []
    for _ in range(N_CHECK):
        s = simulate_weibull(S, N, par, rng)
        cnt.append(len(s))
        cv.append(gap_cv(s))
        lv.append(w2.local_variation(s))
    return {"System": system, "Simulated count over real count": float(np.mean(cnt) / N),
            "Gap CV simulated": float(np.nanmean(cv)), "Local variation simulated": float(np.nanmean(lv))}


# ----------------------------------------------------------------------------
# Marks
# ----------------------------------------------------------------------------

def fit_delay_known(values, logd, scale):
    """fit_delay of marks_model.py on the known delays only."""
    v = np.asarray(values, float)
    ld = np.asarray(logd, float)
    ok = np.isfinite(v)
    out = _fit_delay_original(v[ok], ld[ok], scale)
    out["n"] = int(ok.sum())
    return out


_fit_delay_original = mm.fit_delay
mm.fit_delay = fit_delay_known


def level2_id(u, g2):
    """Identifier of a level-2 group inside its level-1 group."""
    return f"{u}\t{g2}"


def build_records(inc_rows, grp_rows, rng):
    """Nested description of every incident from the common format.

    Level-2 groups are attached to the level-1 group whose name is their prefix; when no name in the
    incident is a prefix, to the only level-1 group of the incident, or to the level-1 group they
    co-occur with most often. Delays are taken relative to the earliest known delay of the incident
    (level 1) and of the subsystem (level 2). Unknown delays stay unknown; ties and unknown starts
    are broken at random.
    """
    g1 = grp_rows[grp_rows["Level"] == 1].groupby("Row")
    g2 = grp_rows[grp_rows["Level"] == 2].groupby("Row")
    co = {}
    for row, d in grp_rows.groupby("Row"):
        u1 = d.loc[d["Level"] == 1, "Group"].tolist()
        for x in d.loc[d["Level"] == 2, "Group"]:
            for u in u1:
                co[(x, u)] = co.get((x, u), 0) + 1
    recs, issues = [], {"level-2 group attached by co-occurrence": 0, "level-1 group without level-2 group": 0}
    for _, r in inc_rows.iterrows():
        row = int(r["Row"])
        a = g1.get_group(row) if row in g1.groups else None
        if a is None:
            continue
        b = g2.get_group(row) if row in g2.groups else a.iloc[:0]
        d1 = dict(zip(a["Group"], a["Delay (s)"].astype(float)))
        known = [v for v in d1.values() if np.isfinite(v)]
        base = min(known) if known else np.nan
        cand = [u for u, v in d1.items() if np.isfinite(v) and v == base] if known else list(d1)
        start = cand[rng.integers(len(cand))]
        l1 = {u: (0.0 if u == start else (v - base if np.isfinite(v) else np.nan)) for u, v in d1.items()}
        kids = {u: {} for u in d1}
        for x, v in zip(b["Group"], b["Delay (s)"].astype(float)):
            pref = [u for u in d1 if x == u or x.startswith(u + "/") or x.startswith(u + "-")]
            if pref:
                u = max(pref, key=len)
            elif len(d1) == 1:
                u = next(iter(d1))
            else:
                u = max(d1, key=lambda q: co.get((x, q), 0))
                issues["level-2 group attached by co-occurrence"] += 1
            kids[u][level2_id(u, x)] = v
        l2, chan = {}, {}
        for u, ch in kids.items():
            if not ch:
                issues["level-1 group without level-2 group"] += 1
                ch = {level2_id(u, "(none)"): l1[u]}
            vals = np.array(list(ch.values()), float)
            names = list(ch)
            if np.isfinite(vals).any():
                m = float(np.nanmin(vals))
                firsts = [nm for nm, v in ch.items() if np.isfinite(v) and v == m]
            else:
                m = np.nan
                firsts = names
            first = firsts[rng.integers(len(firsts))]
            l2[u] = {"set": frozenset(names), "first": first,
                     "delays": [float(v - m) if np.isfinite(v) and np.isfinite(m) else np.nan
                                for nm, v in ch.items() if nm != first]}
            for nm in names:
                chan[nm] = {"lit": 1, "delays": []}
        dur = float(r["Duration (s)"]) if np.isfinite(r["Duration (s)"]) else np.nan
        recs.append({"Row": row, "System": r["System"], "start": start, "l1": l1, "l2": l2, "chan": chan, "D": dur, "frac": [],
                     "onset": float(r["Onset (s)"])})
    return recs, issues


def catalogue_of(recs):
    """Catalogue of the level-1 and level-2 groups seen in a set of incidents."""
    rows = set()
    for r in recs:
        for u, v in r["l2"].items():
            for g in v["set"]:
                rows.add((u, g))
    cat = pd.DataFrame(sorted(rows), columns=["L1", "L2"])
    cat["Channel"] = cat["L2"]
    return cat


def time_scale(recs):
    """Median positive known delay at level 1, else at level 2, else one second."""
    v1 = [v for r in recs for u, v in r["l1"].items() if u != r["start"] and np.isfinite(v) and v > 0]
    if len(v1) >= 5:
        return float(np.median(v1)), "median level-1 delay"
    v2 = [x for r in recs for v in r["l2"].values() for x in v["delays"] if np.isfinite(x) and x > 0]
    if len(v2) >= 5:
        return float(np.median(v2)), "median level-2 delay"
    return 1.0, "one second (no delays known)"


def fit_marks_job(args):
    """Fit the mark model of one system."""
    source, system, recs, scale = args
    m = mm.MarkModel(recs, catalogue_of(recs), scale)
    # Offsets of start and reached pairs from the known delays only (same shrinkage as marks_model.py).
    par = m.delay["l1"]
    res = {}
    for r in recs:
        logd = np.log(r["D"]) if np.isfinite(r["D"]) and r["D"] > 0 else np.nan
        for u, v in r["l1"].items():
            if u == r["start"] or not np.isfinite(v) or v <= 0:
                continue
            fit = par["mu"] + (par["beta"] * (logd - par["ld_mean"]) if np.isfinite(logd) else 0.0)
            res.setdefault((r["start"], u), []).append(np.log(v / scale) - fit)
    m.pair_off = {pr: float(np.sum(v) / (len(v) + 10.0)) for pr, v in res.items()}
    return source, system, m


def summarize_sets(recs):
    """Summary of the group sets of a set of incidents."""
    n1 = np.array([len(r["l1"]) for r in recs], float)
    n2 = np.array([sum(len(v["set"]) for v in r["l2"].values()) for r in recs], float)
    return {"mean level-1 groups": float(n1.mean()), "share with one level-1 group": float((n1 == 1).mean()),
            "mean level-2 groups": float(n2.mean())}


def check_marks_job(args):
    """Check the fitted mark model of one system against its training incidents."""
    system, m, recs = args
    rng = rng_for("marks", system)
    gen = [m.sample(rng) for _ in range(N_MARK_DRAWS)]
    real = summarize_sets(recs)
    sim = summarize_sets(gen)
    train_sets = {frozenset().union(*[v["set"] for v in r["l2"].values()]) for r in recs}
    new = float(np.mean([frozenset().union(*[v["set"] for v in g["l2"].values()]) not in train_sets for g in gen]))
    out = {"System": system, "Share of drawn group sets not seen in training": new}
    for k in real:
        out[f"Training {k}"] = real[k]
        out[f"Model {k}"] = sim[k]
    if m.has_d:
        d_real = np.array([r["D"] for r in recs], float)
        d_real = d_real[np.isfinite(d_real) & (d_real > 0)]
        out["Training median duration (s)"] = float(np.median(d_real))
        out["Model median duration (s)"] = float(np.median([g["D"] for g in gen]))
    return out


def pooled_for(raw, source_of, system):
    """Pooled parameters for one system from the other systems of the same source, or from all others."""
    same = [s for s in raw if s != system and source_of[s] == source_of[system]]
    pool = same if len(same) >= 3 else [s for s in raw if s != system]
    out = {}
    for key in set().union(*[raw[s].keys() for s in pool]):
        v = np.array([raw[s].get(key, np.nan) for s in pool], float)
        v = v[np.isfinite(v)]
        out[key] = float(np.median(v)) if len(v) else np.nan
    return out, ("same source" if len(same) >= 3 else "all systems")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    """Fit timing and marks of every system and save the models and tables."""
    os.makedirs(OUT, exist_ok=True)
    pkl = os.path.join(OUT, "stat_fit_models.pkl")
    if os.path.exists(pkl):
        raise FileExistsError(pkl)
    inc = pd.read_csv(os.path.join(DATA, "incidents.csv"), low_memory=False)
    grp = pd.read_csv(os.path.join(DATA, "incident_groups.csv"), low_memory=False)
    sy = pd.read_csv(os.path.join(DATA, "systems.csv"))
    grp["Delay (s)"] = grp["Delay (s)"].where(grp["Delay known"].astype(bool))
    inc = inc[inc["Default training set"].astype(bool)].copy()
    sy = sy[sy["Default training set"].astype(bool)].set_index("System")
    tr = inc[inc["Split"] == "train"]
    systems = inc[["Source", "System"]].drop_duplicates().sort_values(["Source", "System"])
    source_of = dict(zip(systems["System"], systems["Source"]))
    usable = inc.groupby("System")["Gaps usable"].apply(lambda s: bool(s.astype(bool).all())).to_dict()

    # --- timing ---------------------------------------------------------------
    timelines = {}
    for system, d in tr.groupby("System"):
        if not usable[system]:
            continue
        lo = float(sy.loc[system, "Obs start (s)"])
        S = float(sy.loc[system, "Split time (s)"]) - lo
        t = np.sort(d["Onset (s)"].to_numpy(float) - lo)
        timelines[system] = (t, S)
    jobs = [(source_of[s], s, t, S) for s, (t, S) in timelines.items() if len(t) >= MIN_OWN and S > 0]
    with Pool(WORKERS) as pool:
        own = pool.map(fit_timing_job, jobs, chunksize=1)
    own = pd.DataFrame(own).set_index("System")
    print("timing: own fits", len(own), flush=True)

    rows = []
    gap_med = {}
    for system in systems["System"]:
        src = source_of[system]
        if not usable[system]:
            continue
        t, S = timelines.get(system, (np.empty(0), 0.0))
        if len(t) >= 2 and S > 0:
            gap_med.setdefault(src, []).append(S / len(t))
    for system in systems["System"]:
        src = source_of[system]
        rec = {"Source": src, "System": system}
        if not usable[system]:
            rec.update({"Timing": "not computed: gaps not usable (incident order only)"})
            rows.append(rec)
            continue
        t, S = timelines.get(system, (np.empty(0), 0.0))
        rec.update({"Training incidents": len(t), "Training span (days)": S / DAY})
        if system in own.index:
            rec.update({c: own.loc[system, c] for c in SHAPE})
            rec["Shape parameters from"] = "own fit"
            rec["Local variation real"] = own.loc[system, "Local variation real"]
            rec["Local variation at chosen k"] = own.loc[system, "Local variation at chosen k"]
        else:
            same = own[own["Source"] == src]
            ref = same if len(same) else own
            rec.update({c: float(ref[c].median()) for c in SHAPE})
            rec["Shape parameters from"] = "median of the source" if len(same) else "median of all sources"
        if len(t) >= 2 and S > 0:
            rec["Mean gap (days)"] = S / len(t) / DAY
            rec["Mean gap from"] = "own training period"
        else:
            rec["Mean gap (days)"] = float(np.median(gap_med[src])) / DAY
            rec["Mean gap from"] = "median of the source (fewer than two training incidents)"
        rec["Timing"] = "fitted"
        rows.append(rec)
    timing = pd.DataFrame(rows)

    chk_jobs = []
    for _, r in timing[timing["Timing"] == "fitted"].iterrows():
        t, S = timelines.get(r["System"], (np.empty(0), 0.0))
        if len(t) >= MIN_OWN and S > 0:
            chk_jobs.append((r["System"], t, S, {c: float(r[c]) for c in SHAPE}))
    with Pool(WORKERS) as pool:
        chk = pool.map(check_timing_job, chk_jobs, chunksize=1)
    chk = pd.DataFrame(chk)
    real_cv = {s: gap_cv(timelines[s][0]) for s in chk["System"]}
    chk["Gap CV real"] = chk["System"].map(real_cv)
    timing = timing.merge(chk, on="System", how="left")
    write_csv(timing, "stat_fit_timing.csv")
    print("timing done", flush=True)

    # --- marks ----------------------------------------------------------------
    rng = rng_for("records")
    recs_by, issues_all = {}, {}
    grp_tr = grp[grp["Row"].isin(tr["Row"])]
    for src, d in tr.groupby("Source"):
        recs, issues = build_records(d, grp_tr[grp_tr["Source"] == src], rng)
        issues_all[src] = issues
        for r in recs:
            recs_by.setdefault(r["System"], []).append(r)
    scale_of = {}
    for src in systems["Source"].unique():
        src_recs = [r for s, rs in recs_by.items() if source_of[s] == src for r in rs]
        scale_of[src] = time_scale(src_recs) if src_recs else (1.0, "one second (no delays known)")
    jobs = [(source_of[s], s, rs, scale_of[source_of[s]][0]) for s, rs in recs_by.items()]
    # Source-level models for systems without training incidents.
    no_train = [s for s in systems["System"] if s not in recs_by]
    for src in sorted({source_of[s] for s in no_train}):
        rs = [r for s, x in recs_by.items() if source_of[s] == src for r in x]
        jobs.append((src, f"{src} (all training incidents)", rs, scale_of[src][0]))
    with Pool(WORKERS) as pool:
        fitted = pool.map(fit_marks_job, jobs, chunksize=1)
    models = {system: m for _, system, m in fitted}
    raw = {s: m.raw for s, m in models.items() if s in recs_by}
    pool_scope = {}
    for s, m in models.items():
        if s in recs_by:
            pooled, scope = pooled_for(raw, source_of, s)
        else:
            src = s.split(" (all")[0]
            same = [x for x in raw if source_of[x] == src]
            pooled = {}
            for key in set().union(*[raw[x].keys() for x in same]):
                v = np.array([raw[x].get(key, np.nan) for x in same], float)
                v = v[np.isfinite(v)]
                pooled[key] = float(np.median(v)) if len(v) else np.nan
            scope = "same source"
        m.apply_pool(pooled, mm.KAPPA)
        pool_scope[s] = scope
    print("marks: models", len(models), flush=True)

    all_recs = dict(recs_by)
    for src in sorted({source_of[s] for s in no_train}):
        all_recs[f"{src} (all training incidents)"] = [r for s, x in recs_by.items() if source_of[s] == src
                                                       for r in x]
    with Pool(WORKERS) as pool:
        mchk = pool.map(check_marks_job, [(s, models[s], all_recs[s]) for s in models], chunksize=4)
    mchk = pd.DataFrame(mchk).set_index("System")

    mrows = []
    for s, m in models.items():
        src = source_of.get(s, s.split(" (all")[0])
        rec = {"Source": src, "System": s, "Training incidents": len(all_recs[s]),
               "Level-1 groups in catalogue": len(m.units), "Level-2 groups in catalogue": len(m.cat),
               "Alpha level 1": m.alpha1, "Alpha level 2": m.alpha2, "Pooled towards": pool_scope[s],
               "Delay time scale (s)": m.scale, "Delay time scale from": scale_of[src][1]}
        for lv in ("l1", "l2"):
            nk = m.delay[lv]["n"]
            rec[f"Known delays {lv}"] = nk
            if nk:
                rec[f"Delay {lv} zero share"] = m.delay[lv]["p0"]
                rec[f"Delay {lv} log mean"] = m.delay[lv]["mu"]
                rec[f"Delay {lv} log sd"] = m.delay[lv]["sigma"]
            else:
                rec[f"Delay {lv}"] = "not computed: no known delay"
        if m.has_d:
            rec.update({"Duration law": m.d_family, "Duration log location": m.d_mu,
                        "Duration log sd": m.d_sigma})
        else:
            rec["Duration law"] = "not computed: no durations"
        rec.update(mchk.loc[s].to_dict())
        mrows.append(rec)
    marks = pd.DataFrame(mrows)
    write_csv(marks, "stat_fit_marks.csv")

    # --- coverage per source ----------------------------------------------------
    cov = []
    for src, d in systems.groupby("Source"):
        tm = timing[timing["Source"] == src]
        mk = marks[marks["Source"] == src]
        multi = tr[tr["Source"] == src]["Groups level 1"].gt(1).mean()
        cov.append({
            "Source": src, "Systems": len(d), "Training incidents": int((tr["Source"] == src).sum()),
            "Timing": ("not computed: gaps not usable" if (tm["Timing"] != "fitted").all()
                       else f"fitted; own shape fit for {int((tm['Shape parameters from'] == 'own fit').sum())} "
                            f"of {len(tm)} systems"),
            "Systems without training incidents": int(sum(1 for s in no_train if source_of[s] == src)),
            "Share of training incidents with more than one level-1 group": float(multi),
            "Level-1 delays known": int(mk["Known delays l1"].sum()),
            "Level-2 delays known": int(mk["Known delays l2"].sum()),
            "Durations": "fitted" if (mk["Duration law"].astype(str).str.startswith("not")).sum() == 0
            else "not computed: no durations",
            **{f"Records: {k}": v for k, v in issues_all.get(src, {}).items()},
        })
    write_csv(pd.DataFrame(cov), "stat_fit_coverage.csv")

    with open(pkl, "wb") as f:
        pickle.dump({"timing": timing, "marks": models, "source of system": source_of,
                     "no training incidents": no_train, "seed": SEED, "min own": MIN_OWN}, f)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(cov).to_string(index=False))


if __name__ == "__main__":
    main()
