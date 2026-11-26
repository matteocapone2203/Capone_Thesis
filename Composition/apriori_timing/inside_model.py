"""
A priori model of the content of an incident ("inside"): how many components,
which groups, whether earlier sets repeat, which group starts, ties at onset,
spread of the onsets inside the incident. Leave one source out.

The only input taken from the target is its catalogue (components and their
groups), which is known before launch for a new mission. All parameters are
dimensionless:
- q1: share of incidents confined to one group;
- a_g, b_g: Beta law of (k - 1) / (G - 1) for incidents spanning k > 1 of G groups;
- s_g: spread of the lognormal group popularity;
- alpha: concentration of a Chinese restaurant process for exact repetition of
  earlier component sets;
- p_full: share of touched groups (size above one) that are touched completely;
- a_f, b_f: Beta law of the touched fraction of a group when not complete;
- p_tie: share of multi-component incidents with two or more components at the
  first onset;
- a_s, b_s: Beta law of (last onset - first onset) / duration.

Variants compared on every target system: own fit (upper reference), trivial
(pooled component fraction, components uniform at random, no groups, no
repetition; lower reference), a priori median of the other sources, a priori
draw (one other system per simulation, sources equally likely), from all
sectors, spacecraft only, other sectors only.

Usage: python -I inside_model.py
Outputs are written to apriori_timing/inside.
"""

import os
import zlib
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"apriori_timing")
OUT = os.path.join(ROOT, "inside")
SYSTEMS = ["ESA mission 1", "ESA mission 2", "ESA mission 3", "CATS", "ALFA", "RflyMAD", "BGL",
           "Kelmarsh site", "Hill of Towie site", "TDRS-1 upsets"]
SPACECRAFT = ("ESA", "NOAA TDRS-1 upsets")
N_OWN, N_TRIVIAL, N_MEDIAN, N_DRAW = 20, 20, 20, 100
WORKERS = 4
SEED = 20261118
PARAMS = ["q1", "a_g", "b_g", "s_g", "alpha", "p_full", "a_f", "b_f", "p_tie", "a_s", "b_s", "frac_median"]
METRICS = ["comp_frac_mean", "comp_frac_median", "single_comp", "single_group", "group_frac_mean", "novelty",
           "gini_groups", "gini_components", "top_first_group", "ties", "spread_median", "full_group"]


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load():
    """Load incidents, component groups and categories of every system."""
    ev = pd.read_csv(os.path.join(ROOT, "events", "events.csv"), low_memory=False)
    co = pd.read_csv(os.path.join(ROOT, "events", "components.csv"), low_memory=False)
    ca = pd.read_csv(os.path.join(ROOT, "events", "catalogue.csv"))
    data = {}
    for s in SYSTEMS:
        e = ev[ev["System"] == s].sort_values("Onset (s)")
        c = co[co["System"] == s]
        cat = ca[ca["System"] == s][["Component", "Group"]]
        seen = c[["Component", "Group"]].drop_duplicates("Component")
        cat = pd.concat([cat, seen[~seen["Component"].isin(cat["Component"])]]).drop_duplicates("Component")
        groups = {g: list(x["Component"]) for g, x in cat.groupby("Group")}
        incs = []
        cg = dict(zip(cat["Component"], cat["Group"]))
        by = {k: x for k, x in c.groupby("Incident")}
        for _, r in e.iterrows():
            x = by.get(r["Incident"])
            if x is None or len(x) == 0:
                continue
            lag = x["Lag (s)"].to_numpy(dtype=float)
            lag = lag - np.nanmin(lag)
            comps = list(x["Component"])
            first = comps[int(np.nanargmin(lag))]
            incs.append({"comps": frozenset(comps), "first_group": cg[first],
                         "ties": int(np.sum(lag == 0)) >= 2 if len(comps) > 1 else None,
                         "spread": (float(np.nanmax(lag)) / r["Duration (s)"]
                                    if len(comps) > 1 and r["Duration (s)"] > 0 else np.nan)})
        data[s] = {"source": e["Source"].iloc[0], "groups": groups, "cg": cg, "incs": incs}
    return data


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def gini(x):
    """Gini coefficient of a set of nonnegative values."""
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0 or len(x) < 2:
        return np.nan
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def metrics(incs, groups, cg):
    """Content metrics of a set of incidents: sizes, group spread and reuse of components."""
    K = sum(len(v) for v in groups.values())
    G = len(groups)
    size = {g: len(v) for g, v in groups.items()}
    nc = np.array([len(i["comps"]) for i in incs], dtype=float)
    gsets = [set(cg[c] for c in i["comps"]) for i in incs]
    ng = np.array([len(x) for x in gsets], dtype=float)
    seen, new = set(), 0
    for i in incs:
        if i["comps"] not in seen:
            new += 1
            seen.add(i["comps"])
    gu = pd.Series([g for x in gsets for g in x]).value_counts().reindex(list(groups), fill_value=0)
    cu = pd.Series([c for i in incs for c in i["comps"]]).value_counts().reindex(list(cg), fill_value=0)
    fg = pd.Series([i["first_group"] for i in incs]).value_counts()
    ties = [i["ties"] for i in incs if i["ties"] is not None]
    spread = np.array([i["spread"] for i in incs], dtype=float)
    full, tot = 0, 0
    for i in incs:
        for g, m in Counter(cg[c] for c in i["comps"]).items():
            if size[g] > 1:
                tot += 1
                full += int(m == size[g])
    out = {"N": len(incs), "K": K, "G": G,
           "comp_frac_mean": float(np.mean(nc / K)), "comp_frac_median": float(np.median(nc / K)),
           "single_comp": float(np.mean(nc == 1)),
           "single_group": float(np.mean(ng == 1)) if G > 1 else np.nan,
           "group_frac_mean": float(np.mean((ng - 1) / (G - 1))) if G > 1 else np.nan,
           "novelty": new / len(incs),
           "gini_groups": gini(gu.to_numpy()) if G > 1 else np.nan,
           "gini_components": gini(cu.to_numpy()),
           "top_first_group": float(fg.iloc[0] / len(incs)) if G > 1 else np.nan,
           "ties": float(np.mean(ties)) if ties else np.nan,
           "spread_median": float(np.nanmedian(spread)) if np.isfinite(spread).any() else np.nan,
           "full_group": full / tot if tot else np.nan,
           "comp_frac_dist": nc / K, "group_frac_dist": (ng - 1) / (G - 1) if G > 1 else None}
    return out


def distances(sim, real):
    """Absolute differences of the content metrics and Wasserstein distances of their distributions."""
    out = {m: abs(sim[m] - real[m]) if np.isfinite(sim[m]) and np.isfinite(real[m]) else np.nan for m in METRICS}
    out["w1_comp_frac"] = stats.wasserstein_distance(sim["comp_frac_dist"], real["comp_frac_dist"])
    out["w1_group_frac"] = (stats.wasserstein_distance(sim["group_frac_dist"], real["group_frac_dist"])
                            if real["group_frac_dist"] is not None else np.nan)
    return out


DIST = METRICS + ["w1_comp_frac", "w1_group_frac"]


# --------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------

def beta_mom(x, default=(1.0, 1.0)):
    """Beta parameters by the method of moments, with a fallback when too few values exist."""
    x = np.clip(np.asarray(x, dtype=float), 1e-3, 1 - 1e-3)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return default
    m, v = x.mean(), x.var(ddof=1)
    if v <= 0 or v >= m * (1 - m):
        return default
    c = m * (1 - m) / v - 1
    return (float(m * c), float((1 - m) * c))


def crp_alpha(n, distinct):
    """Concentration of a Chinese restaurant process that gives the observed number of distinct items."""
    if distinct >= n:
        return 1e6
    lo, hi = 1e-4, 1e6
    for _ in range(200):
        a = np.sqrt(lo * hi)
        e = a * np.sum(1.0 / (a + np.arange(n)))
        if e < distinct:
            lo = a
        else:
            hi = a
    return float(np.sqrt(lo * hi))


def fit(d):
    """Fit the content parameters of one system."""
    incs, groups, cg = d["incs"], d["groups"], d["cg"]
    G = len(groups)
    size = {g: len(v) for g, v in groups.items()}
    gsets = [set(cg[c] for c in i["comps"]) for i in incs]
    ng = np.array([len(x) for x in gsets], dtype=float)
    p = {"q1": float(np.mean(ng == 1)) if G > 1 else 1.0}
    multi = ng[ng > 1]
    p["a_g"], p["b_g"] = beta_mom((multi - 1) / (G - 1)) if G > 2 else (1.0, 1.0)
    gu = pd.Series([g for x in gsets for g in x]).value_counts().reindex(list(groups), fill_value=0)
    lw = np.log(gu.to_numpy() + 0.5)
    p["s_g"] = float(np.sqrt(max(0.0, lw.var(ddof=1) - np.mean(1.0 / (gu.to_numpy() + 0.5))))) if G > 2 else 0.0
    p["alpha"] = crp_alpha(len(incs), len(set(i["comps"] for i in incs)))
    full, tot, frac = 0, 0, []
    for i in incs:
        for g, m in Counter(cg[c] for c in i["comps"]).items():
            if size[g] > 1:
                tot += 1
                if m == size[g]:
                    full += 1
                else:
                    frac.append(m / size[g])
    p["p_full"] = full / tot if tot else 0.5
    p["a_f"], p["b_f"] = beta_mom(frac)
    ties = [i["ties"] for i in incs if i["ties"] is not None]
    p["p_tie"] = float(np.mean(ties)) if ties else 0.0
    sp = np.array([i["spread"] for i in incs], dtype=float)
    p["a_s"], p["b_s"] = beta_mom(sp[np.isfinite(sp)])
    K = sum(size.values())
    p["frac_median"] = float(np.median([len(i["comps"]) / K for i in incs]))
    return p


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------

def simulate(n, groups, par, rng, trivial=False):
    """Simulate the content of n incidents with the given parameters."""
    names = list(groups)
    G = len(names)
    comps_all = [c for g in names for c in groups[g]]
    cg = {c: g for g in names for c in groups[g]}
    K = len(comps_all)
    w = np.exp(par["s_g"] * rng.standard_normal(G)) if G > 1 else np.ones(1)
    w = w / w.sum()
    incs, sets, counts = [], [], []
    alpha = par["alpha"]
    for i in range(n):
        if trivial:
            m = max(1, int(round(par["frac_median"] * K)))
            comps = list(rng.choice(comps_all, size=min(m, K), replace=False))
            first = comps[0]
        elif sets and rng.random() < i / (i + alpha):
            j = rng.choice(len(sets), p=np.array(counts) / np.sum(counts))
            counts[j] += 1
            comps = list(sets[j])
            gw = np.array([w[names.index(cg[c])] for c in comps])
            first = comps[rng.choice(len(comps), p=gw / gw.sum())]
        else:
            if G == 1 or rng.random() < par["q1"]:
                k = 1
            else:
                k = 1 + max(1, int(round(rng.beta(par["a_g"], par["b_g"]) * (G - 1))))
            k = min(k, G)
            chosen = list(rng.choice(G, size=k, replace=False, p=w))
            comps = []
            for gi in chosen:
                members = groups[names[gi]]
                if len(members) == 1 or rng.random() < par["p_full"]:
                    comps.extend(members)
                else:
                    f = rng.beta(par["a_f"], par["b_f"])
                    m = min(len(members) - 1, max(1, int(round(f * len(members)))))
                    comps.extend(rng.choice(members, size=m, replace=False))
            fg = chosen[rng.choice(len(chosen), p=w[chosen] / w[chosen].sum())]
            first = rng.choice(groups[names[fg]])
            first = first if first in comps else comps[0]
            sets.append(frozenset(comps))
            counts.append(1)
        multi = len(comps) > 1
        incs.append({"comps": frozenset(comps), "first_group": cg[first],
                     "ties": bool(rng.random() < par["p_tie"]) if multi else None,
                     "spread": float(rng.beta(par["a_s"], par["b_s"])) if multi else np.nan})
    return incs, cg


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def evaluate(args):
    """Leave one source out: predict the content of one system from the others and score it."""
    name, d, params = args
    rng = np.random.default_rng([SEED, zlib.crc32(name.encode("utf-8"))])
    real = metrics(d["incs"], d["groups"], d["cg"])
    n = len(d["incs"])
    src = d["source"]
    own = params[params["system"] == name].iloc[0].to_dict()
    others = params[params["source"] != src]
    med = others.groupby("source")[PARAMS].median().median().to_dict()
    triv = dict(med)
    variants = [("own fit", lambda: own, N_OWN, False), ("trivial", lambda: triv, N_TRIVIAL, True),
                ("a priori, median", lambda: med, N_MEDIAN, False)]

    def drawer(pool):
        """Parameter drawer that first picks a source at random."""
        srcs = sorted(pool["source"].unique())

        def draw():
            """Draw one parameter set from a random source."""
            s = srcs[rng.integers(len(srcs))]
            rows = pool[pool["source"] == s]
            return rows.iloc[rng.integers(len(rows))].to_dict()
        return draw

    variants.append(("a priori, draw, all sectors", drawer(others), N_DRAW, False))
    sp = others[others["source"].isin(SPACECRAFT)]
    if len(sp):
        variants.append(("a priori, draw, spacecraft", drawer(sp), N_DRAW, False))
    ns = others[~others["source"].isin(SPACECRAFT)]
    if len(ns):
        variants.append(("a priori, draw, other sectors", drawer(ns), N_DRAW, False))
    same = params[(params["source"] == src) & (params["system"] != name)]
    if len(same):
        variants.append(("same source, other units", drawer(same), N_DRAW, False))
        sp2 = pd.concat([sp, same])
        variants.append(("spacecraft including same source", drawer(sp2), N_DRAW, False))
    rows, mets = [], []
    for vname, get, nsim, trivial in variants:
        for k in range(nsim):
            incs, cg = simulate(n, d["groups"], get(), rng, trivial)
            sm = metrics(incs, d["groups"], cg)
            rows.append({"system": name, "source": src, "variant": vname, "sim": k, **distances(sm, real)})
            mets.append({"system": name, "variant": vname, "sim": k, **{m: sm[m] for m in METRICS}})
    return rows, mets, {"system": name, "source": src, **{m: real[m] for m in ["N", "K", "G"] + METRICS}}


def main():
    """Fit every system, run the leave-one-source-out evaluation and write the tables."""
    data = load()
    prow = []
    for s, d in data.items():
        prow.append({"system": s, "source": d["source"], "incidents": len(d["incs"]), **fit(d)})
    params = pd.DataFrame(prow)
    write_csv(params, "fitted_parameters.csv")
    pd.set_option("display.width", 250)
    print(params.to_string(), flush=True)
    with Pool(WORKERS) as pool:
        res = pool.map(evaluate, [(s, d, params) for s, d in data.items()], chunksize=1)
    dist = pd.DataFrame([r for a in res for r in a[0]])
    mets = pd.DataFrame([r for a in res for r in a[1]])
    real = pd.DataFrame([a[2] for a in res])
    write_csv(dist, "distances_per_simulation.csv")
    write_csv(mets, "metrics_per_simulation.csv")
    write_csv(real, "real_metrics.csv")
    print(real.to_string(), flush=True)
    med = dist.groupby(["system", "source", "variant"])[DIST].median().reset_index()
    write_csv(med, "median_distance_per_target.csv")
    tr = med[med["variant"] == "trivial"].set_index("system")[DIST]
    ow = med[med["variant"] == "own fit"].set_index("system")[DIST]
    out = []
    for _, r in med.iterrows():
        t, o = tr.loc[r["system"]], ow.loc[r["system"]]
        row = {"system": r["system"], "variant": r["variant"]}
        closed = []
        for m in DIST:
            den = t[m] - o[m]
            if np.isfinite(den) and den > 0.01:
                closed.append((t[m] - r[m]) / den)
        row["metrics with a margin"] = len(closed)
        row["gap closed, median over metrics"] = float(np.median(closed)) if closed else np.nan
        row["mean distance"] = float(np.nanmean([r[m] for m in DIST]))
        out.append(row)
    gc = pd.DataFrame(out)
    write_csv(gc, "gap_closed_per_target.csv")
    print(gc.pivot(index="system", columns="variant", values="gap closed, median over metrics").to_string(), flush=True)
    print(gc.pivot(index="system", columns="variant", values="mean distance").to_string(), flush=True)
    cov = []
    for (s, v), g in mets.groupby(["system", "variant"]):
        r = real[real["system"] == s].iloc[0]
        row = {"system": s, "variant": v}
        for m in METRICS:
            x = g[m].dropna()
            row[m] = float(np.percentile(x, 5) <= r[m] <= np.percentile(x, 95)) if len(x) >= 10 and np.isfinite(r[m]) else np.nan
        cov.append(row)
    cov = pd.DataFrame(cov)
    cov["coverage share"] = cov[METRICS].mean(axis=1)
    write_csv(cov, "coverage_per_target.csv")
    print(cov.pivot(index="system", columns="variant", values="coverage share").to_string(), flush=True)


if __name__ == "__main__":
    main()
