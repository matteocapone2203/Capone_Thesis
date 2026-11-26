"""
Step 2, part c: incident content ("inside") calibrated with the first m real incidents.

For every system of inside_model.py and m in (5, 10, 20), the first m incidents
are the only target data besides the catalogue; the content of the remaining
incidents is simulated (true remaining count) and compared with the real
remaining incidents with the metrics of inside_model.py.

Variants:
- own fit on the remainder (upper reference);
- trivial (as in step 1);
- data only, seeded: parameters fitted on the first m incidents, Chinese
  restaurant process seeded with their component sets, group popularity from
  their group counts;
- a priori, draw (uncalibrated, as in step 1);
- a priori, draw, seeded: same donors, with the seeding above;
- calibrated, draw: donor weights by approximate Bayesian computation on the
  content summaries of the first m incidents (simulated on the target
  catalogue), seeding, and beta-binomial shrinkage of the donor shares (one
  group, ties, complete groups) towards the calibration counts.
Pools: spacecraft (TDRS-1 and the other ESA missions) for spacecraft targets,
all sectors (every other system) for all targets.

Usage: python -I calib_inside.py
Outputs are written to apriori_timing/calibrated/inside.
"""

import os
import sys
import zlib
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"apriori_timing")
sys.path.insert(0, HERE)
import inside_model as im  # noqa: E402

OUT = os.path.join(HERE, "calibrated", "inside")
M_LIST = (5, 10, 20)
MIN_REMAINING = 15
R_BANK = 40
ACCEPT_Q = 0.10
N_FIXED = 20
N_DRAW = 100
STRENGTH = 10.0
WORKERS = 4
SEED = 20261119
SUMM = ["single_group", "group_frac_mean", "comp_frac_mean", "single_comp", "novelty", "ties"]


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


def simulate_seeded(n, groups, par, rng, seed_incs):
    """Simulation of inside_model.simulate with the process seeded by earlier incidents."""
    names = list(groups)
    G = len(names)
    cg = {c: g for g in names for c in groups[g]}
    w = np.exp(par["s_g"] * rng.standard_normal(G)) if G > 1 else np.ones(1)
    w = w / w.sum()
    gu = Counter(cg[c] for i in seed_incs for c in i["comps"])
    w = w * G + np.array([gu.get(g, 0) for g in names], dtype=float)
    w = w / w.sum()
    sc = Counter(i["comps"] for i in seed_incs)
    sets, counts = list(sc.keys()), [float(v) for v in sc.values()]
    m0 = len(seed_incs)
    alpha = par["alpha"]
    incs = []
    for i in range(n):
        tot = m0 + i
        if sets and rng.random() < tot / (tot + alpha):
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
                    mm = min(len(members) - 1, max(1, int(round(f * len(members)))))
                    comps.extend(rng.choice(members, size=mm, replace=False))
            fg = chosen[rng.choice(len(chosen), p=w[chosen] / w[chosen].sum())]
            first = rng.choice(groups[names[fg]])
            first = first if first in comps else comps[0]
            sets.append(frozenset(comps))
            counts.append(1.0)
        multi = len(comps) > 1
        incs.append({"comps": frozenset(comps), "first_group": cg[first],
                     "ties": bool(rng.random() < par["p_tie"]) if multi else None,
                     "spread": float(rng.beta(par["a_s"], par["b_s"])) if multi else np.nan})
    return incs, cg


def summary_vector(incs, groups, cg):
    """Summary statistics of a set of incidents as a vector, in the order of SUMM."""
    s = im.metrics(incs, groups, cg)
    return np.array([s[q] for q in SUMM], dtype=float)


def shrink(par, cal, groups, cg):
    """Beta-binomial shrinkage of the donor shares towards the calibration counts."""
    par = dict(par)
    G = len(groups)
    size = {g: len(v) for g, v in groups.items()}
    if G > 1:
        ng = np.array([len(set(cg[c] for c in i["comps"])) for i in cal])
        par["q1"] = (par["q1"] * STRENGTH + np.sum(ng == 1)) / (STRENGTH + len(ng))
    ties = [i["ties"] for i in cal if i["ties"] is not None]
    if ties:
        par["p_tie"] = (par["p_tie"] * STRENGTH + np.sum(ties)) / (STRENGTH + len(ties))
    full, tot = 0, 0
    for i in cal:
        for g, k in Counter(cg[c] for c in i["comps"]).items():
            if size[g] > 1:
                tot += 1
                full += int(k == size[g])
    if tot:
        par["p_full"] = (par["p_full"] * STRENGTH + full) / (STRENGTH + tot)
    return par


def abc_weights(obs, bank, prior_w):
    """Approximate Bayesian computation weights of the pooled parameter sets given the observed summaries."""
    ok = np.isfinite(obs) & np.isfinite(bank).all(axis=(0, 1))
    if not ok.any():
        return prior_w.copy(), np.ones(len(prior_w))
    b = bank[:, :, ok]
    flat = b.reshape(-1, b.shape[2])
    scale = np.median(np.abs(flat - np.median(flat, axis=0)), axis=0) * 1.4826
    sd = flat.std(axis=0)
    scale = np.where(scale > 0, scale, np.where(sd > 0, sd, 1.0))
    dist = np.sqrt((((b - obs[ok][None, None, :]) / scale[None, None, :]) ** 2).sum(axis=2))
    eps = np.quantile(dist, ACCEPT_Q)
    acc = np.mean(dist <= eps, axis=1)
    w = prior_w * acc
    if w.sum() <= 0:
        w = prior_w.copy()
    return w / w.sum(), acc


def prior_weights(pool):
    """Prior weight of each pooled system, so that every source has the same total weight."""
    n_src = pool["source"].nunique()
    per = pool.groupby("source")["system"].transform("size").to_numpy()
    w = 1.0 / (n_src * per)
    return w / w.sum()


def evaluate(args):
    """Calibrate the incident content of one system with its first incidents and score the rest."""
    name, d, params = args
    rng = np.random.default_rng([SEED, zlib.crc32(name.encode("utf-8"))])
    groups, cg, incs_all = d["groups"], d["cg"], d["incs"]
    src = d["source"]
    N = len(incs_all)
    others = params[params["system"] != name].reset_index(drop=True)
    med = others[others["source"] != src].groupby("source")[im.PARAMS].median().median().to_dict()
    pools = {"all sectors": others}
    if src in im.SPACECRAFT:
        pools["spacecraft"] = others[others["source"].isin(im.SPACECRAFT)].reset_index(drop=True)
    rows, mets, wrows = [], [], []
    for m in M_LIST:
        if N - m < MIN_REMAINING:
            continue
        cal, rem = incs_all[:m], incs_all[m:]
        n_r = len(rem)
        real = im.metrics(rem, groups, cg)
        obs = summary_vector(cal, groups, cg)
        own = im.fit({"incs": rem, "groups": groups, "cg": cg})
        data_par = im.fit({"incs": cal, "groups": groups, "cg": cg})
        variants = [("own fit on the remainder", lambda: own, N_FIXED, "plain"),
                    ("trivial", lambda: med, N_FIXED, "trivial"),
                    ("data only, seeded", lambda: data_par, N_FIXED, "seeded")]
        for pname, pool in pools.items():
            if len(pool) == 0:
                continue
            pw = prior_weights(pool)
            bank = np.full((len(pool), R_BANK, len(SUMM)), np.nan)
            for i in range(len(pool)):
                par = pool.iloc[i].to_dict()
                for j in range(R_BANK):
                    si, scg = im.simulate(m, groups, par, rng, False)
                    bank[i, j] = summary_vector(si, groups, scg)
            w, acc = abc_weights(obs, bank, pw)
            for i in range(len(pool)):
                wrows.append({"system": name, "m": m, "pool": pname, "donor": pool.iloc[i]["system"],
                              "donor source": pool.iloc[i]["source"], "prior weight": pw[i],
                              "acceptance": acc[i], "posterior weight": w[i]})

            def make(prob, calibrate, pool=pool):
                """Parameter drawer from the weighted pool, optionally calibrated."""
                def draw():
                    """Draw one parameter set from the pool."""
                    par = pool.iloc[rng.choice(len(pool), p=prob)].to_dict()
                    return shrink(par, cal, groups, cg) if calibrate else par
                return draw
            variants.append((f"a priori, draw, {pname}", make(pw, False), N_DRAW, "plain"))
            variants.append((f"a priori, draw, seeded, {pname}", make(pw, False), N_DRAW, "seeded"))
            variants.append((f"calibrated, draw, {pname}", make(w, True), N_DRAW, "seeded"))
        for vname, get, nsim, mode in variants:
            for k in range(nsim):
                if mode == "seeded":
                    si, scg = simulate_seeded(n_r, groups, get(), rng, cal)
                else:
                    si, scg = im.simulate(n_r, groups, get(), rng, mode == "trivial")
                sm = im.metrics(si, groups, scg)
                rows.append({"system": name, "source": src, "m": m, "variant": vname, "sim": k,
                             **im.distances(sm, real)})
                mets.append({"system": name, "m": m, "variant": vname, "sim": k, **{q: sm[q] for q in im.METRICS}})
        mets.append({"system": name, "m": m, "variant": "real remainder", "sim": -1,
                     **{q: real[q] for q in im.METRICS}})
    return rows, mets, wrows


def main():
    """Fit every system, run the calibration for each target and write the tables."""
    data = im.load()
    prow = [{"system": s, "source": d["source"], "incidents": len(d["incs"]), **im.fit(d)} for s, d in data.items()]
    params = pd.DataFrame(prow)
    with Pool(WORKERS) as p:
        res = p.map(evaluate, [(s, d, params) for s, d in data.items()], chunksize=1)
    dist = pd.DataFrame([r for a in res for r in a[0]])
    mets = pd.DataFrame([r for a in res for r in a[1]])
    wts = pd.DataFrame([r for a in res for r in a[2]])
    write_csv(dist, "distances_per_simulation.csv")
    write_csv(mets, "metrics_per_simulation.csv")
    write_csv(wts, "donor_weights.csv")
    D = im.DIST
    med = dist.groupby(["system", "source", "m", "variant"])[D].median().reset_index()
    write_csv(med, "median_distance_per_target.csv")
    key = ["system", "m"]
    tr = med[med["variant"] == "trivial"][key + D].rename(columns={q: q + "_t" for q in D})
    ow = med[med["variant"] == "own fit on the remainder"][key + D].rename(columns={q: q + "_o" for q in D})
    rel = med.merge(tr, on=key).merge(ow, on=key)
    closed = []
    for q in D:
        den = rel[q + "_t"] - rel[q + "_o"]
        rel[q + "_closed"] = np.where(den > 0.01, (rel[q + "_t"] - rel[q]) / den, np.nan)
        closed.append(q + "_closed")
    rel["metrics with a margin"] = rel[closed].notna().sum(axis=1)
    rel["gap closed, median over metrics"] = rel[closed].median(axis=1)
    rel["mean distance"] = rel[D].mean(axis=1)
    out = rel[["system", "source", "m", "variant", "metrics with a margin", "gap closed, median over metrics",
               "mean distance"]]
    write_csv(out, "gap_closed_per_target.csv")
    real = mets[mets["variant"] == "real remainder"].set_index(key)
    cov = []
    for (s, m, v), g in mets[mets["sim"] >= 0].groupby(["system", "m", "variant"]):
        r = real.loc[(s, m)]
        row = {"system": s, "m": m, "variant": v}
        for q in im.METRICS:
            x = g[q].dropna()
            row[q] = (float(np.percentile(x, 5) <= r[q] <= np.percentile(x, 95))
                      if len(x) >= 10 and np.isfinite(r[q]) else np.nan)
        cov.append(row)
    cov = pd.DataFrame(cov)
    cov["coverage share"] = cov[im.METRICS].mean(axis=1)
    write_csv(cov, "coverage_per_target.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 1000)
    print(out.pivot_table(index=["system", "m"], columns="variant",
                          values="gap closed, median over metrics").round(2).to_string(), flush=True)
    print(cov.pivot_table(index=["system", "m"], columns="variant", values="coverage share").round(2).to_string(),
          flush=True)
    ws = wts.groupby(["system", "m", "pool", "donor source"])["posterior weight"].sum().reset_index()
    write_csv(ws, "donor_weight_by_source.csv")
    print(ws.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
