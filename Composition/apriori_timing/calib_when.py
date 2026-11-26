"""
Step 2, part b: onset shape ("when") calibrated with the first m real incidents.

For every timeline and m in (5, 10, 20), the first m incidents are the only
target data; the shape is judged on the remaining timeline (after the m-th
incident), given its true count, with the metrics of when_model2.py.

Calibration of the a priori draw:
- donor weights by approximate Bayesian computation: every donor parameter set
  (fitted on another system) is simulated many times; for each simulation the
  first m onsets give three dimensionless summaries (log coefficient of
  variation of the gaps, local variation, share of gaps under a tenth of the
  mean gap); simulations whose summaries fall within the closest 10 percent of
  the target's summaries are accepted, and the donor weight is the prior weight
  times its acceptance rate;
- durations: the donor's log duration mean (in units of the mean gap) is
  shrunk towards the observed calibration durations with a normal-normal
  update; the zero-duration share with a beta-binomial update.

Variants on the remaining timeline:
- own fit on the remainder (upper reference);
- trivial: Poisson, durations from the pooled median of other sources;
- data only, Poisson: Poisson, durations from the calibration incidents;
- data only, renewal: gamma renewal with k from the local variation of the
  calibration gaps (LV = 3 / (2k + 1)), durations from the calibration incidents;
- a priori draw (uncalibrated, as in step 1) and calibrated draw, for the
  spacecraft pool (spacecraft targets) and the all-sectors pool (all targets).

Usage: python -I calib_when.py
Outputs are written to apriori_timing/calibrated/when.
"""

import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"apriori_timing")
sys.path.insert(0, HERE)
import when_model as wm  # noqa: E402
import when_model2 as w2  # noqa: E402

OUT = os.path.join(HERE, "calibrated", "when")
M_LIST = (5, 10, 20)
MIN_REMAINING = 20
R_BANK = 40
ACCEPT_Q = 0.10
N_FIXED = 20
N_DRAW = 100
PRIOR_STRENGTH_P0 = 10.0
WORKERS = 4
SEED = 20261118
SPACE = w2.SPACECRAFT
PARCOLS = ["n", "kappa", "sigma", "rho", "k", "p0", "dur_mu", "dur_sd"]


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


def summaries(t):
    """Gap summaries of an onset sequence: dispersion, short-gap share and gap correlation."""
    g = np.diff(np.sort(t))
    if len(g) < 3 or g.mean() <= 0:
        return np.array([np.nan, np.nan, np.nan])
    cv = g.std() / g.mean()
    return np.array([np.log(max(cv, 1e-3)), w2.local_variation(t), float(np.mean(g < 0.1 * g.mean()))])


def donor_bank(params, rng):
    """Summaries of the first m onsets of R_BANK simulations per donor and m."""
    bank = {}
    for m in M_LIST:
        arr = np.full((len(params), R_BANK, 3), np.nan)
        for i, (_, r) in enumerate(params.iterrows()):
            par = r.to_dict()
            for j in range(R_BANK):
                n0 = max(4 * m, 40)
                for _ in range(5):
                    ts = w2.simulate(1.0, n0, par, rng, False)[0]
                    if len(ts) >= m:
                        break
                    n0 *= 2
                if len(ts) >= m:
                    arr[i, j] = summaries(ts[:m])
        bank[m] = arr
    return bank


def abc_weights(obs, arr, prior_w):
    """Approximate Bayesian computation weights of the pooled onset parameters given the observed summaries."""
    flat = arr.reshape(-1, 3)
    scale = np.nanmedian(np.abs(flat - np.nanmedian(flat, axis=0)), axis=0) * 1.4826
    scale = np.where(scale > 0, scale, 1.0)
    z = (arr - obs[None, None, :]) / scale[None, None, :]
    ok = np.isfinite(obs)
    dist = np.sqrt(np.nansum(z[:, :, ok] ** 2, axis=2))
    dist = np.where(np.isfinite(arr[:, :, 0]), dist, np.inf)
    eps = np.quantile(dist[np.isfinite(dist)], ACCEPT_Q)
    acc = np.mean(dist <= eps, axis=1)
    w = prior_w * acc
    if w.sum() <= 0:
        w = prior_w.copy()
    return w / w.sum(), acc


def prior_weights(pool):
    """Prior weight of each pooled system, so that every source has the same total weight."""
    n_src = pool["source"].nunique()
    per = pool.groupby("source")["system"].transform("size").to_numpy()
    return 1.0 / (n_src * per)


def shrink_durations(par, d_cal, tbar, pool, med):
    """Shrink the pooled duration parameters toward the durations observed in the first incidents."""
    par = dict(par)
    if d_cal is None:
        return par
    if not np.isfinite(par.get("dur_mu", np.nan)):
        par.update({q: med[q] for q in ("p0", "dur_mu", "dur_sd")})
    dd = d_cal[np.isfinite(d_cal)]
    if len(dd) == 0:
        return par
    p0d = par["p0"] if np.isfinite(par["p0"]) else 0.0
    par["p0"] = (p0d * PRIOR_STRENGTH_P0 + np.sum(dd <= 0)) / (PRIOR_STRENGTH_P0 + len(dd))
    pos = dd[dd > 0]
    if len(pos):
        x = np.log(pos / tbar)
        sd_pool = float(np.nanstd(pool["dur_mu"].to_numpy(dtype=float), ddof=1)) if pool["dur_mu"].notna().sum() > 1 else 1.0
        tau = max(sd_pool if np.isfinite(sd_pool) else 1.0, 0.1)
        sd = max(float(par["dur_sd"]) if np.isfinite(par["dur_sd"]) else 1.0, 0.1)
        prec = 1.0 / tau ** 2 + len(x) / sd ** 2
        par["dur_mu"] = (par["dur_mu"] / tau ** 2 + x.sum() / sd ** 2) / prec
    return par


def data_durations(d_cal, tbar, pooled_sd, pooled_p0, pooled_mu):
    """Duration parameters estimated from the first incidents only."""
    if d_cal is None:
        return {"p0": np.nan, "dur_mu": np.nan, "dur_sd": np.nan}
    dd = d_cal[np.isfinite(d_cal)]
    pos = dd[dd > 0]
    p0 = float(np.mean(dd <= 0)) if len(dd) else pooled_p0
    mu = float(np.mean(np.log(pos / tbar))) if len(pos) else pooled_mu
    return {"p0": p0, "dur_mu": mu, "dur_sd": pooled_sd}


def slow_only(par):
    """Keeps the slow background of a parameter set and removes clustering and regularity."""
    return dict(par, n=0.0, k=1.0)


def evaluate(args):
    """Calibrate the onset model of one system with its first incidents and score the rest."""
    name, tl, params, bank = args[:4]
    slow = len(args) > 4 and args[4]
    rng = np.random.default_rng([SEED, zlib.crc32(name.encode("utf-8"))])
    src = tl["source"]
    t_all, S, d_all = np.sort(tl["t"]), tl["S"], tl["d"]
    N = len(t_all)
    excl = {src, "ESA", "ESA anomalies"} if src.startswith("ESA") else {src}
    allpool_idx = np.where(~params["source"].isin(excl))[0]
    pools = {"all sectors": allpool_idx}
    if src in SPACE:
        pools["spacecraft"] = np.array([i for i in allpool_idx if params.iloc[i]["source"] in SPACE])
    others = params.iloc[allpool_idx]
    med = others.groupby("source")[PARCOLS].median().median().to_dict()
    rows, mets, wrows = [], [], []
    for m in M_LIST:
        if N - m < MIN_REMAINING:
            continue
        t0 = t_all[m - 1]
        t_r = t_all[m:] - t0
        S_r = S - t0
        N_r = len(t_r)
        d_r = d_all[m:] if d_all is not None else None
        d_cal = d_all[:m] if d_all is not None else None
        tbar = S_r / N_r
        real = w2.metrics(t_r, S_r, d_r)
        obs = summaries(t_all[:m])
        own = {**wm.fit_hawkes(t_r, S_r), **wm.fit_durations(d_r, S_r, N_r)}
        own["k"] = w2.calibrate_k({"t": t_r, "S": S_r}, own, rng)[0]
        triv = {"n": 0.0, "kappa": 1.0, "sigma": 0.0, "rho": 0.0, "k": 1.0,
                "p0": med["p0"], "dur_mu": med["dur_mu"], "dur_sd": med["dur_sd"]}
        dd = data_durations(d_cal, tbar, med["dur_sd"], med["p0"], med["dur_mu"])
        triv_data = dict(triv, **dd)
        lv_cal = obs[1]
        k_cal = float(np.clip((3.0 / lv_cal - 1.0) / 2.0, 0.25, 5.0)) if np.isfinite(lv_cal) and lv_cal > 0 else 1.0
        renewal = dict(triv_data, k=k_cal)
        variants = [("own fit on the remainder", lambda: own, N_FIXED), ("trivial", lambda: triv, N_FIXED),
                    ("data only, Poisson", lambda: triv_data, N_FIXED),
                    ("data only, renewal", lambda: renewal, N_FIXED)]
        for pname, idx in pools.items():
            if len(idx) == 0:
                continue
            pool = params.iloc[idx]
            pw = prior_weights(pool)
            pw = pw / pw.sum()
            w, acc = abc_weights(obs, bank[m][idx], pw)
            for i_loc, i in enumerate(idx):
                wrows.append({"system": name, "m": m, "pool": pname, "donor": params.iloc[i]["system"],
                              "donor source": params.iloc[i]["source"], "prior weight": pw[i_loc],
                              "acceptance": acc[i_loc], "posterior weight": w[i_loc]})

            def make(prob, calibrate, pool=pool, idx=idx):
                """Parameter drawer from the weighted pool, optionally calibrated."""
                def draw():
                    """Draw one parameter set from the pool."""
                    j = rng.choice(len(idx), p=prob)
                    par = pool.iloc[j].to_dict()
                    return shrink_durations(par, d_cal, tbar, pool, med) if calibrate else par
                return draw
            variants.append((f"a priori, draw, {pname}", make(pw, False), N_DRAW))
            variants.append((f"calibrated, draw, {pname}", make(w, True), N_DRAW))
            if slow:
                cal_draw = make(w, True)
                variants.append((f"calibrated, slow background only, {pname}",
                                 lambda f=cal_draw: slow_only(f()), N_DRAW))
        keep = ("N", "cv", "memory", "short", "fano10", "fano_slow", "dur_log_median", "share", "lv")
        for vname, get, nsim in variants:
            for j in range(nsim):
                ts, ds = w2.simulate(S_r, N_r, get(), rng, d_r is not None)
                sm = w2.metrics(ts, S_r, ds)
                rows.append({"system": name, "source": src, "m": m, "variant": vname, "sim": j,
                             **w2.distances(sm, real)})
                mets.append({"system": name, "source": src, "m": m, "variant": vname, "sim": j,
                             **{q: sm.get(q, np.nan) for q in keep}})
        mets.append({"system": name, "source": src, "m": m, "variant": "real remainder", "sim": -1,
                     **{q: real.get(q, np.nan) for q in keep}})
        mets.append({"system": name, "source": src, "m": m, "variant": "calibration summaries", "sim": -1,
                     "cv": float(np.exp(obs[0])) if np.isfinite(obs[0]) else np.nan, "lv": obs[1], "short": obs[2],
                     "N": m})
    return rows, mets, wrows


def main(slow=False):
    """Run the onset calibration on every timeline and write the tables."""
    tls = w2.load_timelines()
    params = pd.read_csv(os.path.join(HERE, "when_v2", "fitted_parameters.csv"))
    params = params[params["system"].isin(list(tls))].reset_index(drop=True)
    rng = np.random.default_rng([SEED, 7])
    bank = donor_bank(params, rng)
    print("donor bank done", flush=True)
    with Pool(WORKERS) as p:
        res = p.map(evaluate, [(n, tl, params, bank, slow) for n, tl in tls.items()], chunksize=1)
    dist = pd.DataFrame([r for a in res for r in a[0]])
    mets = pd.DataFrame([r for a in res for r in a[1]])
    wts = pd.DataFrame([r for a in res for r in a[2]])
    write_csv(dist, "distances_per_simulation.csv")
    write_csv(mets, "metrics_per_simulation.csv")
    write_csv(wts, "donor_weights.csv")
    ALL = list(w2.ALL)
    med = dist.groupby(["system", "source", "m", "variant"])[ALL].median().reset_index()
    write_csv(med, "median_distance_per_target.csv")
    key = ["system", "m"]
    tr = med[med["variant"] == "trivial"][key + ALL].rename(columns={q: q + "_t" for q in ALL})
    ow = med[med["variant"] == "own fit on the remainder"][key + ALL].rename(columns={q: q + "_o" for q in ALL})
    rel = med.merge(tr, on=key).merge(ow, on=key)
    for q in ALL:
        rel[q + "_ratio"] = rel[q] / rel[q + "_t"].replace(0, np.nan)
        den = rel[q + "_t"] - rel[q + "_o"]
        rel[q + "_closed"] = np.where(den > 0.01 * rel[q + "_t"].abs(), (rel[q + "_t"] - rel[q]) / den, np.nan)
    rel["mean ratio to trivial"] = rel[[q + "_ratio" for q in ALL]].mean(axis=1)
    rel["gap closed, median over metrics"] = rel[[q + "_closed" for q in ALL]].median(axis=1)
    out = rel[["system", "source", "m", "variant", "mean ratio to trivial", "gap closed, median over metrics"]
              + [q + "_ratio" for q in ALL]]
    write_csv(out, "ratio_to_trivial_per_target.csv")
    summ = out.groupby(["source", "m", "variant"])[["mean ratio to trivial", "gap closed, median over metrics"]]\
        .median().reset_index()
    write_csv(summ, "ratio_to_trivial_by_source.csv")
    real = mets[mets["variant"] == "real remainder"].set_index(key)
    sims = mets[mets["sim"] >= 0]
    cov = []
    cm = ("cv", "memory", "short", "fano10", "fano_slow", "dur_log_median", "share", "lv")
    for (s, m, v), g in sims.groupby(["system", "m", "variant"]):
        r = real.loc[(s, m)]
        row = {"system": s, "source": r["source"], "m": m, "variant": v}
        for q in cm:
            x = g[q].dropna()
            row[q] = float(np.percentile(x, 5) <= r[q] <= np.percentile(x, 95)) if len(x) >= 10 and np.isfinite(r[q]) else np.nan
        cov.append(row)
    cov = pd.DataFrame(cov)
    cov["coverage share"] = cov[list(cm)].mean(axis=1)
    write_csv(cov, "coverage_per_target.csv")
    cs = cov.groupby(["source", "m", "variant"])["coverage share"].mean().reset_index()
    write_csv(cs, "coverage_by_source.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 1000)
    print(summ.merge(cs, on=["source", "m", "variant"]).to_string(), flush=True)
    esa = out[out["source"].str.startswith("ESA")]
    print(esa.pivot_table(index=["system", "m"], columns="variant", values="mean ratio to trivial").to_string(), flush=True)
    ws = wts.groupby(["system", "m", "pool", "donor source"])["posterior weight"].sum().reset_index()
    write_csv(ws, "donor_weight_by_source.csv")
    print(ws[ws["system"].str.startswith("ESA")].to_string(), flush=True)


if __name__ == "__main__":
    main()
