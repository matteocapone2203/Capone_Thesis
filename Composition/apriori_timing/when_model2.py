"""
Second version of the a priori onset model, with a regularity parameter.

Differences from when_model.py:
- the background is a gamma renewal process in operational time with shape k
  (k below 1 bursty, k = 1 Poisson, k above 1 regular), mapped to real time
  through the piecewise-constant background intensity; k is dimensionless;
- k is calibrated by simulation, matching the local variation of the gaps
  (Shinomoto), which does not depend on slow rate changes;
- the local variation is added to the metrics;
- ESA timelines are evaluated twice: all incidents, and anomalies only
  (rare events are commanded operations, not faults).

Usage: python -I when_model2.py
Outputs are written to apriori_timing/when_v2.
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

OUT = os.path.join(HERE, "when_v2")
K_GRID = np.array([0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 5.0])
N_CAL = 8
SPACECRAFT = wm.SPACECRAFT + ("ESA anomalies",)


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


def local_variation(t):
    """Local variation of the gaps, a regularity measure equal to one for a Poisson process."""
    g = np.diff(np.sort(t))
    if len(g) < 3:
        return np.nan
    s = g[:-1] + g[1:]
    ok = s > 0
    return float(3.0 * np.mean(((g[:-1][ok] - g[1:][ok]) / s[ok]) ** 2))


def metrics(t, S, d=None):
    """Timing metrics of the first version plus the local variation."""
    out = wm.metrics(t, S, d)
    out["lv"] = local_variation(t) if len(t) >= 5 else np.nan
    return out


ABS = wm.ABS_METRICS + ("lv",)
ALL = wm.LOG_METRICS + ABS + ("ks",)


def distances(sim, real):
    """Distances of the first version plus the local variation."""
    out = wm.distances(sim, real)
    a, b = sim.get("lv", np.nan), real.get("lv", np.nan)
    out["lv"] = abs(a - b) if np.isfinite(a) and np.isfinite(b) else np.nan
    return out


def load_timelines():
    """Timelines of the first version with the incident durations attached."""
    tls = wm.load_timelines()
    ev = pd.read_csv(os.path.join(HERE, "events", "events.csv"), low_memory=False)
    sy = pd.read_csv(os.path.join(HERE, "events", "systems.csv")).set_index("System")
    for s, g in ev[(ev["Source"] == "ESA") & (ev["Category"] == "Anomaly")].groupby("System"):
        lo, hi = float(sy.loc[s, "Obs start (s)"]), float(sy.loc[s, "Obs end (s)"])
        g = g.sort_values("Onset (s)")
        if len(g) < wm.MIN_INCIDENTS:
            continue
        d = g["Duration (s)"].to_numpy(dtype=float)
        tls[s + ", anomalies"] = {"source": "ESA anomalies", "sector": "spacecraft",
                                  "t": g["Onset (s)"].to_numpy(dtype=float) - lo, "S": hi - lo,
                                  "d": np.where(np.isfinite(d), np.maximum(d, 0.0), np.nan)}
    return tls


def simulate(S, n_target, par, rng, with_durations):
    """Simulate onsets with a gamma renewal of shape k in place of the exponential gaps."""
    n = float(np.clip(par["n"], 0.0, 0.95))
    kappa, sigma, rho = float(par["kappa"]), float(par["sigma"]), float(par["rho"])
    k = float(par.get("k", 1.0))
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
    m = int(total * 1.3 + 10 * np.sqrt(total) + 10)
    u = np.cumsum(rng.gamma(k, 1.0 / k, m)) - rng.uniform(0, 1)  # stationary start
    while u[-1] < total:
        u = np.r_[u, u[-1] + np.cumsum(rng.gamma(k, 1.0 / k, m))]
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
    t = np.sort(np.concatenate(events))
    d = None
    if with_durations and np.isfinite(par.get("dur_mu", np.nan)):
        p0 = par["p0"] if np.isfinite(par["p0"]) else 0.0
        zero = rng.random(len(t)) < p0
        d = np.where(zero, 0.0, np.exp(par["dur_mu"] + par["dur_sd"] * rng.standard_normal(len(t))) * tbar)
    return t, d


def calibrate_k(tl, par, rng):
    """Choose the regularity shape k that matches the local variation of one timeline."""
    target = local_variation(tl["t"])
    N = len(tl["t"])
    lv = []
    for k in K_GRID:
        p = dict(par, k=k)
        lv.append(np.mean([local_variation(simulate(tl["S"], N, p, rng, False)[0]) for _ in range(N_CAL)]))
    lv = np.array(lv)
    i = int(np.argmin(np.abs(lv - target)))
    return float(K_GRID[i]), target, float(lv[i])


def evaluate_target(args):
    """Leave one source out with the regularity parameter, for one target system."""
    name, tl, params, rates = args
    rng = np.random.default_rng([wm.SEED, zlib.crc32(name.encode("utf-8"))])
    S, t, d = tl["S"], tl["t"], tl["d"]
    N = len(t)
    real = metrics(t, S, d)
    src = tl["source"]
    excl = {src, "ESA", "ESA anomalies"} if src.startswith("ESA") else {src}
    own = params[params["system"] == name].iloc[0].to_dict()
    others = params[~params["source"].isin(excl)]
    other_sources = sorted(others["source"].unique())
    space = [s for s in other_sources if s in SPACECRAFT]
    nonspace = [s for s in other_sources if s not in SPACECRAFT]
    cols = ["n", "kappa", "sigma", "rho", "k", "p0", "dur_mu", "dur_sd"]
    med = others.groupby("source")[cols].median().median().to_dict()
    triv = {"n": 0.0, "kappa": 1.0, "sigma": 0.0, "rho": 0.0, "k": 1.0,
            "p0": med["p0"], "dur_mu": med["dur_mu"], "dur_sd": med["dur_sd"]}
    own_poisson = dict(own, k=1.0)

    def drawer(sources, pool):
        """Parameter drawer that first picks a source at random."""
        def draw():
            """Draw one parameter set from a random source."""
            s = sources[rng.integers(len(sources))]
            rows = pool[pool["source"] == s]
            return rows.iloc[rng.integers(len(rows))].to_dict()
        return draw

    variants = [("own fit", lambda: own, wm.N_OWN), ("own fit, Poisson background", lambda: own_poisson, wm.N_OWN),
                ("trivial", lambda: triv, wm.N_TRIVIAL), ("a priori, median", lambda: med, wm.N_OWN),
                ("a priori, draw, all sectors", drawer(other_sources, others), wm.N_DRAW)]
    if space:
        variants.append(("a priori, draw, spacecraft", drawer(space, others), wm.N_DRAW))
    if nonspace:
        variants.append(("a priori, draw, other sectors", drawer(nonspace, others), wm.N_DRAW))
    same = params[(params["source"] == src) & (params["system"] != name)]
    if len(same):
        variants.append(("same source, other units", drawer([src], same), wm.N_DRAW))
    rows, mets = [], []
    keep = ("N", "cv", "memory", "short", "fano10", "fano_slow", "dur_log_median", "share", "lv")
    for vname, get, nsim in variants:
        for j in range(nsim):
            ts, ds = simulate(S, N, get(), rng, d is not None)
            sm = metrics(ts, S, ds)
            rows.append({"system": name, "source": src, "variant": vname, "sim": j, **distances(sm, real)})
            mets.append({"system": name, "variant": vname, "sim": j, **{m: sm.get(m, np.nan) for m in keep}})
    return rows, mets, {"system": name, "source": src, **{m: real.get(m, np.nan) for m in keep}}


def calibrate_job(args):
    """Calibrate the regularity shape of one timeline in a worker process."""
    name, tl, par = args
    rng = np.random.default_rng([wm.SEED + 1, zlib.crc32(name.encode("utf-8"))])
    return name, calibrate_k(tl, par, rng)


def main():
    """Fit every timeline, calibrate the regularity, run the evaluation and write the tables."""
    tls = load_timelines()
    prow = []
    for name, tl in tls.items():
        N = len(tl["t"])
        prow.append({"system": name, "source": tl["source"], "sector": tl["sector"], "N": N,
                     "span_days": tl["S"] / 86400.0, "rate_per_day": N / (tl["S"] / 86400.0),
                     **wm.fit_hawkes(tl["t"], tl["S"]), **wm.fit_durations(tl["d"], tl["S"], N)})
    params = pd.DataFrame(prow)
    with Pool(wm.WORKERS) as pool:
        cal = pool.map(calibrate_job, [(r["system"], tls[r["system"]], r.to_dict()) for _, r in params.iterrows()],
                       chunksize=1)
    cal = {n: c for n, c in cal}
    params["k"] = [cal[s][0] for s in params["system"]]
    params["lv_real"] = [cal[s][1] for s in params["system"]]
    params["lv_fitted"] = [cal[s][2] for s in params["system"]]
    write_csv(params, "fitted_parameters.csv")
    pd.set_option("display.width", 250)
    print(params.groupby("source")[["N", "n", "kappa", "sigma", "rho", "k", "lv_real", "lv_fitted"]].median().to_string(),
          flush=True)
    print(params[params["source"].str.startswith("ESA")][["system", "N", "n", "kappa", "sigma", "rho", "k", "lv_real",
                                                          "lv_fitted"]].to_string(), flush=True)
    with Pool(wm.WORKERS) as pool:
        res = pool.map(evaluate_target, [(n, tl, params, None) for n, tl in tls.items()], chunksize=1)
    dist = pd.DataFrame([r for a in res for r in a[0]])
    mets = pd.DataFrame([r for a in res for r in a[1]])
    real = pd.DataFrame([a[2] for a in res])
    write_csv(dist, "distances_per_simulation.csv")
    write_csv(mets, "metrics_per_simulation.csv")
    write_csv(real, "real_metrics.csv")
    med = dist.groupby(["system", "source", "variant"])[list(ALL)].median().reset_index()
    write_csv(med, "median_distance_per_target.csv")
    rel = med.merge(med[med["variant"] == "trivial"][["system"] + list(ALL)], on="system", suffixes=("", "_t"))
    own = med[med["variant"] == "own fit"][["system"] + list(ALL)].rename(columns={m: m + "_o" for m in ALL})
    rel = rel.merge(own, on="system")
    for m in ALL:
        rel[m + "_ratio"] = rel[m] / rel[m + "_t"].replace(0, np.nan)
        den = rel[m + "_t"] - rel[m + "_o"]
        rel[m + "_closed"] = np.where(den > 0.01 * rel[m + "_t"].abs(), (rel[m + "_t"] - rel[m]) / den, np.nan)
    rel["mean ratio to trivial"] = rel[[m + "_ratio" for m in ALL]].mean(axis=1)
    rel["gap closed, median over metrics"] = rel[[m + "_closed" for m in ALL]].median(axis=1)
    out = rel[["system", "source", "variant", "mean ratio to trivial", "gap closed, median over metrics"]
              + [m + "_ratio" for m in ALL]]
    write_csv(out, "ratio_to_trivial_per_target.csv")
    summ = out.groupby(["source", "variant"])[["mean ratio to trivial", "gap closed, median over metrics"]].median()
    write_csv(summ.reset_index(), "ratio_to_trivial_by_source.csv")
    print(summ.to_string(), flush=True)
    cov = []
    for (s, v), g in mets.groupby(["system", "variant"]):
        r = real[real["system"] == s].iloc[0]
        row = {"system": s, "variant": v}
        for m in ("cv", "memory", "short", "fano10", "fano_slow", "dur_log_median", "share", "lv"):
            x = g[m].dropna()
            row[m] = float(np.percentile(x, 5) <= r[m] <= np.percentile(x, 95)) if len(x) >= 10 and np.isfinite(r[m]) else np.nan
        cov.append(row)
    cov = pd.DataFrame(cov)
    cov["coverage share"] = cov[["cv", "memory", "short", "fano10", "fano_slow", "dur_log_median", "share", "lv"]].mean(axis=1)
    cov = cov.merge(params[["system", "source"]], on="system")
    write_csv(cov, "coverage_per_target.csv")
    cs = cov.groupby(["source", "variant"])["coverage share"].mean().unstack()
    write_csv(cs.reset_index(), "coverage_by_source.csv")
    print(cs.to_string(), flush=True)
    print(out[out["source"].str.startswith("ESA")].pivot(index="system", columns="variant",
                                                           values="mean ratio to trivial").to_string(), flush=True)


if __name__ == "__main__":
    main()
