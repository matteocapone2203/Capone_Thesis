"""
A priori model of incident onset times ("when"), leave one dataset out.

Every timeline is described by four dimensionless numbers:
- branching ratio n: share of incidents triggered by an earlier incident;
- kernel scale kappa: mean delay of a triggered incident divided by the mean gap;
- slow variation sigma: spread of the log background rate across blocks of
  about 20 mean gaps (lognormal-Poisson overdispersion of the block counts);
- slow persistence rho: lag-1 correlation of the block counts.
Durations are described by the log of duration over mean gap (median and
spread) and by the share of zero durations.

The fit is an EM estimate of a Hawkes process with exponential kernel on top of
a piecewise-constant background rate. Generation draws the background per block
from a lognormal AR(1) profile, then adds offspring through the branching
representation.

Variants compared on every target timeline (shape metrics use the true count,
so that only the dimensionless shape is judged):
- own fit: parameters fitted on the target itself (upper reference);
- trivial: homogeneous Poisson, durations from the pooled median of the other
  sources (lower reference);
- a priori, median: per-source medians of the other sources, then their median;
- a priori, draw: every simulation takes the parameters of one timeline of
  another source (sources equally likely), from all sectors, spacecraft only, or
  other sectors only;
- same source: parameters of another timeline of the same source (only for
  sources with several identical units).

Counts are judged separately: the rate is drawn from the rates of spacecraft
timelines of other sources, then the timeline is simulated with drawn shape
parameters, and the true count is compared with the resulting interval.

Usage: python -I when_model.py
Outputs are written to apriori_timing/when.
"""

import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"apriori_timing")
OUT = os.path.join(ROOT, "when")
MIN_INCIDENTS = 20
EVENTS_PER_BLOCK = 20
K_PARENTS = 100
N_OWN = 20
N_TRIVIAL = 20
N_DRAW = 100
WORKERS = 4
SEED = 20261117
SPACECRAFT = ("ESA", "NOAA", "NOAA TDRS-1 upsets")


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_timelines():
    """Onset timelines of the systems with natural timing and enough incidents."""
    ev = pd.read_csv(os.path.join(ROOT, "events", "events.csv"), low_memory=False)
    sy = pd.read_csv(os.path.join(ROOT, "events", "systems.csv")).set_index("System")
    ev = ev[(ev["Timing"] == "natural") & ~ev["Source"].str.endswith(" site")]
    ev = ev[~((ev["Source"] == "Hill of Towie") & (ev["Category"] != "long shutdown"))]
    out = {}
    for s, g in ev.groupby("System"):
        r = sy.loc[s]
        lo, hi = float(r["Obs start (s)"]), float(r["Obs end (s)"])
        g = g[(g["Onset (s)"] >= lo) & (g["Onset (s)"] <= hi)].sort_values("Onset (s)")
        if len(g) < MIN_INCIDENTS or hi <= lo:
            continue
        d = g["Duration (s)"].to_numpy(dtype=float)
        has_d = np.isfinite(d).mean() > 0.5
        out[s] = {"source": r["Source"], "sector": r["Sector"],
                  "t": g["Onset (s)"].to_numpy(dtype=float) - lo, "S": hi - lo,
                  "d": np.where(np.isfinite(d), np.maximum(d, 0.0), np.nan) if has_d else None}
    return out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def fano(t, S, w):
    """Fano factor of the counts in windows of width w."""
    nw = int(np.floor(S / w))
    if nw < 4:
        return np.nan
    c = np.histogram(t, bins=np.arange(nw + 1) * w)[0]
    m = c.mean()
    return c.var() / m if m > 0 else np.nan


def metrics(t, S, d=None):
    """Timing metrics of an onset sequence over an observation span S."""
    t = np.sort(t)
    N = len(t)
    out = {"N": N}
    if N < 5:
        return out
    tbar = S / N
    g = np.diff(t)
    out["cv"] = g.std() / g.mean() if g.mean() > 0 else np.nan
    out["memory"] = stats.spearmanr(g[:-1], g[1:])[0] if N > 6 else np.nan
    out["short"] = float(np.mean(g < 0.1 * tbar))
    out["fano10"] = fano(t, S, 10 * tbar)
    out["fano_slow"] = fano(t, S, S / 10)
    out["gaps"] = g / g.mean() if g.mean() > 0 else g
    if d is not None:
        dd = d[np.isfinite(d)]
        pos = dd[dd > 0]
        out["dur_log_median"] = float(np.median(np.log(pos / tbar))) if len(pos) else np.nan
        out["share"] = float(np.sum(dd) / S) if len(dd) else np.nan
    return out


LOG_METRICS = ("cv", "fano10", "fano_slow", "share")
ABS_METRICS = ("memory", "short", "dur_log_median")
ALL_METRICS = LOG_METRICS + ABS_METRICS + ("ks",)


def distances(sim, real):
    """Distances between simulated and real timing metrics, in log scale where relevant."""
    out = {}
    for m in LOG_METRICS:
        a, b = sim.get(m, np.nan), real.get(m, np.nan)
        out[m] = abs(np.log(a / b)) if (np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0) else np.nan
    for m in ABS_METRICS:
        a, b = sim.get(m, np.nan), real.get(m, np.nan)
        out[m] = abs(a - b) if (np.isfinite(a) and np.isfinite(b)) else np.nan
    if "gaps" in sim and "gaps" in real and len(sim["gaps"]) > 2:
        out["ks"] = stats.ks_2samp(sim["gaps"], real["gaps"]).statistic
    else:
        out["ks"] = np.nan
    return out


# --------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------

def fit_hawkes(t, S, iters=300):
    """Fit the self-exciting onset model with a slowly varying base rate by maximum likelihood."""
    N = len(t)
    tbar = S / N
    B = max(2, N // EVENTS_PER_BLOCK)
    L = S / B
    blk = np.clip((t / L).astype(int), 0, B - 1)
    K = min(K_PARENTS, N - 1)
    idx = np.arange(N)[:, None] - np.arange(1, K + 1)[None, :]
    valid = idx >= 0
    lag = np.where(valid, t[:, None] - t[np.clip(idx, 0, None)], 0.0)
    mu = np.full(B, 0.5 * N / S)
    n, w = 0.5, 10.0 / tbar
    w_lo, w_hi = 1.0 / (20.0 * tbar), 1000.0 / tbar
    rem = S - t
    for _ in range(iters):
        trig = np.where(valid, n * w * np.exp(-w * lag), 0.0)
        base = mu[blk]
        lam = base + trig.sum(1)
        p_bg = base / lam
        p_tr = trig / lam[:, None]
        comp = np.sum(1.0 - np.exp(-w * rem))
        n_new = min(p_tr.sum() / max(comp, 1e-9), 0.95)
        num = (p_tr * lag).sum()
        w_new = np.clip(p_tr.sum() / num, w_lo, w_hi) if num > 0 else w_hi
        mu = np.bincount(blk, weights=p_bg, minlength=B) / L
        if abs(n_new - n) < 1e-6 and abs(np.log(w_new / w)) < 1e-6:
            n, w = n_new, w_new
            break
        n, w = n_new, w_new
    trig = np.where(valid, n * w * np.exp(-w * lag), 0.0)
    lam = mu[blk] + trig.sum(1)
    p_bg = mu[blk] / lam
    c = np.bincount(blk, weights=p_bg, minlength=B)
    m = c.mean()
    sigma = np.sqrt(np.log1p(max(0.0, (c.var() - m) / m ** 2))) if m > 0 else 0.0
    rho = 0.0
    if B >= 4 and c.std() > 0:
        rho = float(np.clip(np.corrcoef(c[:-1], c[1:])[0, 1], 0.0, 0.95))
        if not np.isfinite(rho):
            rho = 0.0
    loglik = np.sum(np.log(lam)) - mu.sum() * L - n * np.sum(1.0 - np.exp(-w * rem))
    return {"n": float(n), "kappa": float(1.0 / (w * tbar)), "sigma": float(sigma), "rho": rho,
            "blocks": B, "loglik": float(loglik)}


def fit_durations(d, S, N):
    """Duration parameters: share of zero durations and log-normal location and spread."""
    if d is None:
        return {"p0": np.nan, "dur_mu": np.nan, "dur_sd": np.nan}
    tbar = S / N
    dd = d[np.isfinite(d)]
    pos = dd[dd > 0]
    if len(pos) < 3:
        return {"p0": float(np.mean(dd <= 0)) if len(dd) else np.nan, "dur_mu": np.nan, "dur_sd": np.nan}
    x = np.log(pos / tbar)
    return {"p0": float(np.mean(dd <= 0)), "dur_mu": float(x.mean()), "dur_sd": float(x.std(ddof=1))}


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------

def simulate(S, n_target, par, rng, with_durations):
    """Simulate onsets over span S with a target count, optionally with durations."""
    n = float(np.clip(par["n"], 0.0, 0.95))
    kappa = float(par["kappa"])
    sigma, rho = float(par["sigma"]), float(par["rho"])
    tbar = S / n_target
    B = max(2, int(n_target // EVENTS_PER_BLOCK))
    L = S / B
    z = np.empty(B)
    z[0] = rng.standard_normal()
    for b in range(1, B):
        z[b] = rho * z[b - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal()
    mult = np.exp(sigma * z - 0.5 * sigma ** 2)
    mu = (1.0 - n) / tbar * mult
    counts = rng.poisson(mu * L)
    t = [rng.uniform(b * L, (b + 1) * L, c) for b, c in enumerate(counts)]
    gen = np.concatenate(t) if t else np.empty(0)
    events = [gen]
    cap = 50 * n_target
    total = len(gen)
    while len(gen) and n > 0 and total < cap:
        k = rng.poisson(n, len(gen))
        if k.sum() == 0:
            break
        parents = np.repeat(gen, k)
        child = parents + rng.exponential(kappa * tbar, len(parents))
        gen = child[child <= S]
        events.append(gen)
        total += len(gen)
    t = np.sort(np.concatenate(events))
    d = None
    if with_durations and np.isfinite(par.get("dur_mu", np.nan)):
        zero = rng.random(len(t)) < (par["p0"] if np.isfinite(par["p0"]) else 0.0)
        d = np.where(zero, 0.0, np.exp(par["dur_mu"] + par["dur_sd"] * rng.standard_normal(len(t))) * tbar)
    return t, d


# --------------------------------------------------------------------------
# Per-target evaluation
# --------------------------------------------------------------------------

def median_params(params, sources):
    """Median parameters over the given sources, each source counted once."""
    sel = params[params["source"].isin(sources)]
    by_source = sel.groupby("source")[["n", "kappa", "sigma", "rho", "p0", "dur_mu", "dur_sd"]].median()
    return by_source.median().to_dict()


def evaluate_target(args):
    """Leave one source out: predict the onsets of one system from the others and score them."""
    name, tl, params, rates = args
    rng = np.random.default_rng([SEED, zlib.crc32(name.encode("utf-8"))])
    S, t, d = tl["S"], tl["t"], tl["d"]
    N = len(t)
    real = metrics(t, S, d)
    src = tl["source"]
    own = params[params["system"] == name].iloc[0].to_dict()
    others = params[params["source"] != src]
    other_sources = sorted(others["source"].unique())
    space_sources = [s for s in other_sources if s in SPACECRAFT]
    nonspace_sources = [s for s in other_sources if s not in SPACECRAFT]
    triv = {"n": 0.0, "kappa": 1.0, "sigma": 0.0, "rho": 0.0}
    triv.update({k: v for k, v in median_params(params, other_sources).items() if k in ("p0", "dur_mu", "dur_sd")})
    variants = [("own fit", lambda: own, N_OWN), ("trivial", lambda: triv, N_TRIVIAL)]
    med_all = median_params(params, other_sources)
    variants.append(("a priori, median", lambda: med_all, N_OWN))

    def drawer(sources, pool):
        """Parameter drawer that first picks a source at random."""
        def draw():
            """Draw one parameter set from a random source."""
            s = sources[rng.integers(len(sources))]
            rows = pool[pool["source"] == s]
            return rows.iloc[rng.integers(len(rows))].to_dict()
        return draw

    variants.append(("a priori, draw, all sectors", drawer(other_sources, others), N_DRAW))
    if space_sources:
        variants.append(("a priori, draw, spacecraft", drawer(space_sources, others), N_DRAW))
    if nonspace_sources:
        variants.append(("a priori, draw, other sectors", drawer(nonspace_sources, others), N_DRAW))
    same = params[(params["source"] == src) & (params["system"] != name)]
    if len(same):
        variants.append(("same source, other units", drawer([src], same), N_DRAW))

    rows, mets = [], []
    for vname, get, nsim in variants:
        for k in range(nsim):
            par = get()
            ts, ds = simulate(S, N, par, rng, d is not None)
            sm = metrics(ts, S, ds)
            dist = distances(sm, real)
            rows.append({"system": name, "source": src, "variant": vname, "sim": k, **dist})
            mets.append({"system": name, "variant": vname, "sim": k,
                         **{m: sm.get(m, np.nan) for m in ("N", "cv", "memory", "short", "fano10", "fano_slow",
                                                           "dur_log_median", "share")}})

    # Count interval: rate drawn from spacecraft timelines of other sources.
    count_rows = []
    pool_rates = rates[(rates["source"] != src) & rates["source"].isin(SPACECRAFT)]
    draw_shape = drawer(space_sources if space_sources else other_sources, others)
    if len(pool_rates):
        counts = []
        for k in range(N_DRAW):
            r = pool_rates.iloc[rng.integers(len(pool_rates))]["rate_per_day"]
            n_exp = max(1.0, r * S / 86400.0)
            par = draw_shape()
            if n_exp > 200000:
                counts.append(rng.poisson(n_exp))
                continue
            ts, _ = simulate(S, n_exp, par, rng, False)
            counts.append(len(ts))
        counts = np.array(counts)
        lo, hi = np.percentile(counts, [5, 95])
        count_rows.append({"system": name, "source": src, "true count": N, "interval 5%": lo, "interval 95%": hi,
                           "median": float(np.median(counts)), "inside": bool(lo <= N <= hi),
                           "log10 ratio median to true": float(np.log10(max(np.median(counts), 1) / N))})
    real_row = {"system": name, "source": src, **{m: real.get(m, np.nan) for m in
                ("N", "cv", "memory", "short", "fano10", "fano_slow", "dur_log_median", "share")}}
    return rows, mets, count_rows, real_row


def main():
    """Fit every timeline, run the leave-one-source-out evaluation and write the tables."""
    tls = load_timelines()
    print(f"timelines with at least {MIN_INCIDENTS} incidents: {len(tls)}", flush=True)
    prow = []
    for name, tl in tls.items():
        h = fit_hawkes(tl["t"], tl["S"])
        dpar = fit_durations(tl["d"], tl["S"], len(tl["t"]))
        prow.append({"system": name, "source": tl["source"], "sector": tl["sector"], "N": len(tl["t"]),
                     "span_days": tl["S"] / 86400.0, "rate_per_day": len(tl["t"]) / (tl["S"] / 86400.0),
                     **h, **dpar})
    params = pd.DataFrame(prow)
    write_csv(params, "fitted_parameters.csv")
    print(params.groupby("source")[["N", "n", "kappa", "sigma", "rho", "dur_mu"]].median().to_string(), flush=True)
    rates = params[["system", "source", "rate_per_day"]]

    jobs = [(name, tl, params, rates) for name, tl in tls.items()]
    with Pool(WORKERS) as pool:
        res = pool.map(evaluate_target, jobs, chunksize=1)
    dist = pd.DataFrame([r for a in res for r in a[0]])
    mets = pd.DataFrame([r for a in res for r in a[1]])
    counts = pd.DataFrame([r for a in res for r in a[2]])
    real = pd.DataFrame([a[3] for a in res])
    write_csv(dist, "distances_per_simulation.csv")
    write_csv(mets, "metrics_per_simulation.csv")
    write_csv(counts, "count_intervals.csv")
    write_csv(real, "real_metrics.csv")

    med = dist.groupby(["system", "source", "variant"])[list(ALL_METRICS)].median().reset_index()
    write_csv(med, "median_distance_per_target.csv")

    # Coverage: real value inside the 5 to 95 percent band of the simulations.
    cov = []
    for (s, v), g in mets.groupby(["system", "variant"]):
        r = real[real["system"] == s].iloc[0]
        row = {"system": s, "variant": v}
        for m in ("cv", "memory", "short", "fano10", "fano_slow", "dur_log_median", "share"):
            x = g[m].dropna()
            if len(x) >= 10 and np.isfinite(r[m]):
                lo, hi = np.percentile(x, [5, 95])
                row[m] = float(lo <= r[m] <= hi)
            else:
                row[m] = np.nan
        cov.append(row)
    cov = pd.DataFrame(cov)
    write_csv(cov, "coverage_per_target.csv")

    # Score: distance of every variant relative to the trivial generator, per metric.
    rel = med.merge(med[med["variant"] == "trivial"][["system"] + list(ALL_METRICS)],
                    on="system", suffixes=("", "_trivial"))
    for m in ALL_METRICS:
        rel[m] = rel[m] / rel[m + "_trivial"].replace(0, np.nan)
    rel = rel[["system", "source", "variant"] + list(ALL_METRICS)]
    rel["mean ratio to trivial"] = rel[list(ALL_METRICS)].mean(axis=1)
    write_csv(rel, "ratio_to_trivial_per_target.csv")
    summary = rel.groupby(["source", "variant"])[list(ALL_METRICS) + ["mean ratio to trivial"]].median().reset_index()
    write_csv(summary, "ratio_to_trivial_by_source.csv")
    print(summary.to_string(), flush=True)
    covs = cov.merge(params[["system", "source"]], on="system").groupby(["source", "variant"]).mean(numeric_only=True)
    write_csv(covs.reset_index(), "coverage_by_source.csv")
    print(covs.to_string(), flush=True)
    if len(counts):
        print(counts.groupby("source")[["inside", "log10 ratio median to true"]].mean().to_string(), flush=True)


if __name__ == "__main__":
    main()
