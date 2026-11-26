"""
Step 2, part a: incident rate calibrated with the first m real incidents.

For every timeline used in the onset study and for m in (5, 10, 20), the first m
incidents of the target are the only target data. The time to the m-th
incident gives a Poisson likelihood for the rate; the count of the remaining
timeline (after the m-th incident) is then predicted and compared with the
true remaining count.

Methods:
- a priori only: rate from the pool of other systems (as in step 1), no target
  data;
- data only, plug-in Poisson: rate m / t_m, Poisson count;
- data only: rate from the gamma posterior of a flat prior, count simulated
  with onset shapes drawn from the donor pool (clustering included);
- prior plus data: rate from the posterior of the pool prior (kernel density
  on the log rates, bandwidth at least the identical-unit spread) times the
  Poisson likelihood, count simulated as above.

Pools: spacecraft targets use NOAA satellites (at least 5 anomalies and 30 days)
and ESA missions other than the target; ESA anomaly timelines use the NOAA pool
only; other targets use the other non-space sources.

Usage: python -I calib_rate.py
Outputs are written to apriori_timing/calibrated/rate.
"""

import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"apriori_timing")
sys.path.insert(0, HERE)
import when_model2 as w2  # noqa: E402

OUT = os.path.join(HERE, "calibrated", "rate")
M_LIST = (5, 10, 20)
MIN_REMAINING = 5
N_SIM = 300
SD_FLOOR = 0.133
WORKERS = 4
SEED = 20261118
SPACE = ("ESA", "ESA anomalies", "NOAA", "NOAA TDRS-1 upsets")
DAY = 86400.0


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


def rate_pools():
    """Log rates per day of every candidate prior member."""
    sy = pd.read_csv(os.path.join(HERE, "events", "systems.csv"))
    ev = pd.read_csv(os.path.join(HERE, "events", "events.csv"), low_memory=False)
    noaa = sy[(sy["Source"] == "NOAA") & (sy["Incidents"] >= 5) & (sy["Observed days"] >= 30)]
    rows = [{"system": r["System"], "group": "NOAA", "log_rate": np.log((r["Incidents"] - 1.0) / r["Observed days"])}
            for _, r in noaa.iterrows()]
    for _, r in sy[sy["Source"] == "ESA"].iterrows():
        rows.append({"system": r["System"], "group": "ESA", "log_rate": np.log(r["Incidents"] / r["Observed days"])})
    params = pd.read_csv(os.path.join(HERE, "when_v2", "fitted_parameters.csv"))
    for _, r in params[~params["source"].isin(SPACE)].iterrows():
        rows.append({"system": r["system"], "group": r["source"], "log_rate": np.log(r["rate_per_day"])})
    return pd.DataFrame(rows), params


def prior_for(name, src, pool):
    """Pool of log rates used as prior for one target system."""
    if src == "ESA anomalies":
        sel = pool[pool["group"] == "NOAA"]
    elif src in SPACE:
        sel = pool[pool["group"].isin(["NOAA", "ESA"]) & (pool["system"] != name)]
        if src == "ESA":
            sel = sel[sel["system"] != name]
    else:
        sel = pool[~pool["group"].isin(["NOAA", "ESA"]) & (pool["group"] != src)]
    return sel["log_rate"].to_numpy()


def donors_for(src, params):
    """Systems whose count ratios are used to spread the forecast of one target."""
    excl = {src, "ESA", "ESA anomalies"} if src.startswith("ESA") else {src}
    p = params[~params["source"].isin(excl)]
    p = p[p["source"].isin(SPACE)] if src in SPACE else p[~p["source"].isin(SPACE)]
    return p


def posterior_grid(x_pool, m_eff, t_days, use_prior):
    """Posterior of the log rate on a grid, from the first incidents and the optional pooled prior."""
    lo = min(x_pool.min() if use_prior else np.log(m_eff / t_days), np.log(max(m_eff, 0.5) / t_days)) - 6
    hi = max(x_pool.max() if use_prior else np.log(m_eff / t_days), np.log(max(m_eff, 0.5) / t_days)) + 6
    g = np.arange(lo, hi, 0.005)
    lam = np.exp(g)
    loglik = m_eff * g - lam * t_days
    if use_prior:
        bw = max(SD_FLOOR, 1.06 * x_pool.std(ddof=1) * len(x_pool) ** (-0.2))
        lp = np.log(np.mean(np.exp(-0.5 * ((g[:, None] - x_pool[None, :]) / bw) ** 2), axis=1) + 1e-300)
        loglik = loglik + lp
    p = np.exp(loglik - loglik.max())
    return g, p / p.sum()


def count_draws(log_rates, S_rem, donors, rng):
    """Draw the remaining incident counts for each sampled log rate."""
    out = np.empty(len(log_rates))
    for i, lr in enumerate(log_rates):
        n_exp = np.exp(lr) * S_rem / DAY
        if n_exp < 1.0:
            out[i] = rng.poisson(n_exp)
            continue
        if n_exp > 50000:
            out[i] = rng.poisson(n_exp)
            continue
        par = donors.iloc[rng.integers(len(donors))].to_dict()
        out[i] = len(w2.simulate(S_rem, n_exp, par, rng, False)[0])
    return out


def evaluate(args):
    """Calibrate the rate of one system with its first incidents and score the remaining count."""
    name, tl, pool, params = args
    rng = np.random.default_rng([SEED, zlib.crc32(name.encode("utf-8"))])
    src, t, S = tl["source"], np.sort(tl["t"]), tl["S"]
    N = len(t)
    x_pool = prior_for(name, src, pool)
    donors = donors_for(src, params)
    rows = []
    for m in M_LIST:
        if N - m < MIN_REMAINING:
            continue
        t_m = t[m - 1]
        m_eff = m - 1 if t[0] <= 0 else m
        t_days = max(t_m, 1.0) / DAY
        S_rem = S - t_m
        true_rem = N - m
        preds = {}
        lr_prior = x_pool[rng.integers(len(x_pool), size=N_SIM)] + SD_FLOOR * rng.standard_normal(N_SIM)
        preds["a priori only"] = count_draws(lr_prior, S_rem, donors, rng)
        preds["data only, plug-in Poisson"] = rng.poisson(max(m_eff, 0.5) / t_days * S_rem / DAY, N_SIM)
        for label, use_prior in (("data only", False), ("prior plus data", True)):
            g, p = posterior_grid(x_pool, m_eff, t_days, use_prior)
            lr = rng.choice(g, size=N_SIM, p=p) + rng.uniform(-0.0025, 0.0025, N_SIM)
            preds[label] = count_draws(lr, S_rem, donors, rng)
            if use_prior:
                post_median = float(np.exp(g[np.searchsorted(np.cumsum(p), 0.5)]) * 365.25)
        for label, c in preds.items():
            lo, med, hi = np.percentile(c, [5, 50, 95])
            rows.append({"system": name, "source": src, "m": m, "method": label, "true remaining": true_rem,
                         "remaining days": S_rem / DAY, "interval 5%": lo, "median": med, "interval 95%": hi,
                         "inside": bool(lo <= true_rem <= hi),
                         "log10 median over true": float(np.log10(max(med, 0.5) / true_rem)),
                         "width factor": float(max(hi, 1.0) / max(lo, 1.0)),
                         "rate from first m per year": float(max(m_eff, 0.5) / t_days * 365.25),
                         "posterior median rate per year": post_median,
                         "true remaining rate per year": float(true_rem / (S_rem / DAY) * 365.25)})
    return rows


def main():
    """Run the rate calibration on every timeline and write the tables."""
    tls = w2.load_timelines()
    pool, params = rate_pools()
    jobs = [(n, tl, pool, params) for n, tl in tls.items()]
    with Pool(WORKERS) as p:
        res = p.map(evaluate, jobs, chunksize=1)
    df = pd.DataFrame([r for a in res for r in a])
    write_csv(df, "count_prediction_per_target.csv")
    df["abs log10 error"] = df["log10 median over true"].abs()
    summ = df.groupby(["source", "m", "method"]).agg(
        targets=("system", "size"), coverage=("inside", "mean"),
        median_abs_log10_error=("abs log10 error", "median"),
        median_width_factor=("width factor", "median")).reset_index()
    write_csv(summ, "count_prediction_by_source.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(summ.to_string(), flush=True)
    esa = df[df["source"].str.startswith("ESA")]
    print(esa[["system", "m", "method", "true remaining", "interval 5%", "median", "interval 95%", "inside",
               "rate from first m per year", "posterior median rate per year", "true remaining rate per year"]]
          .to_string(), flush=True)


if __name__ == "__main__":
    main()
