"""
Step 2, rate part with a falling rate: power-law intensity calibrated with the
first m real incidents.

The constant-rate prediction of calib_rate.py misses the fall of the incident
rate after the start of the observation. This script replaces the constant
rate with a power-law intensity lambda(t) = a * beta * t^(beta - 1), with t
measured from the observation start (beta < 1: falling rate, beta = 1: constant
rate). The level is written as g = log of the mean rate per day over the target
span S, so that the same rate prior of calib_rate.py applies to it.

Log-likelihood of the first m incidents (times t_i > 0, m' of them, last at t_m):
    m' g + m' log(beta) + (beta - 1) sum log(t_i / S) - e^g S (t_m / S)^beta
Expected remaining count after t_m:
    e^g S (1 - (t_m / S)^beta)

The slope prior is a kernel density on the log slopes fitted on the whole
timelines of the same donor pool as the rate prior (target excluded, ESA
family excluded for ESA targets as in calib_rate.py). The remaining count is
simulated with the onset shapes of the donor pool, as in calib_rate.py.

Methods:
- constant, data only / constant, prior plus data: slope fixed at 1 (the
  methods of calib_rate.py, recomputed with the same code);
- falling, slope from donors: slope drawn from the donor density only, level
  from the first m incidents;
- falling, slope calibrated: slope from the donor density times the first m
  incidents, level from the first m incidents;
- falling, slope calibrated, prior plus data: as above with the rate prior on
  the level;
- falling, slope from first events only: flat prior on the log slope.

Usage: python -I calib_rate_trend.py
Outputs are written to apriori_timing/calibrated/rate_trend.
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
import calib_rate as cr  # noqa: E402

OUT = os.path.join(HERE, "calibrated", "rate_trend")
LB_GRID = np.arange(np.log(0.05), np.log(3.0) + 1e-9, 0.01)
G_STEP = 0.01
BETA_BW_FLOOR = 0.05


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


def fit_beta(t, S):
    """Power-law slope of a whole timeline (bias-corrected maximum likelihood)."""
    t = np.sort(t[t > 0])
    n = len(t)
    if n < 5:
        return np.nan
    failure_truncated = t[-1] >= S
    s = np.sum(np.log(max(S, t[-1]) / t))
    if s <= 0:
        return np.nan
    return float((n - 2 if failure_truncated else n - 1) / s)


def beta_pool(tls):
    """Pool of fitted power-law exponents of the rate, one per timeline."""
    rows = []
    for name, tl in tls.items():
        b = fit_beta(np.asarray(tl["t"], dtype=float), float(tl["S"]))
        if np.isfinite(b):
            rows.append({"system": name, "group": tl["source"], "beta": b,
                         "log_rate": float(np.log(np.clip(b, 0.05, 3.0)))})
    return pd.DataFrame(rows)


def ratio_pool(tls):
    """Log of the rate after the m-th incident over the plug-in rate of the first m, per timeline and m."""
    out = {}
    for m in cr.M_LIST:
        rows = []
        for name, tl in tls.items():
            t, S = np.sort(np.asarray(tl["t"], dtype=float)), float(tl["S"])
            if len(t) - m < cr.MIN_REMAINING:
                continue
            m_eff = m - 1 if t[0] <= 0 else m
            early = max(m_eff, 0.5) / max(t[m - 1], 1.0)
            late = (len(t) - m) / (S - t[m - 1])
            rows.append({"system": name, "group": tl["source"], "log_rate": float(np.log(late / early))})
        out[m] = pd.DataFrame(rows)
    return out


def kde_logpdf(grid, x, floor):
    """Gaussian kernel density of a pooled parameter evaluated on a grid, in log scale."""
    bw = max(floor, 1.06 * x.std(ddof=1) * len(x) ** (-0.2)) if len(x) > 1 else floor
    return np.log(np.mean(np.exp(-0.5 * ((grid[:, None] - x[None, :]) / bw) ** 2), axis=1) + 1e-300), bw


def sample_joint(logp, n, rng):
    """Draw n parameter pairs from a joint log density on a grid."""
    p = np.exp(logp - logp.max()).ravel()
    p /= p.sum()
    idx = rng.choice(p.size, size=n, p=p)
    return np.unravel_index(idx, logp.shape)


def evaluate(args):
    """Calibrate the falling-rate model of one system with its first incidents and score the remaining count."""
    name, tl, pool, bpool, rpool, params = args
    rng = np.random.default_rng([cr.SEED, zlib.crc32(name.encode("utf-8")), 7])
    src, t, S = tl["source"], np.sort(np.asarray(tl["t"], dtype=float)), float(tl["S"])
    N = len(t)
    x_pool = cr.prior_for(name, src, pool)
    xb_pool = cr.prior_for(name, src, bpool)
    donors = cr.donors_for(src, params)
    S_days = S / cr.DAY
    lpb, _ = kde_logpdf(LB_GRID, xb_pool, BETA_BW_FLOOR)
    B = np.exp(LB_GRID)
    rows = []
    for m in cr.M_LIST:
        if N - m < cr.MIN_REMAINING:
            continue
        t_m = max(t[m - 1], 1.0)
        tp = t[:m][t[:m] > 0]
        m_eff = len(tp)
        S_rem = S - t[m - 1]
        true_rem = N - m
        xm = np.log(t_m / S)
        sx = float(np.sum(np.log(np.maximum(tp, 1.0) / S)))
        lo = min(x_pool.min(), np.log(max(m_eff, 0.5) / S_days), np.log(max(m_eff, 0.5) * cr.DAY / t_m)) - 5
        hi = max(x_pool.max(), np.log(max(m_eff, 0.5) / S_days), np.log(max(m_eff, 0.5) * cr.DAY / t_m)) + 5
        g = np.arange(lo, hi, G_STEP)
        lpg, _ = kde_logpdf(g, x_pool, cr.SD_FLOOR)
        shape_ll = m_eff * LB_GRID + (B - 1.0) * sx
        lev_ll = m_eff * g[None, :] - np.exp(g)[None, :] * (S_days * np.exp(B * xm))[:, None]
        lev_const = m_eff * g - np.exp(g) * S_days * np.exp(xm)
        draws = {}
        for label, use_prior in (("constant, data only", False), ("constant, prior plus data", True)):
            lp = lev_const + (lpg if use_prior else 0.0)
            p = np.exp(lp - lp.max())
            gs = rng.choice(g, size=cr.N_SIM, p=p / p.sum()) + rng.uniform(-G_STEP / 2, G_STEP / 2, cr.N_SIM)
            draws[label] = (np.ones(cr.N_SIM), gs)
        # Slope from the donor density only; level from the first m incidents given the slope.
        bi = rng.choice(len(LB_GRID), size=cr.N_SIM, p=np.exp(lpb - lpb.max()) / np.exp(lpb - lpb.max()).sum())
        cond = np.exp(lev_ll[bi] - lev_ll[bi].max(axis=1, keepdims=True))
        cdf = np.cumsum(cond, axis=1)
        gi = np.array([np.searchsorted(cdf[k], rng.random() * cdf[k, -1]) for k in range(cr.N_SIM)])
        gi = np.minimum(gi, len(g) - 1)
        draws["falling, slope from donors"] = (B[bi], g[gi] + rng.uniform(-G_STEP / 2, G_STEP / 2, cr.N_SIM))
        for label, use_bp, use_gp in (("falling, slope calibrated", True, False),
                                      ("falling, slope calibrated, prior plus data", True, True),
                                      ("falling, slope from first events only", False, False)):
            logp = (shape_ll + (lpb if use_bp else 0.0))[:, None] + lev_ll + (lpg[None, :] if use_gp else 0.0)
            bi, gi = sample_joint(logp, cr.N_SIM, rng)
            draws[label] = (B[bi], g[gi] + rng.uniform(-G_STEP / 2, G_STEP / 2, cr.N_SIM))
        # Empirical fall: plug-in rate of the first m incidents times a donor ratio (later over early rate).
        xr = cr.prior_for(name, src, rpool[m])
        bw_r = max(BETA_BW_FLOOR, 1.06 * xr.std(ddof=1) * len(xr) ** (-0.2))
        lr_plug = np.log(max(m_eff, 0.5) * cr.DAY / t_m)
        lr_ratio = lr_plug + xr[rng.integers(len(xr), size=cr.N_SIM)] + bw_r * rng.standard_normal(cr.N_SIM)
        for label, (bs, gs) in list(draws.items()) + [("falling, donor ratio of later to early rate", (None, None))]:
            if bs is None:
                lr_eq, bs = lr_ratio, np.full(cr.N_SIM, np.nan)
            else:
                n_rem = np.exp(gs) * S_days * (1.0 - np.exp(bs * xm))
                lr_eq = np.log(np.maximum(n_rem, 1e-12) / (S_rem / cr.DAY))
            c = cr.count_draws(lr_eq, S_rem, donors, rng)
            lo5, med, hi95 = np.percentile(c, [5, 50, 95])
            rows.append({"system": name, "source": src, "m": m, "method": label, "true remaining": true_rem,
                         "donor ratio median": float(np.exp(np.median(xr))), "donor ratio count": len(xr),
                         "remaining days": S_rem / cr.DAY, "interval 5%": lo5, "median": med, "interval 95%": hi95,
                         "inside": bool(lo5 <= true_rem <= hi95),
                         "log10 median over true": float(np.log10(max(med, 0.5) / true_rem)),
                         "width factor": float(max(hi95, 1.0) / max(lo5, 1.0)),
                         "slope median": float(np.median(bs)),
                         "slope 5%": float(np.percentile(bs, 5)), "slope 95%": float(np.percentile(bs, 95)),
                         "slope of the whole target timeline": fit_beta(t, S)})
    return rows


def main():
    """Run the falling-rate calibration on the selected systems and write the tables."""
    global OUT
    only = [a for a in sys.argv[1:] if not a.startswith("--out=")]
    for a in sys.argv[1:]:
        if a.startswith("--out="):
            OUT = a[len("--out="):]
    tls = w2.load_timelines()
    pool, params = cr.rate_pools()
    bpool = beta_pool(tls)
    write_csv(bpool.drop(columns="log_rate"), "slope_per_timeline.csv")
    rpool = ratio_pool(tls)
    jobs = [(n, tl, pool, bpool, rpool, params) for n, tl in tls.items() if not only or n in only]
    with Pool(cr.WORKERS) as p:
        res = p.map(evaluate, jobs, chunksize=1)
    df = pd.DataFrame([r for a in res for r in a])
    tag = "_subset" if only else ""
    write_csv(df, "count_prediction_per_target%s.csv" % tag)
    df["abs log10 error"] = df["log10 median over true"].abs()
    summ = df.groupby(["source", "m", "method"]).agg(
        targets=("system", "size"), coverage=("inside", "mean"),
        median_abs_log10_error=("abs log10 error", "median"),
        median_signed_log10=("log10 median over true", "median"),
        median_width_factor=("width factor", "median"),
        median_slope=("slope median", "median")).reset_index()
    write_csv(summ, "count_prediction_by_source%s.csv" % tag)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(bpool.groupby("group")["beta"].describe().round(2).to_string(), flush=True)
    print(summ.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
