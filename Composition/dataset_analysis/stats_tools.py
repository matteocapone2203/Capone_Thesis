"""Statistical helpers for the temporal analysis of fault events."""
import numpy as np
from scipy import stats

RNG = np.random.default_rng(20261103)


def interarrival_stats(gaps, n_boot=2000):
    """Summary of inter-arrival times and their agreement with an exponential law.

    The Kolmogorov-Smirnov statistic is computed against an exponential with the
    mean of the sample; because the rate is estimated from the same data, the
    p-value is obtained by parametric bootstrap (Lilliefors correction).
    """
    g = np.asarray(gaps, dtype=float)
    g = g[~np.isnan(g)]
    n = len(g)
    out = {"n_gaps": n, "mean": np.nan, "median": np.nan, "cv": np.nan, "burstiness": np.nan,
           "share_zero": np.nan, "ks_stat": np.nan, "ks_p_boot": np.nan}
    if n < 2:
        return out
    mean = g.mean()
    cv = g.std(ddof=1) / mean if mean > 0 else np.nan
    out.update(mean=mean, median=float(np.median(g)), cv=cv,
               burstiness=(cv - 1) / (cv + 1) if not np.isnan(cv) else np.nan,
               share_zero=float(np.mean(g == 0)))
    if n < 5 or mean <= 0:
        return out
    d = stats.kstest(g, "expon", args=(0, mean)).statistic
    sim = RNG.exponential(1.0, size=(n_boot, n))
    sim_mean = sim.mean(axis=1, keepdims=True)
    sim_sorted = np.sort(sim / sim_mean, axis=1)
    cdf = 1 - np.exp(-sim_sorted)
    i = np.arange(1, n + 1)
    d_sim = np.maximum((i / n - cdf).max(axis=1), (cdf - (i - 1) / n).max(axis=1))
    out.update(ks_stat=float(d), ks_p_boot=float((np.sum(d_sim >= d) + 1) / (n_boot + 1)))
    return out


def fit_durations(x):
    """Maximum-likelihood fits of exponential, lognormal and Weibull laws (location 0); AIC of each.

    Only strictly positive durations are used.
    """
    x = np.asarray(x, dtype=float)
    x = x[x > 0]
    res = {"n_positive": len(x)}
    if len(x) < 5:
        return res
    # Exponential: closed form.
    lam_scale = x.mean()
    ll_exp = np.sum(stats.expon.logpdf(x, 0, lam_scale))
    # Lognormal: closed form in the log domain.
    lx = np.log(x)
    mu, sig = lx.mean(), lx.std(ddof=0)
    ll_ln = np.sum(stats.lognorm.logpdf(x, sig, 0, np.exp(mu)))
    # Weibull: numerical MLE with location fixed at 0, on rescaled data for stability.
    scale0 = np.median(x)
    c, _, sc = stats.weibull_min.fit(x / scale0, floc=0)
    ll_wb = np.sum(stats.weibull_min.logpdf(x, c, 0, sc * scale0))
    aic = {"exponential": 2 * 1 - 2 * ll_exp, "lognormal": 2 * 2 - 2 * ll_ln, "weibull": 2 * 2 - 2 * ll_wb}
    best = min(aic, key=aic.get)
    res.update({
        "exp_mean": lam_scale, "lognorm_median": float(np.exp(mu)), "lognorm_sigma": float(sig),
        "weibull_shape": float(c), "weibull_scale": float(sc * scale0),
        "aic_exponential": aic["exponential"], "aic_lognormal": aic["lognormal"], "aic_weibull": aic["weibull"],
        "best_by_aic": best,
        "delta_aic_second": float(sorted(aic.values())[1] - aic[best]),
    })
    return res


def fano(counts):
    """Fano factor of bin counts and the p-value of the dispersion test against Poisson."""
    c = np.asarray(counts, dtype=float)
    n = len(c)
    m = c.mean()
    if n < 2 or m == 0:
        return np.nan, np.nan
    f = c.var(ddof=1) / m
    chi2 = (n - 1) * f
    p = stats.chi2.sf(chi2, n - 1)
    return float(f), float(p)


def acf(x, max_lag):
    """Sample autocorrelation of a series for lags 0..max_lag."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    denom = np.sum(x * x)
    if denom == 0:
        return np.full(max_lag + 1, np.nan)
    f = np.fft.rfft(x, 2 * n)
    r = np.fft.irfft(f * np.conj(f))[: max_lag + 1] / denom
    return r


def rayleigh(phases):
    """Rayleigh test of uniformity for phases in [0, 1); returns resultant length and p-value."""
    a = 2 * np.pi * np.asarray(phases, dtype=float)
    n = len(a)
    if n < 2:
        return np.nan, np.nan
    r = np.hypot(np.cos(a).sum(), np.sin(a).sum()) / n
    z = n * r * r
    p = np.exp(np.sqrt(1 + 4 * n + 4 * (n * n - (n * r) ** 2)) - (1 + 2 * n))
    return float(r), float(min(max(p, 0.0), 1.0)) if not np.isnan(z) else np.nan
