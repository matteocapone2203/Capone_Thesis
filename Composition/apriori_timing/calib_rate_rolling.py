"""
Rolling forecast of the remaining incident count during a mission.

Step 2 recalibrated the rate only after the first 5, 10 and 20 incidents. This
script repeats the forecast while the timeline unfolds: after the m-th incident
the remaining count up to the end of the observation is predicted again, for a
dense grid of m. ESA sequences are re-estimated after every incident up to the
50th and every 5 incidents afterwards; the other timelines every 5 incidents.
A forecast is kept only while at least MIN_LEFT incidents remain, so that the
Poisson noise of the true remaining count does not dominate the error.

Methods (the same code as calib_rate.py and calib_rate_trend.py):
- constant, data only: rate posterior from the first m incidents, flat prior;
- constant, prior plus data: the same with the rate prior of calib_rate.py;
- falling, donor ratio of later to early rate: plug-in rate of the first m
  incidents times a donor ratio (later rate over plug-in early rate at the
  same m) drawn from the donor timelines of the same prior pool.

Counts are simulated with the onset shapes of the donor pool through
calib_rate.count_draws.

Per timeline the script reports the first m (and the elapsed days) from which
the absolute error of the median stays below a factor 1.5 for every later
grid point, and the coverage of the 90% interval over the grid.

Usage: python -I calib_rate_rolling.py [system ...] [--out=DIR]
Outputs are written to apriori_timing/calibrated/rolling.
"""

import os
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"apriori_timing")
sys.path.insert(0, HERE)
import when_model2 as w2  # noqa: E402
import calib_rate as cr  # noqa: E402

OUT = os.path.join(HERE, "calibrated", "rolling")
MIN_LEFT = 20
M_FIRST = 3
DENSE_UNTIL = 50
STEP = 5
N_SIM = 200
RATIO_BW_FLOOR = 0.05
MIN_RATIO_DONORS = 3
TOL = np.log10(1.5)
METHODS = ("constant, data only", "constant, prior plus data", "falling, donor ratio of later to early rate")


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


def m_grid(src, N):
    """Numbers of observed incidents at which the rolling forecast is issued."""
    last = N - MIN_LEFT
    if src.startswith("ESA"):
        g = list(range(M_FIRST, min(DENSE_UNTIL, last) + 1))
        g += list(range(DENSE_UNTIL + STEP, last + 1, STEP))
    else:
        g = list(range(STEP, last + 1, STEP))
    return [m for m in g if m <= last]


def ratio_table(tls):
    """Per timeline: sorted onsets and span, used to compute donor ratios at any m."""
    return pd.DataFrame([{"system": n, "group": tl["source"], "t": np.sort(np.asarray(tl["t"], dtype=float)),
                          "S": float(tl["S"])} for n, tl in tls.items()])


def donor_ratios(rt, m):
    """Ratios between later and early counts in the donor systems, used to widen the forecast."""
    rows = []
    for _, r in rt.iterrows():
        t, S = r["t"], r["S"]
        if len(t) - m < cr.MIN_REMAINING:
            continue
        m_eff = m - 1 if t[0] <= 0 else m
        early = max(m_eff, 0.5) / max(t[m - 1], 1.0)
        late = (len(t) - m) / (S - t[m - 1])
        rows.append({"system": r["system"], "group": r["group"], "log_rate": float(np.log(late / early))})
    return pd.DataFrame(rows, columns=["system", "group", "log_rate"])


def evaluate(args):
    """Rolling forecast of the remaining incident count of one system."""
    name, tl, ms, pool, rt, params = args
    src, t, S = tl["source"], np.sort(np.asarray(tl["t"], dtype=float)), float(tl["S"])
    N = len(t)
    x_pool = cr.prior_for(name, src, pool)
    donors = cr.donors_for(src, params)
    rows = []
    for m in ms:
        rng = np.random.default_rng([cr.SEED, zlib.crc32(name.encode("utf-8")), m, 11])
        t_m = max(t[m - 1], 1.0)
        m_eff = m - 1 if t[0] <= 0 else m
        t_days = t_m / cr.DAY
        S_rem = S - t[m - 1]
        true_rem = N - m
        lrs = {}
        for label, use_prior in (("constant, data only", False), ("constant, prior plus data", True)):
            g, p = cr.posterior_grid(x_pool, m_eff, t_days, use_prior)
            lrs[label] = rng.choice(g, size=N_SIM, p=p) + rng.uniform(-0.0025, 0.0025, N_SIM)
        xr = cr.prior_for(name, src, donor_ratios(rt, m))
        if len(xr) >= MIN_RATIO_DONORS:
            bw = max(RATIO_BW_FLOOR, 1.06 * xr.std(ddof=1) * len(xr) ** (-0.2))
            lr_plug = np.log(max(m_eff, 0.5) / t_days)
            lrs[METHODS[2]] = lr_plug + xr[rng.integers(len(xr), size=N_SIM)] + bw * rng.standard_normal(N_SIM)
        for label, lr in lrs.items():
            c = cr.count_draws(lr, S_rem, donors, rng)
            lo5, med, hi95 = np.percentile(c, [5, 50, 95])
            rows.append({"system": name, "source": src, "incidents": N, "m": m, "elapsed days": t_days,
                         "elapsed share of span": t[m - 1] / S, "method": label,
                         "donor ratio count": len(xr) if label == METHODS[2] else np.nan,
                         "true remaining": true_rem, "interval 5%": lo5, "median": med, "interval 95%": hi95,
                         "inside": bool(lo5 <= true_rem <= hi95),
                         "log10 median over true": float(np.log10(max(med, 0.5) / true_rem)),
                         "width factor": float(max(hi95, 1.0) / max(lo5, 1.0))})
    return rows


def settle(g):
    """First grid m from which the absolute error stays below the tolerance for every later m."""
    g = g.sort_values("m")
    ok = (g["log10 median over true"].abs() < TOL).to_numpy()
    bad = np.where(~ok)[0]
    if len(bad) == 0:
        i = 0
    elif bad[-1] == len(g) - 1:
        return pd.Series({"settled at incident": np.nan, "settled after days": np.nan,
                          "settled at share of span": np.nan, "share of incidents before settling": np.nan})
    else:
        i = bad[-1] + 1
    r = g.iloc[i]
    return pd.Series({"settled at incident": r["m"], "settled after days": r["elapsed days"],
                      "settled at share of span": r["elapsed share of span"],
                      "share of incidents before settling": r["m"] / r["total incidents"]})


def main():
    """Run the rolling forecast on the selected systems and write the tables."""
    global OUT
    only = [a for a in sys.argv[1:] if not a.startswith("--out=")]
    for a in sys.argv[1:]:
        if a.startswith("--out="):
            OUT = a[len("--out="):]
    t0 = time.time()
    tls = w2.load_timelines()
    pool, params = cr.rate_pools()
    rt = ratio_table(tls)
    jobs = []
    for n, tl in tls.items():
        if only and n not in only:
            continue
        ms = m_grid(tl["source"], len(tl["t"]))
        for k in range(0, len(ms), 25):
            jobs.append((n, tl, ms[k:k + 25], pool, rt, params))
    jobs.sort(key=lambda j: -len(j[1]["t"]))
    print("jobs: %d, grid points: %d" % (len(jobs), sum(len(j[2]) for j in jobs)), flush=True)
    with Pool(cr.WORKERS) as p:
        res = p.map(evaluate, jobs, chunksize=1)
    df = pd.DataFrame([r for a in res for r in a])
    tag = "_subset" if only else ""
    write_csv(df, "rolling_prediction_per_point%s.csv" % tag)
    df["abs log10 error"] = df["log10 median over true"].abs()
    df["total incidents"] = df["incidents"]
    per =df.groupby(["system", "source", "incidents", "method"]).apply(settle).reset_index()
    cov = df.groupby(["system", "method"]).agg(points=("m", "size"), coverage=("inside", "mean"),
                                               median_abs_log10_error=("abs log10 error", "median"),
                                               median_width_factor=("width factor", "median")).reset_index()
    per = per.merge(cov, on=["system", "method"])
    write_csv(per, "rolling_settling_per_timeline%s.csv" % tag)
    per["settled"] = per["settled at incident"].notna()
    summ = per.groupby(["source", "method"]).agg(
        timelines=("system", "size"), settled_share=("settled", "mean"),
        median_settled_incident=("settled at incident", "median"),
        median_settled_share_of_incidents=("share of incidents before settling", "median"),
        median_coverage=("coverage", "median"), median_error=("median_abs_log10_error", "median"),
        median_width=("median_width_factor", "median")).reset_index()
    write_csv(summ, "rolling_summary_by_source%s.csv" % tag)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(summ.round(3).to_string(), flush=True)
    esa = per[per["source"].str.startswith("ESA")]
    print(esa.round(3).to_string(), flush=True)
    print("elapsed %.1f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
