"""
Shared loaders of the telecommand and slowness analysis (ESA missions 1 to 3).

Telecommands: execution times of every telecommand file of a mission
(ESA-Mission<m>/telecommands/<name>.zip, a pickled data frame indexed by the
execution time), in seconds since the epoch, with the priority listed in
telecommands.csv. Mission 3 has no telecommand files.

Window measures (normalized window x of 10000 samples, as stored in the
relabeled datasets and normalized again as window_eval.real_windows does):
  lag1        lag-1 autocorrelation over all consecutive pairs
  lf_share    share of the spectral energy (mean removed, DC excluded) in the
              bins of 1 to LF_MAX cycles per window
  slow_share  variance of the slow part (running median of 201 samples,
              tc_core.slow_part) over the variance of the window
  resid_lag1  lag-1 autocorrelation of the residual (window minus slow part):
              color of the fast noise
  step_r2     share of the variance explained by the best single step (two
              constant levels, each side at least MIN_SIDE samples)
  trend_r2    share of the variance explained by a straight line
A slowness caused by a commanded mean-level change (step or ramp) raises
slow_share, step_r2 or trend_r2 with resid_lag1 unchanged; a change of noise
color raises resid_lag1.
"""
import os
import pickle
import sys
import warnings
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, BS)
import tc_core as T  # noqa: E402

DS = os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets")
RELABEL = os.path.join(BS, "relabel")
OUT = os.path.join(HERE, "results")
WINDOW = 10000
LF_MAX = 14
MIN_SIDE = 500
FLOOR = 0.02


def seconds(s):
    """Seconds since the epoch of ISO time strings, independent of the datetime resolution of pandas."""
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return (pd.to_datetime(s, utc=True, format="ISO8601") - epoch).dt.total_seconds().to_numpy()


def load_telecommands(m):
    """{name: sorted execution times in seconds}, {name: priority} of mission m (empty for mission 3)."""
    d = os.path.join(DS, f"ESA-Mission{m}")
    meta_path = os.path.join(d, "telecommands.csv")
    if not os.path.exists(meta_path):
        return {}, {}
    meta = pd.read_csv(meta_path)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in meta["Telecommand"]:
            p = os.path.join(d, "telecommands", name + ".zip")
            if not os.path.exists(p):
                continue
            with zipfile.ZipFile(p) as z:
                with z.open(z.infolist()[0]) as f:
                    df = pickle.load(f)
            t = df.index.to_numpy().astype("datetime64[ns]").astype(np.int64) / 1e9
            if len(t):
                out[name] = np.sort(t)
    return out, dict(zip(meta["Telecommand"], meta["Priority"]))


def telecommand_sets(tcs, prio, span_days):
    """
    Sets of telecommand types used as 'telecommand' in the analysis:
      all              every execution
      sparse types     types with at most one execution per 30 days on average
      very sparse      types with at most one execution per 180 days on average
      priority >= 2    types listed with priority 2 or more (when present)
    Returns {set name: sorted execution times}.
    """
    rate = {k: len(v) / span_days for k, v in tcs.items()}
    sets = {"all": np.sort(np.concatenate(list(tcs.values())))}
    sp = [k for k in tcs if rate[k] <= 1 / 30]
    vs = [k for k in tcs if rate[k] <= 1 / 180]
    hp = [k for k in tcs if prio.get(k, 0) >= 2]
    for name, keys in (("sparse types", sp), ("very sparse types", vs), ("priority >= 2", hp)):
        if keys:
            sets[name] = np.sort(np.concatenate([tcs[k] for k in keys]))
    return sets


def lag1(x):
    """Lag-1 autocorrelation, missing when one side is constant."""
    a, b = x[:-1], x[1:]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def best_step_r2(x):
    """Share of variance explained by the best single step inside the window."""
    n = len(x)
    if n < 2 * MIN_SIDE or x.var() < 1e-18:
        return np.nan
    c = np.cumsum(x - x.mean())
    k = np.arange(MIN_SIDE, n - MIN_SIDE + 1)
    # Between-group sum of squares of a split after k samples, centered data.
    ss = c[k - 1] ** 2 * n / (k * (n - k))
    return float(ss.max() / (n * x.var()))


def measures(x):
    """Slowness measures of one normalized window (see the module docstring)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    r = dict(std=float(x.std()), lag1=lag1(x))
    if x.var() < 1e-18:
        r.update(lf_share=np.nan, slow_share=np.nan, resid_lag1=np.nan, step_r2=np.nan, trend_r2=np.nan)
        return r
    p = np.abs(np.fft.rfft(x - x.mean())) ** 2
    lf_top = max(1, int(round(LF_MAX * n / WINDOW)))
    r["lf_share"] = float(p[1:lf_top + 1].sum() / p[1:].sum())
    s = T.slow_part(x)
    r["slow_share"] = float(s.var() / x.var())
    r["resid_lag1"] = lag1(x - s)
    r["step_r2"] = best_step_r2(x)
    t = np.arange(n)
    fit = np.polyval(np.polyfit(t, x, 1), t)
    r["trend_r2"] = float(1.0 - ((x - fit) ** 2).sum() / ((x - x.mean()) ** 2).sum())
    return r


def load_window(path):
    """Window file normalized as window_eval.real_windows (min-max with floor, float16 storage)."""
    w = np.nan_to_num(np.load(path).astype(np.float64).ravel())
    w = ((w - w.min()) / max(float(np.ptp(w)), FLOOR)).astype(np.float16)
    return w.astype(np.float64)


def channel_split(channels, seed=0):
    """Fitting half of a channel list with the rule of the held-out split (seed 0): the half drawn is held out."""
    allc = np.unique(np.asarray(channels))
    half = set(np.random.default_rng(seed).choice(allc, len(allc) // 2, replace=False))
    return [c for c in allc if c not in half]


def knots_of(meta):
    """Window knots (u, t) per channel of a relabeled metadata table, as longrun/real_events.py."""
    m = meta.copy()
    m["ts"], m["te"] = seconds(m.StartTime), seconds(m.EndTime)
    out = {}
    for ch, d in m.sort_values(["Channel", "Window"]).groupby("Channel"):
        kt = np.column_stack([d.ts.values, d.te.values]).ravel()
        ku = np.column_stack([d.StartSample.values - 1, d.EndSample.values - 1]).ravel().astype(float)
        o = np.argsort(kt, kind="stable")
        kt, ku = kt[o], ku[o]
        keep = np.r_[True, np.diff(kt) > 0]
        out[ch] = (np.maximum.accumulate(ku[keep]), kt[keep])
    return out


def to_u(K, c, t):
    """u coordinate of times t on channel c; times outside the channel span are returned as NaN."""
    ku, kt = K[c]
    t = np.asarray(t, float)
    u = np.interp(t, kt, ku)
    u[(t < kt[0]) | (t > kt[-1])] = np.nan
    return u


def gap_windows(s, e, points):
    """Distance in windows between the sample span [s, e] and the nearest of the sorted points (0 inside)."""
    if len(points) == 0:
        return np.inf, 0
    i0, i1 = np.searchsorted(points, s, "left"), np.searchsorted(points, e, "right")
    inside = int(i1 - i0)
    if inside:
        return 0.0, inside
    d = np.inf
    if i0 > 0:
        d = min(d, s - points[i0 - 1])
    if i1 < len(points):
        d = min(d, points[i1] - e)
    return float(d) / WINDOW, 0


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")
