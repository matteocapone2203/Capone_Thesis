"""
Mission 1, fitting half: summary of the slowness of the real nominal windows
against the distance to the nearest fault and to the nearest telecommand
(input: results/q1_m1_windows.csv of q1_mission1_windows.py).

Window sets: "diag" (the 1246 real nominal windows of
improve_data/diag_labwin_distance.py) and "all" (every nominal window of the
fitting channels).

Tables:
  q1_m1_fault_bins.csv     measures per fault-distance bin (check of the earlier
                           diagnosis: lag1 about .34 within one window, about .04
                           beyond 30 windows)
  q1_m1_tc_bins.csv        measures per telecommand-distance bin, per set, for
                           windows far from faults (at least 10 windows)
  q1_m1_cells.csv          the four cells near fault only / near telecommand only /
                           near both / near neither; near = distance below 1
                           window (0 when inside), far fault = at least 10 windows,
                           far telecommand = at least 3 windows; counts, channels,
                           means and medians; a cell is flagged small below 30
                           windows or 5 channels
  q1_m1_effects.csv        within-channel regression on the cell windows:
                           measure ~ near_fault + near_tc + near_fault*near_tc with
                           channel fixed effects; 95% intervals from a bootstrap
                           over channels (R = 1000); also the estimate with
                           channel and calendar-year fixed effects
  q1_m1_paired.csv         per channel: mean difference near telecommand minus far,
                           both far from faults (and near fault minus far fault, both
                           far from telecommands); channels with at least 5 windows
                           per side
  q1_m1_rate.csv           far-fault windows: within-channel Spearman correlation of
                           the executions per day of all telecommands with each
                           measure
Usage: python q1_mission1_summary.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import slews_common as S  # noqa: E402

MEAS = ["lag1", "lf_share", "slow_share", "resid_lag1", "step_r2", "trend_r2"]
SETS = ["sparse types", "very sparse types", "priority >= 2"]
NEAR, FAR_FAULT, FAR_TC = 1.0, 10.0, 3.0
BINS = [0, 1, 3, 10, 30, np.inf]
R = 1000
MIN_N, MIN_CH = 30, 5


def binned(d, col, extra):
    """Mean, median and count of the measures in distance bins."""
    g = d.groupby(pd.cut(d[col], BINS, right=False), observed=False)
    out = g[MEAS].mean().add_prefix("mean_").join(g[MEAS].median().add_prefix("median_"))
    out["n"] = g.size()
    out["channels"] = g.channel.nunique()
    out = out.reset_index().rename(columns={col: "bin"})
    out["bin"] = out["bin"].astype(str)
    for k, v in extra.items():
        out.insert(0, k, v)
    return out


def cells(d, s):
    """Cells of the comparison near and far from faults and telecommands."""
    dt = d[f"d_tc_{s}"]
    nf = d.d_fault < NEAR
    ff = d.d_fault >= FAR_FAULT
    nt = dt < NEAR
    ft = dt >= FAR_TC
    lab = pd.Series(pd.NA, index=d.index, dtype="object")
    lab[nf & ~nt & ft] = "near fault only"
    lab[~nf & ff & nt] = "near telecommand only"
    lab[nf & nt] = "near both"
    lab[ff & ft] = "near neither"
    return lab


def fe_parts(d, y, x_cols):
    """Per channel: X'X and X'y of the channel-demeaned design (Frisch-Waugh form of the channel fixed effects)."""
    parts = {}
    for c, g in d.dropna(subset=[y]).groupby("channel"):
        X = g[x_cols].to_numpy(float)
        Y = g[y].to_numpy(float)
        X = X - X.mean(0)
        Y = Y - Y.mean()
        parts[c] = (X.T @ X, X.T @ Y)
    return parts


def solve(parts, keys):
    """Solve the summed normal equations of the selected parts."""
    keys = [k for k in keys if k in parts]
    A = sum(parts[k][0] for k in keys)
    b = sum(parts[k][1] for k in keys)
    return np.linalg.lstsq(A, b, rcond=None)[0]


def fe_year(d, y, x_cols):
    """Fixed-effects regression with channel and year terms."""
    d = d.dropna(subset=[y])
    X = pd.concat([d[x_cols].astype(float), pd.get_dummies(d.channel, drop_first=False, dtype=float),
                   pd.get_dummies(d.year, drop_first=True, dtype=float)], axis=1).to_numpy()
    return np.linalg.lstsq(X, d[y].to_numpy(float), rcond=None)[0][:len(x_cols)]


def main():
    """Summarize the slowness of the mission 1 nominal windows and write the tables."""
    d = pd.read_csv(os.path.join(S.OUT, "q1_m1_windows.csv"))
    meta = pd.read_csv(os.path.join(S.RELABEL, "Dataset_AI_relabel_M1", "metadata.csv"),
                       usecols=["Filename", "StartTime"])
    year = dict(zip(meta.Filename, pd.to_datetime(meta.StartTime, utc=True, format="ISO8601").dt.year))
    d["year"] = d.file.map(year)
    d = d.dropna(subset=["lag1"])
    # Windows whose time span is far from the usual span of their channel (data gaps or coarse sampling
    # periods, resampled on the same 10000 points) are slower by construction and contain more
    # telecommands; "regular" keeps the windows within 10% of the channel median span.
    d["rel_span"] = d.hours / d.groupby("channel").hours.transform("median")
    d["regular"] = (d.rel_span > 0.9) & (d.rel_span < 1.1)
    g = d.groupby([d["diag"].map({1: "diag", 0: "other"}), pd.cut(d.rel_span, [0, 0.5, 0.9, 1.1, 2, 5, np.inf])],
                  observed=True)
    span = g[MEAS].mean().add_prefix("mean_")
    span["n"] = g.size()
    for s in SETS:
        span[f"share_near_tc_{s}"] = g[f"d_tc_{s}"].apply(lambda x: float((x < NEAR).mean()))
    span["share_near_fault"] = g.d_fault.apply(lambda x: float((x < NEAR).mean()))
    span = span.reset_index().rename(columns={"diag": "windows"})
    span["rel_span"] = span.rel_span.astype(str)
    S.write_csv(span, "q1_m1_span.csv")
    rng = np.random.default_rng(0)
    fb, tb, cl, ef, pr, rt = [], [], [], [], [], []
    wi = []
    for wset, w in (("diag", d[d["diag"] == 1]), ("diag regular", d[(d["diag"] == 1) & d.regular]),
                    ("all regular", d[d.regular]), ("all", d)):
        fb.append(binned(w, "d_fault", dict(windows=wset)))
        # Within-channel view of the fault distance: measures minus the channel mean, and the raw means
        # restricted to the channels that have windows both within 3 and beyond 30 windows of a fault.
        dm = w.copy()
        for m in MEAS:
            dm[m] = dm[m] - dm.groupby("channel")[m].transform("mean")
        t = binned(dm, "d_fault", dict(windows=wset, view="minus channel mean"))
        both = set(w[w.d_fault < 3].channel) & set(w[w.d_fault >= 30].channel)
        wi += [t, binned(w[w.channel.isin(both)], "d_fault", dict(windows=wset, view="channels near and far"))]
        far = w[w.d_fault >= FAR_FAULT]
        for s in SETS:
            tb.append(binned(far, f"d_tc_{s}", dict(windows=wset, set=s)))
            lab = cells(w, s)
            ww = w.assign(cell=lab).dropna(subset=["cell"])
            for cname, g in ww.groupby("cell"):
                r = dict(windows=wset, set=s, cell=cname, n=len(g), channels=g.channel.nunique(),
                         small=int(len(g) < MIN_N or g.channel.nunique() < MIN_CH))
                for m in MEAS:
                    r[f"mean_{m}"] = g[m].mean()
                    r[f"median_{m}"] = g[m].median()
                cl.append(r)
            ww = ww.assign(nf=ww.cell.isin(["near fault only", "near both"]).astype(float),
                           nt=ww.cell.isin(["near telecommand only", "near both"]).astype(float))
            ww["nfnt"] = ww.nf * ww.nt
            xc = ["nf", "nt", "nfnt"]
            chans = ww.channel.unique()
            for m in MEAS:
                parts = fe_parts(ww, m, xc)
                est = solve(parts, chans)
                boot = np.array([solve(parts, rng.choice(chans, len(chans))) for _ in range(R)])
                ey = fe_year(ww, m, xc)
                for j, name in enumerate(("near fault", "near telecommand", "interaction")):
                    ef.append(dict(windows=wset, set=s, measure=m, term=name, estimate=est[j],
                                   lo=np.nanpercentile(boot[:, j], 2.5), hi=np.nanpercentile(boot[:, j], 97.5),
                                   estimate_channel_year=ey[j], n=len(ww), channels=len(chans)))
            # Paired per channel.
            for comp, a, b in (("telecommand (far from faults)", "near telecommand only", "near neither"),
                               ("fault (far from telecommands)", "near fault only", "near neither")):
                for m in MEAS:
                    diffs = []
                    for c, g in ww.groupby("channel"):
                        ga, gb = g[g.cell == a][m].dropna(), g[g.cell == b][m].dropna()
                        if len(ga) >= 5 and len(gb) >= 5:
                            diffs.append(ga.mean() - gb.mean())
                    diffs = np.array(diffs)
                    pr.append(dict(windows=wset, set=s, comparison=comp, measure=m, channels=len(diffs),
                                   median_diff=np.median(diffs) if len(diffs) else np.nan,
                                   positive=int((diffs > 0).sum()), negative=int((diffs < 0).sum())))
        # Rate of all telecommands, far from faults.
        for m in MEAS:
            rhos = []
            for c, g in far.groupby("channel"):
                g = g.dropna(subset=[m])
                if len(g) >= 20 and g.tc_all_per_day.nunique() > 5 and g[m].nunique() > 5:
                    rho = spearmanr(g.tc_all_per_day, g[m]).correlation
                    if np.isfinite(rho):
                        rhos.append(rho)
            rhos = np.array(rhos)
            rt.append(dict(windows=wset, measure=m, channels=len(rhos),
                           median_rho=np.median(rhos) if len(rhos) else np.nan,
                           positive=int((rhos > 0).sum()), negative=int((rhos < 0).sum())))
    out = dict(fault_bins=pd.concat(fb), fault_bins_within=pd.concat(wi), tc_bins=pd.concat(tb), cells=pd.DataFrame(cl),
               effects=pd.DataFrame(ef), paired=pd.DataFrame(pr), rate=pd.DataFrame(rt))
    for k, v in out.items():
        S.write_csv(v, f"q1_m1_{k}.csv")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    print(span.round(3).to_string())
    print(out["fault_bins_within"][["windows", "view", "bin", "n", "channels", "mean_lag1", "mean_lf_share",
                                    "mean_slow_share", "mean_resid_lag1"]].round(3).to_string())
    print(out["fault_bins"][["windows", "bin", "n", "channels", "mean_lag1", "median_lag1", "mean_lf_share",
                             "mean_slow_share", "mean_resid_lag1"]].round(3).to_string())
    print(out["cells"][["windows", "set", "cell", "n", "channels", "small", "mean_lag1", "median_lag1",
                        "mean_lf_share", "mean_slow_share", "mean_resid_lag1", "mean_step_r2",
                        "mean_trend_r2"]].round(3).to_string())
    print(out["effects"].round(3).to_string())
    print(out["paired"].round(3).to_string())
    print(out["rate"].round(3).to_string())


if __name__ == "__main__":
    main()
