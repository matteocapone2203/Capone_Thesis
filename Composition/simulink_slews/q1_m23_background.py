"""
Missions 1, 2 and 3, fitting half: slowness of the background outside the
labeled intervals, inside the labeled windows, against the distance to the
nearest fault interval and to the nearest telecommand.

Missions 2 and 3 have no nominal windows, so the background is taken from the
labeled windows: each window (normalized as hybrid/window_eval.real_windows)
is cut into blocks of BLOCK samples at offsets 0, 2000, 4000, 6000 (the
stride of 8000 samples, so overlapping windows do not repeat blocks); a block
is kept when no labeled interval of the channel touches it. Mission 1 is run
in the same way as a check of the block method against the window analysis.

Fitting channels: mission 1 improve_data/fitting_downstream.fitting_channels,
missions 2 and 3 slews_common.channel_split (same rule, seed 0).
Distances on the u axis of the channel (knots of the relabeled metadata), in
samples: to the nearest interval of labels.csv (any category) and to the
nearest execution of the sparse and very sparse telecommand sets (0 inside the
block). Mission 3 has no telecommands.

Cells: near = below NEAR samples, far fault = at least FAR samples,
far telecommand = at least FAR samples. Within-channel regression
measure ~ near_fault + near_tc + interaction with channel fixed effects and a
bootstrap over channels (R = 1000).

Outputs (simulink_slews/results): q1_m23_blocks.csv, q1_m23_cells.csv,
q1_m23_effects.csv, q1_m23_fault_bins.csv
Usage: python q1_m23_background.py [--from-csv]
  (--from-csv repeats the analysis on the stored q1_m23_blocks.csv)
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "improve_data"))
sys.path.insert(0, os.path.join(BS, "longrun"))
import slews_common as S  # noqa: E402
from q1_mission1_summary import fe_parts, solve, MEAS  # noqa: E402

BLOCK = 2000
OFFSETS = (0, 2000, 4000, 6000)
NEAR, FAR = 1000, 3000
SETS = ["sparse types", "very sparse types"]
R = 1000
WORKERS = 4
MIN_N, MIN_CH = 30, 5
FBINS = [0, 1000, 3000, 10000, 30000, np.inf]


def gap(s, e, u0, u1):
    """Smallest gap between an interval and a set of intervals, infinite when the set is empty."""
    if len(u0) == 0:
        return np.inf
    return float(np.maximum(np.maximum(u0 - e, s - u1), 0).min())


def channel_blocks(args):
    """Slowness measures of the nominal windows of one channel with their distances from faults and telecommands."""
    m, c, wins, u0, u1, tc_u = args
    rows = []
    for fn, s0, rel in wins:
        x = S.load_window(fn)
        if len(x) != S.WINDOW:
            continue
        for off in OFFSETS:
            s, e = s0 + off, s0 + off + BLOCK - 1
            if len(u0) and np.any((u0 <= e) & (u1 >= s)):
                continue
            b = x[off:off + BLOCK]
            if b.std() < 1e-9:
                continue
            r = dict(mission=m, channel=c, start=s, rel_span=float(rel), d_fault=gap(s, e, u0, u1))
            for name, u in tc_u.items():
                d, n = S.gap_windows(s, e, u)
                r[f"d_tc_{name}"] = d * S.WINDOW
                r[f"n_tc_{name}"] = n
            r.update(S.measures(b))
            rows.append(r)
    return rows


def tasks(m):
    """Worker arguments of every channel of one mission."""
    import real_events as RE
    meta = pd.read_csv(os.path.join(S.RELABEL, f"Dataset_AI_relabel_M{m}", "metadata.csv"),
                       usecols=["Filename", "Channel", "Window", "StartSample", "EndSample", "StartTime", "EndTime"])
    if m == 1:
        import fitting_downstream as FD
        fit = list(FD.fitting_channels())
    else:
        fit = S.channel_split(meta.Channel.unique())
    K = S.knots_of(meta)
    lab = RE.labels(m)
    a, b = S.seconds(lab.StartTime), S.seconds(lab.EndTime)
    lab = lab.assign(t0=np.minimum(a, b), t1=np.maximum(a, b))
    tcs, prio = S.load_telecommands(m)
    sets = {}
    if tcs:
        allt = np.concatenate(list(tcs.values()))
        sets = {k: v for k, v in S.telecommand_sets(tcs, prio, (allt.max() - allt.min()) / 86400).items()
                if k in SETS}
    out = []
    for c in fit:
        e = lab[lab.Channel == c]
        u0 = S.to_u(K, c, e.t0.values)
        u1 = S.to_u(K, c, e.t1.values)
        ku, kt = K[c]
        # Intervals partly outside the channel span are clipped to it.
        u0 = np.where(np.isnan(u0) & (e.t0.values < kt[0]), ku[0], u0)
        u1 = np.where(np.isnan(u1) & (e.t1.values > kt[-1]), ku[-1], u1)
        ok = np.isfinite(u0) & np.isfinite(u1)
        tc_u = {}
        for name, t in sets.items():
            u = S.to_u(K, c, t)
            tc_u[name] = np.sort(u[np.isfinite(u)])
        w = meta[meta.Channel == c]
        h = S.seconds(w.EndTime) - S.seconds(w.StartTime)
        wins = list(zip(w.Filename, (w.StartSample - 1).astype(float), h / np.median(h)))
        out.append((m, c, wins, u0[ok], u1[ok], tc_u))
    return out


def main():
    """Measure the background slowness of missions 1, 2 and 3 and write the tables."""
    path = os.path.join(S.OUT, "q1_m23_blocks.csv")
    if "--from-csv" in sys.argv and os.path.exists(path):
        # Analysis only, on the blocks already measured.
        d = pd.read_csv(path)
    else:
        all_tasks = []
        for m in (1, 2, 3):
            t = tasks(m)
            print(f"mission {m}: {len(t)} fitting channels, {sum(len(x[2]) for x in t)} windows", flush=True)
            all_tasks += t
        with Pool(WORKERS) as p:
            res = p.map(channel_blocks, all_tasks, chunksize=1)
        d = pd.DataFrame([r for rr in res for r in rr])
        S.write_csv(d, "q1_m23_blocks.csv")
    d = d.dropna(subset=["lag1"])
    print(f"{len(d)} blocks", d.groupby("mission").size().to_dict(), flush=True)
    # Only blocks of windows with the usual time span of their channel (see q1_mission1_summary.py).
    d = d[(d.rel_span > 0.9) & (d.rel_span < 1.1)]
    print(f"{len(d)} blocks of regular windows", d.groupby("mission").size().to_dict(), flush=True)
    rng = np.random.default_rng(0)
    fb, cl, ef = [], [], []
    for m, dm in d.groupby("mission"):
        g = dm.groupby(pd.cut(dm.d_fault, FBINS, right=False), observed=False)
        t = g[MEAS].mean().add_prefix("mean_")
        t["n"], t["channels"] = g.size(), g.channel.nunique()
        t = t.reset_index().rename(columns={"d_fault": "bin"})
        t["bin"] = t["bin"].astype(str)
        t.insert(0, "mission", m)
        fb.append(t)
        sets = [s for s in SETS if f"d_tc_{s}" in dm] or [None]
        for s in sets:
            nf = dm.d_fault < NEAR
            ff = dm.d_fault >= FAR
            if s is None:
                nt = pd.Series(False, index=dm.index)
                ft = pd.Series(True, index=dm.index)
            else:
                nt = dm[f"d_tc_{s}"] < NEAR
                ft = dm[f"d_tc_{s}"] >= FAR
            lab = pd.Series(pd.NA, index=dm.index, dtype="object")
            lab[nf & ~nt & ft] = "near fault only"
            lab[~nf & ff & nt] = "near telecommand only"
            lab[nf & nt] = "near both"
            lab[ff & ft] = "near neither"
            ww = dm.assign(cell=lab).dropna(subset=["cell"])
            for cname, gg in ww.groupby("cell"):
                r = dict(mission=m, set=s or "none", cell=cname, n=len(gg), channels=gg.channel.nunique(),
                         small=int(len(gg) < MIN_N or gg.channel.nunique() < MIN_CH))
                for q in MEAS:
                    r[f"mean_{q}"] = gg[q].mean()
                    r[f"median_{q}"] = gg[q].median()
                cl.append(r)
            ww = ww.assign(nf=ww.cell.isin(["near fault only", "near both"]).astype(float),
                           nt=ww.cell.isin(["near telecommand only", "near both"]).astype(float))
            ww["nfnt"] = ww.nf * ww.nt
            xc = ["nf", "nt", "nfnt"] if s is not None else ["nf"]
            chans = ww.channel.unique()
            for q in MEAS:
                parts = fe_parts(ww, q, xc)
                if not parts:
                    continue
                est = solve(parts, chans)
                boot = []
                for _ in range(R):
                    keys = [k for k in rng.choice(chans, len(chans)) if k in parts]
                    boot.append(solve(parts, keys) if keys else np.full(len(xc), np.nan))
                boot = np.array(boot)
                for j, name in enumerate(("near fault", "near telecommand", "interaction")[:len(xc)]):
                    ef.append(dict(mission=m, set=s or "none", measure=q, term=name, estimate=est[j],
                                   lo=np.nanpercentile(boot[:, j], 2.5), hi=np.nanpercentile(boot[:, j], 97.5),
                                   n=len(ww), channels=len(chans)))
    out = dict(fault_bins=pd.concat(fb), cells=pd.DataFrame(cl), effects=pd.DataFrame(ef))
    for k, v in out.items():
        S.write_csv(v, f"q1_m23_{k}.csv")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    print(out["fault_bins"][["mission", "bin", "n", "channels", "mean_lag1", "mean_lf_share", "mean_slow_share",
                             "mean_resid_lag1"]].round(3).to_string())
    print(out["cells"][["mission", "set", "cell", "n", "channels", "small", "mean_lag1", "mean_lf_share",
                        "mean_slow_share", "mean_resid_lag1", "mean_step_r2", "mean_trend_r2"]].round(3).to_string())
    print(out["effects"].round(3).to_string())


if __name__ == "__main__":
    main()
