"""ESA-ADB missions 1-3: incident table over the whole mission timeline (the fault plan).

One row per labeled event (incidents_M<m>.csv) and one row per (event, channel) pair
(incident_channels_M<m>.csv). Sources are the original files of each mission: labels.csv,
anomaly_types.csv, channels.csv, telecommands (missions 1 and 2) and events.csv (mission 2).
Times are kept as given in the dataset (the time origin of the dataset is shifted).

Fields per event: category and class, onset and end, channels and subsystems involved,
onset lag of every channel with respect to the first channel, nearest telecommand
execution before and after the onset, telecommands executed in the ten minutes before the
onset, nearest listed mission event (mission 2), position on the observed-day clock
(days without telemetry removed), time since the previous event, and visibility in the
corrected label view of the relabel study.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "dataset_analysis"))

from common import DATASETS, NS  # noqa: E402
from esa_common import load_mission, observed_clock, scan_stats, to_observed_days  # noqa: E402
from esa_telecommands import load_telecommands  # noqa: E402

OUT = os.path.join(HERE, "incidents")
TC_WINDOW_S = 600
MAX_LISTED_TC = 10
CATEGORY_ORDER = ("Anomaly", "Rare Event", "Communication Gap", "Invalid Segment")


def iso(ns):
    """ISO-8601 string (seconds) of an int64 nanosecond time, empty for missing values."""
    if ns is None or (isinstance(ns, float) and np.isnan(ns)):
        return ""
    return str(np.datetime64(int(ns), "ns").astype("datetime64[s]"))


def merge_executions(tcs, prio):
    """All telecommand executions of a mission as sorted arrays (time ns, name index, priority)."""
    names = sorted(tcs)
    t = np.concatenate([tcs[n] for n in names])
    k = np.concatenate([np.full(len(tcs[n]), i, np.int32) for i, n in enumerate(names)])
    p = np.array([prio.get(n, -1) for n in names], np.int32)[k]
    order = np.argsort(t, kind="stable")
    return t[order], k[order], p[order], names


def telecommand_fields(onsets, t, k, names, n_exec):
    """Nearest execution before and after each onset and the commands of the window before it."""
    rows = []
    for on in onsets:
        r = {}
        i = np.searchsorted(t, on, side="right") - 1
        if i >= 0:
            r["TC before"] = names[k[i]]
            r["TC before gap (s)"] = (on - t[i]) / NS
            r["TC before executions in mission"] = int(n_exec[k[i]])
        j = np.searchsorted(t, on, side="left")
        if j < len(t):
            r["TC after"] = names[k[j]]
            r["TC after gap (s)"] = (t[j] - on) / NS
        lo = np.searchsorted(t, on - TC_WINDOW_S * NS, side="left")
        win_k, win_t = k[lo:i + 1], t[lo:i + 1]
        r["TC executions 10 min before"] = int(len(win_k))
        distinct = []
        for kk, tt in sorted(zip(win_k[::-1], win_t[::-1]), key=lambda x: -x[1]):
            if names[kk] not in distinct:
                distinct.append(names[kk])
        r["Distinct TC 10 min before"] = len(distinct)
        r["TC 10 min before (latest first)"] = ";".join(distinct[:MAX_LISTED_TC])
        rarest = None
        for kk in set(win_k.tolist()):
            if rarest is None or n_exec[kk] < n_exec[rarest]:
                rarest = kk
        if rarest is not None:
            r["Rarest TC 10 min before"] = names[rarest]
            r["Rarest TC executions in mission"] = int(n_exec[rarest])
        rows.append(r)
    return pd.DataFrame(rows)


def mission_event_fields(onsets, ev):
    """Listed mission event containing each onset, and nearest listed event start before and after."""
    s = ev["s_ns"].to_numpy()
    e = ev["e_ns"].to_numpy()
    names = ev["Event"].to_numpy()
    order = np.argsort(s)
    s, e, names = s[order], e[order], names[order]
    rows = []
    for on in onsets:
        r = {}
        inside = np.where((s <= on) & (e >= on))[0]
        r["Inside mission event"] = ";".join(sorted(set(names[inside]))) if len(inside) else ""
        i = np.searchsorted(s, on, side="right") - 1
        if i >= 0:
            r["Mission event before"] = names[i]
            r["Mission event before start gap (s)"] = (on - s[i]) / NS
            r["Mission event before end gap (s)"] = (on - e[i]) / NS
        j = np.searchsorted(s, on, side="right")
        if j < len(s):
            r["Mission event after"] = names[j]
            r["Mission event after gap (s)"] = (s[j] - on) / NS
        rows.append(r)
    return pd.DataFrame(rows)


def channel_table(m, rows, chans, ev, first_last):
    """One row per (event, channel): onset, end, lag from the event onset, label rows, coverage."""
    sub = dict(zip(chans["Channel"], chans["Subsystem"]))
    grp = dict(zip(chans["Channel"], chans["Group"]))
    onset = dict(zip(ev["ID"], ev["onset_ns"]))
    out = []
    r = rows.dropna(subset=["Channel"])
    for (eid, ch), g in r.groupby(["ID", "Channel"], sort=False):
        s, e = g["s_ns"].to_numpy(), g["e_ns"].to_numpy()
        fl = first_last.get(ch)
        out.append({"Mission": m, "ID": eid, "Channel": ch, "Subsystem": sub.get(ch, ""),
                    "Group": grp.get(ch, np.nan), "Category": g["Category"].iloc[0],
                    "Class": g["Class"].iloc[0], "Onset": iso(s.min()), "End": iso(e.max()),
                    "Lag from event onset (s)": (s.min() - onset[eid]) / NS,
                    "Duration on channel (s)": (e.max() - s.min()) / NS,
                    "Label rows": len(g), "Reversed rows": int(g["Reversed"].sum()),
                    "Visible (corrected view)": bool(g["PairVisible"].max()),
                    "Onset after last channel sample": bool(fl is not None and s.min() > fl[1]),
                    "onset_ns": int(s.min()), "end_ns": int(e.max())})
    pc = pd.DataFrame(out)
    pc["Rank of onset in event"] = pc.groupby("ID")["onset_ns"].rank(method="min").astype(int)
    return pc.sort_values(["onset_ns", "ID", "Channel"]).reset_index(drop=True)


def build(m):
    """Incident tables of one mission and a one-line summary of the mission timeline."""
    rows, ev, chans, missing = load_mission(m)
    channels = chans["Channel"].tolist()
    sc = scan_stats(m, channels)
    first_last = {c: (v["stats"]["t_first"], v["stats"]["t_last"]) for c, v in sc.items() if v is not None}
    first, last, obs, cum, _ = observed_clock(m, channels)
    pc = channel_table(m, rows, chans, ev, first_last)

    sub_of = pc.groupby("ID")["Subsystem"].apply(lambda x: ";".join(sorted(set(x), key=lambda s: int(s.split("_")[1]))))
    nsub = pc.groupby("ID")["Subsystem"].nunique()
    lead = pc[pc["Rank of onset in event"] == 1].groupby("ID")["Channel"].apply(lambda x: ";".join(sorted(x)))
    nlead = pc[pc["Rank of onset in event"] == 1].groupby("ID").size()
    lag = pc.groupby("ID")["Lag from event onset (s)"]
    vis_pairs = pc.groupby("ID")["Visible (corrected view)"].sum()
    after_last = pc.groupby("ID")["Onset after last channel sample"].all()
    chlist = pc.groupby("ID")["Channel"].apply(lambda x: ";".join(x))

    inc = pd.DataFrame({
        "Mission": m, "ID": ev["ID"], "Category": ev["Category"], "Class": ev["Class"],
        "Subclass": ev["Subclass"], "Dimensionality": ev["Dimensionality"], "Locality": ev["Locality"],
        "Onset": [iso(x) for x in ev["onset_ns"]], "End": [iso(x) for x in ev["end_ns"]],
        "Duration (s)": ev["duration_s"], "Covered (s)": ev["covered_s"], "Time blocks": ev["n_blocks"],
        "Channels": ev["n_channels"], "Label rows": ev["n_rows"],
    })
    inc["Subsystems"] = ev["ID"].map(sub_of).fillna("")
    inc["Number of subsystems"] = ev["ID"].map(nsub).fillna(0).astype(int)
    inc["First channels"] = ev["ID"].map(lead).fillna("")
    inc["Channels starting first"] = ev["ID"].map(nlead).fillna(0).astype(int)
    inc["Median channel lag (s)"] = ev["ID"].map(lag.median())
    inc["Largest channel lag (s)"] = ev["ID"].map(lag.max())
    inc["Visible (corrected view)"] = ev["Visible"].to_numpy()
    inc["Visible channel pairs"] = ev["ID"].map(vis_pairs).fillna(0).astype(int)
    inc["Onset after last sample of its channels"] = ev["ID"].map(after_last).fillna(False).astype(bool)
    inc["Observed day of onset"] = to_observed_days(ev["onset_ns"].to_numpy(), obs, cum)
    on = ev["onset_ns"].to_numpy()
    inc["Gap from previous event (s)"] = np.concatenate([[np.nan], np.diff(on) / NS])
    prev_same = {}
    gaps = []
    for cat, t in zip(ev["Category"], on):
        gaps.append((t - prev_same[cat]) / NS if cat in prev_same else np.nan)
        prev_same[cat] = t
    inc["Gap from previous event of same category (s)"] = gaps
    inc["Channel list"] = ev["ID"].map(chlist).fillna("")

    n_tc_exec = 0
    if m in (1, 2):
        tcs, prio = load_telecommands(m)
        t, k, p, names = merge_executions(tcs, prio)
        n_exec = np.array([len(tcs[n]) for n in names])
        inc = pd.concat([inc, telecommand_fields(on, t, k, names, n_exec)], axis=1)
        n_tc_exec = len(t)
        np.savez_compressed(os.path.join(OUT, f"telecommand_executions_M{m}.npz"), time_ns=t, tc_index=k,
                            priority=p, names=np.array(names))
    n_mev = 0
    if m == 2:
        mev = pd.read_csv(os.path.join(DATASETS, "ESA-Mission2", "events.csv"))
        mev["s_ns"] = pd.to_datetime(mev["StartTime"], utc=True, format="ISO8601").dt.tz_convert(None).astype("datetime64[ns]").astype(np.int64)
        mev["e_ns"] = pd.to_datetime(mev["EndTime"], utc=True, format="ISO8601").dt.tz_convert(None).astype("datetime64[ns]").astype(np.int64)
        inc = pd.concat([inc, mission_event_fields(on, mev)], axis=1)
        n_mev = len(mev)

    pc.drop(columns=["onset_ns", "end_ns"]).to_csv(os.path.join(OUT, f"incident_channels_M{m}.csv"), index=False,
                                                   encoding="utf-8", lineterminator="\n")
    inc.to_csv(os.path.join(OUT, f"incidents_M{m}.csv"), index=False, encoding="utf-8", lineterminator="\n")
    timeline = {"Mission": m, "First sample": iso(first), "Last sample": iso(last),
                "Span (days)": (last - first) / NS / 86400, "Observed days": int(obs.sum()),
                "Channels": len(channels), "Events": len(inc), "Event IDs without label rows": len(missing),
                "Telecommand executions": n_tc_exec, "Listed mission events": n_mev}
    return inc, pc, timeline


def summary_rows(inc, pc):
    """Per mission and category: counts, channels, lags, telecommands and mission events."""
    out = []
    for (m, cat), g in inc.groupby(["Mission", "Category"]):
        p = pc[(pc["Mission"] == m) & (pc["Category"] == cat)]
        multi = g[g["Channels"] > 1]
        r = {"Mission": m, "Category": cat, "Events": len(g), "Classes": g["Class"].nunique(),
             "Median channels": g["Channels"].median(), "Largest channels": g["Channels"].max(),
             "Share multichannel": (g["Channels"] > 1).mean(),
             "Share more than one subsystem": (g["Number of subsystems"] > 1).mean(),
             "Multichannel events with staggered onsets": (multi["Largest channel lag (s)"] > 0).mean() if len(multi) else np.nan,
             "Median lag of later channels (s)": p.loc[p["Lag from event onset (s)"] > 0, "Lag from event onset (s)"].median(),
             "Median duration (s)": g["Duration (s)"].median(),
             "Median gap from previous same category (s)": g["Gap from previous event of same category (s)"].median(),
             "Share visible (corrected view)": g["Visible (corrected view)"].mean(),
             "Onset after last sample": int(g["Onset after last sample of its channels"].sum())}
        r["Share with a telecommand 10 min before"] = np.nan
        r["Median gap to previous telecommand (s)"] = np.nan
        r["Share inside a mission event"] = np.nan
        r["Median gap from last mission event start (s)"] = np.nan
        if m in (1, 2):
            r["Share with a telecommand 10 min before"] = (g["TC executions 10 min before"] > 0).mean()
            r["Median gap to previous telecommand (s)"] = g["TC before gap (s)"].median()
        if m == 2:
            r["Share inside a mission event"] = (g["Inside mission event"].fillna("") != "").mean()
            r["Median gap from last mission event start (s)"] = g["Mission event before start gap (s)"].median()
        out.append(r)
    s = pd.DataFrame(out)
    s["cat_order"] = s["Category"].map({c: i for i, c in enumerate(CATEGORY_ORDER)})
    return s.sort_values(["Mission", "cat_order"]).drop(columns="cat_order")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    incs, pcs, tls = [], [], []
    for mission in (1, 2, 3):
        a, b, c = build(mission)
        incs.append(a)
        pcs.append(b)
        tls.append(c)
        print(f"mission {mission}: {len(a)} events, {len(b)} event-channel pairs", flush=True)
    inc_all = pd.concat(incs, ignore_index=True)
    pc_all = pd.concat(pcs, ignore_index=True)
    pd.DataFrame(tls).to_csv(os.path.join(OUT, "mission_timelines.csv"), index=False, encoding="utf-8",
                             lineterminator="\n")
    summary_rows(inc_all, pc_all).to_csv(os.path.join(OUT, "incident_summary.csv"), index=False, encoding="utf-8",
                                         lineterminator="\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(pd.DataFrame(tls).to_string(index=False))
    print(summary_rows(inc_all, pc_all).to_string(index=False))
