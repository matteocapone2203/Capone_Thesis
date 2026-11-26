"""
Macroscopic map of incident development.

Level 1 is the subsystem (or an equivalent family of channels), level 2 is the
channel group inside each subsystem. For every dataset and incident category the
script measures where incidents start, which further subsystems they reach and
with which delay, how many groups they light inside each subsystem, the role of
each group in the chain and the incident durations. Detector-based datasets
(CATS, ALFA, RflyMAD) are also measured on their fault-free control segments, so
that only the fault-minus-control difference is interpreted.

Outputs are written to generated_marks/macro_map.
"""

import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
INC_DIR = os.path.join(ROOT, "timing_model", "incidents")
PROP_CSV = os.path.join(ROOT, "timing_model", "propagation_v2", "propagation_channels.csv")
ESA_DIR = os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets")
OUT = os.path.join(ROOT, "generated_marks", "macro_map")

ESA_CATEGORIES = ("Anomaly", "Rare Event")
EVENT_COLOR = "#2a6fb0"
CONTROL_COLOR = "#9a9a9a"

# Level 1 and level 2 definitions for the datasets without an ESA-style catalogue.
ALFA_L1 = {
    "roll": "attitude", "pitch": "attitude", "yaw": "attitude",
    "airspeed": "trajectory", "airspeed error": "trajectory",
    "altitude error": "trajectory", "cross-track error": "trajectory",
}
RFLY_L1 = {
    "accelerometer": "inertial", "gyroscope": "inertial", "magnetometer": "inertial",
    "barometer": "position", "GPS": "position", "motor": "actuation",
}


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder and return its path."""
    path = os.path.join(OUT, name)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def esa_catalogue():
    """Channel catalogue of the ESA missions: subsystem, group, channel count."""
    rows = []
    for m in (1, 2, 3):
        cat = pd.read_csv(os.path.join(ESA_DIR, f"ESA-Mission{m}", "channels.csv"))
        for _, r in cat.iterrows():
            rows.append({
                "Dataset": f"ESA mission {m}",
                "Channel": r["Channel"],
                "L1": r["Subsystem"],
                "L2": f"{r['Subsystem']}/group {r['Group']}",
            })
    return pd.DataFrame(rows)


def load_esa():
    """Incident channels of ESA missions 1, 2 and 3 with their subsystem and group."""
    frames = []
    for m in (1, 2, 3):
        ch = pd.read_csv(os.path.join(INC_DIR, f"incident_channels_M{m}.csv"))
        inc = pd.read_csv(os.path.join(INC_DIR, f"incidents_M{m}.csv"))
        ch = ch[ch["Category"].isin(ESA_CATEGORIES)].copy()
        dur = inc.set_index("ID")["Duration (s)"]
        onset = pd.to_datetime(inc.set_index("ID")["Onset"])
        frames.append(pd.DataFrame({
            "Dataset": f"ESA mission {m}",
            "Kind": "event",
            "Incident": ch["ID"].values,
            "Type": ch["Category"].values,
            "Fault type": ch["Class"].values,
            "Channel": ch["Channel"].values,
            "L1": ch["Subsystem"].values,
            "L2": (ch["Subsystem"] + "/group " + ch["Group"].astype(str)).values,
            "Lag (s)": ch["Lag from event onset (s)"].values.astype(float),
            "Channel duration (s)": ch["Duration on channel (s)"].values.astype(float),
            "Incident duration (s)": ch["ID"].map(dur).values.astype(float),
            "Incident onset (days)": ((ch["ID"].map(onset) - pd.Timestamp("2000-01-01"))
                                      .dt.total_seconds() / 86400.0).values,
        }))
    return pd.concat(frames, ignore_index=True)


def other_levels(dataset, channel, group):
    """Level 1 and level 2 names of a channel of a dataset from another sector."""
    if dataset.startswith("NASA"):
        return channel.split("-")[0], channel
    if dataset == "CATS":
        return channel[0], channel[:3]
    if dataset == "ALFA":
        return ALFA_L1[channel], channel
    if dataset == "RflyMAD":
        return RFLY_L1[group], group
    raise ValueError(dataset)


def load_other():
    """Incident channels of the other datasets with their levels and the incident totals."""
    p = pd.read_csv(PROP_CSV)
    p = p[~p["Dataset"].str.startswith("ESA")].copy()
    totals = p.groupby(["Dataset", "Kind"])["Incident"].nunique().rename("Incidents in table")
    catalogue = []
    for (d, c, g), _ in p.groupby(["Dataset", "Channel", "Group"], dropna=False):
        l1, l2 = other_levels(d, c, g)
        catalogue.append({"Dataset": d, "Channel": c, "L1": l1, "L2": f"{l1}/{l2}"})
    catalogue = pd.DataFrame(catalogue).drop_duplicates()
    p = p[p["Onset (s)"].notna()].copy()
    lv = [other_levels(d, c, g) for d, c, g in zip(p["Dataset"], p["Channel"], p["Group"])]
    p["L1"] = [a for a, _ in lv]
    p["L2"] = [f"{a}/{b}" for a, b in lv]
    first = p.groupby(["Dataset", "Kind", "Incident"])["Onset (s)"].transform("min")
    out = pd.DataFrame({
        "Dataset": p["Dataset"].values,
        "Kind": p["Kind"].values,
        "Incident": p["Incident"].astype(str).values,
        "Type": "All faults",
        "Fault type": p["Fault type"].values,
        "Channel": p["Channel"].values,
        "L1": p["L1"].values,
        "L2": p["L2"].values,
        "Lag (s)": (p["Onset (s)"] - first).values.astype(float),
        "Channel duration (s)": np.nan,
        "Incident duration (s)": np.nan,
        "Incident onset (days)": np.nan,
    })
    return out, catalogue, totals.reset_index()


def incident_records(ch):
    """One record per incident with the first onset of every touched unit."""
    recs = []
    keys = ["Dataset", "Kind", "Type", "Incident"]
    for key, g in ch.groupby(keys, sort=False):
        lag = g["Lag (s)"] - g["Lag (s)"].min()
        g = g.assign(lag=lag.values)
        l1_first = g.groupby("L1")["lag"].min()
        l2_first = g.groupby("L2")["lag"].min()
        l2_parent = g.groupby("L2")["L1"].first()
        recs.append({
            **dict(zip(keys, key)),
            "n_ch": g["Channel"].nunique(),
            "l1_first": l1_first.to_dict(),
            "l2_first": l2_first.to_dict(),
            "l2_parent": l2_parent.to_dict(),
            "start_l1": sorted(l1_first.index[l1_first == 0]),
            "start_l2": sorted(l2_first.index[l2_first == 0]),
            "duration": g["Incident duration (s)"].iloc[0],
        })
    return recs


def time_scales(ch):
    """Dataset time unit: median positive channel lag over fault incidents."""
    ev = ch[ch["Kind"] == "event"].copy()
    ev["lag0"] = ev["Lag (s)"] - ev.groupby(["Dataset", "Incident"])["Lag (s)"].transform("min")
    pos = ev[ev["lag0"] > 0]
    return pos.groupby("Dataset")["lag0"].median().to_dict()


def analyse(recs, catalogue, scales):
    """Start, transition, spread, role and delay tables of the incident development."""
    start_rows, trans_rows, spread_rows, within_rows, role_rows, delay_rows = [], [], [], [], [], []
    groups = {}
    for r in recs:
        groups.setdefault((r["Dataset"], r["Kind"], r["Type"]), []).append(r)
    for (d, k, t), rs in groups.items():
        cat = catalogue[catalogue["Dataset"] == d]
        all_l1 = sorted(cat["L1"].unique())
        l2_of = cat.groupby("L1")["L2"].nunique().to_dict()
        ch_of = cat.groupby("L2")["Channel"].nunique().to_dict()
        n = len(rs)
        scale = scales.get(d, np.nan)
        base = {"Dataset": d, "Kind": k, "Type": t}

        # Start shares at both levels, ties split equally.
        for level, field in (("subsystem", "start_l1"), ("group", "start_l2")):
            w = {}
            for r in rs:
                for u in r[field]:
                    w[u] = w.get(u, 0.0) + 1.0 / len(r[field])
            for u, v in sorted(w.items(), key=lambda x: -x[1]):
                start_rows.append({**base, "Level": level, "Unit": u, "Share": v / n,
                                   "Incidents": n})

        # Level 1 transitions from the starting subsystem to the reached ones.
        sw, rw, dl = {}, {}, {}
        for r in rs:
            ws = 1.0 / len(r["start_l1"])
            for s in r["start_l1"]:
                sw[s] = sw.get(s, 0.0) + ws
                for u, lag in r["l1_first"].items():
                    if u in r["start_l1"]:
                        continue
                    rw[(s, u)] = rw.get((s, u), 0.0) + ws
                    dl.setdefault((s, u), []).append(lag)
            for u, lag in r["l1_first"].items():
                if u not in r["start_l1"]:
                    delay_rows.append({**base, "Incident": r["Incident"], "Reached": u,
                                       "Delay (s)": lag, "Delay (scaled)": lag / scale})
        for s in sorted(sw):
            stay = sum(1.0 / len(r["start_l1"]) for r in rs
                       if s in r["start_l1"] and len(r["l1_first"]) == len(r["start_l1"]))
            trans_rows.append({**base, "Start": s, "Reached": "(none)", "Start weight": sw[s],
                               "Probability": stay / sw[s], "Median delay (s)": np.nan,
                               "Median delay (scaled)": np.nan})
            for u in all_l1:
                if (s, u) in rw:
                    md = float(np.median(dl[(s, u)]))
                    trans_rows.append({**base, "Start": s, "Reached": u, "Start weight": sw[s],
                                       "Probability": rw[(s, u)] / sw[s],
                                       "Median delay (s)": md, "Median delay (scaled)": md / scale})

        # Spread and repetition of the group sets.
        n_l1 = np.array([len(r["l1_first"]) for r in rs])
        n_l2 = np.array([len(r["l2_first"]) for r in rs])
        n_ch = np.array([r["n_ch"] for r in rs])
        sets = pd.Series([tuple(sorted(r["l2_first"])) for r in rs])
        counts = sets.map(sets.value_counts())
        multi = n_ch > 1
        spread_rows.append({
            **base, "Incidents": n, "Multichannel": int(multi.sum()),
            "Subsystems available": len(all_l1), "Groups available": cat["L2"].nunique(),
            "Median channels": float(np.median(n_ch)),
            "Median subsystems": float(np.median(n_l1)), "Mean subsystems": float(n_l1.mean()),
            "Median groups": float(np.median(n_l2)), "Mean groups": float(n_l2.mean()),
            "Largest groups": int(n_l2.max()),
            "Share crossing subsystems": float((n_l1 > 1).mean()),
            "Share of multichannel in one group": float((n_l2[multi] == 1).mean()) if multi.any() else np.nan,
            "Distinct group sets": int(sets.nunique()),
            "Share with a repeated group set": float((counts > 1).mean()),
            "Share of the most common group set": float(counts.max() / n),
            "Share with tied start subsystems": float(np.mean([len(r["start_l1"]) > 1 for r in rs])),
            "Time scale (s)": scale,
        })

        # Level 2 inside each subsystem.
        for u in all_l1:
            touch = [r for r in rs if u in r["l1_first"]]
            if not touch:
                continue
            lit, firsts = [], []
            for r in touch:
                gs = {g: lag for g, lag in r["l2_first"].items() if r["l2_parent"][g] == u}
                lit.append(len(gs))
                m = min(gs.values())
                fs = [g for g, lag in gs.items() if lag == m]
                firsts.extend([(g, 1.0 / len(fs)) for g in fs])
            fw = {}
            for g, w in firsts:
                fw[g] = fw.get(g, 0.0) + w
            top = max(fw, key=fw.get)
            within_rows.append({
                **base, "Subsystem": u, "Incidents touching": len(touch),
                "Groups in subsystem": l2_of.get(u, np.nan),
                "Median groups lit": float(np.median(lit)),
                "Mean share of groups lit": float(np.mean(lit) / l2_of.get(u, np.nan)),
                "Share with one group lit": float(np.mean(np.array(lit) == 1)),
                "Most common first group": top,
                "Share first": fw[top] / len(touch),
                "Distinct first groups": len(fw),
            })

        # Role of each group in the chain, the basis of the shared description.
        for g in sorted(cat["L2"].unique()):
            touch = [r for r in rs if g in r["l2_first"]]
            if not touch:
                role_rows.append({**base, "Group": g, "Subsystem": g.split("/")[0],
                                  "Channels in group": ch_of.get(g, np.nan), "Touch rate": 0.0,
                                  "Start rate": np.nan, "First in own subsystem": np.nan,
                                  "Followed by later groups": np.nan, "Median delay (scaled)": np.nan,
                                  "Incidents touching": 0})
                continue
            starts = np.mean([g in r["start_l2"] for r in touch])
            own = []
            followed = []
            delays = []
            for r in touch:
                lag = r["l2_first"][g]
                sib = [v for h, v in r["l2_first"].items() if r["l2_parent"][h] == r["l2_parent"][g]]
                own.append(lag == min(sib))
                followed.append(any(v > lag for v in r["l2_first"].values()))
                delays.append(lag / scale)
            role_rows.append({
                **base, "Group": g, "Subsystem": g.split("/")[0],
                "Channels in group": ch_of.get(g, np.nan), "Touch rate": len(touch) / n,
                "Start rate": float(starts), "First in own subsystem": float(np.mean(own)),
                "Followed by later groups": float(np.mean(followed)),
                "Median delay (scaled)": float(np.median(delays)), "Incidents touching": len(touch),
            })
    return (pd.DataFrame(start_rows), pd.DataFrame(trans_rows), pd.DataFrame(spread_rows),
            pd.DataFrame(within_rows), pd.DataFrame(role_rows), pd.DataFrame(delay_rows))


def durations(ch):
    """Duration tables of the ESA incidents per mission and type."""
    rows = []
    esa = ch[ch["Dataset"].str.startswith("ESA")]
    for (d, t), g in esa.groupby(["Dataset", "Type"]):
        inc = g.groupby("Incident")["Incident duration (s)"].first()
        ratio = (g["Channel duration (s)"] / g["Incident duration (s)"]).replace([np.inf, -np.inf], np.nan)
        q = inc.quantile([0.1, 0.5, 0.9])
        multi = g.groupby("Incident")["Channel"].nunique() > 1
        gm = g[g["Incident"].isin(multi.index[multi])]
        lag0 = gm["Lag (s)"] - gm.groupby("Incident")["Lag (s)"].transform("min")
        # Both quantities are taken relative to the incident duration, so that
        # long incidents do not create a spurious association.
        frac_lag = lag0 / gm["Incident duration (s)"]
        frac_dur = gm["Channel duration (s)"] / (gm["Incident duration (s)"] - lag0)
        rho = (pd.Series(frac_lag.values).corr(pd.Series(frac_dur.values), method="spearman")
               if len(gm) > 2 else np.nan)
        inc_lag = lag0.groupby(gm["Incident"]).max()
        inc_dur = gm.groupby("Incident")["Incident duration (s)"].first()
        ok = inc_lag > 0
        rho_d = (np.corrcoef(np.log(inc_dur[ok]), np.log(inc_lag[ok]))[0, 1] if ok.sum() > 2 else np.nan)
        rows.append({
            "Dataset": d, "Type": t, "Incidents": len(inc),
            "Duration 10th percentile (s)": q.loc[0.1], "Median duration (s)": q.loc[0.5],
            "Duration 90th percentile (s)": q.loc[0.9],
            "Log10 duration spread (90th over 10th)": float(np.log10(q.loc[0.9] / max(q.loc[0.1], 1e-9))),
            "Median channel duration over incident duration": float(ratio.median()),
            "Share of channels lasting the whole incident": float((ratio > 0.95).mean()),
            "Spearman relative lag versus relative channel duration": float(rho) if rho == rho else np.nan,
            "Correlation of log incident duration and log largest lag": float(rho_d),
        })
    return pd.DataFrame(rows)


def control_difference(spread, start):
    """Difference between event and control incidents in the spread tables."""
    rows = []
    cols = ["Median groups", "Mean groups", "Mean subsystems", "Share crossing subsystems",
            "Share of multichannel in one group", "Share with tied start subsystems"]
    for d in ("CATS", "ALFA", "RflyMAD"):
        ev = spread[(spread["Dataset"] == d) & (spread["Kind"] == "event")]
        co = spread[(spread["Dataset"] == d) & (spread["Kind"] == "control")]
        if ev.empty or co.empty:
            continue
        for c in ["Incidents", "Multichannel"] + cols:
            rows.append({"Dataset": d, "Quantity": c, "Fault": ev[c].iloc[0], "Control": co[c].iloc[0],
                         "Fault minus control": ev[c].iloc[0] - co[c].iloc[0]})
        s = start[(start["Dataset"] == d) & (start["Level"] == "subsystem")]
        for u in sorted(s["Unit"].unique()):
            fe = s[(s["Kind"] == "event") & (s["Unit"] == u)]["Share"].sum()
            fc = s[(s["Kind"] == "control") & (s["Unit"] == u)]["Share"].sum()
            rows.append({"Dataset": d, "Quantity": f"Start share {u}", "Fault": fe, "Control": fc,
                         "Fault minus control": fe - fc})
    return pd.DataFrame(rows)


def short(u):
    """Short label of a unit name for the figures."""
    return u.replace("subsystem_", "sub ").replace("/group ", " g")


def figure(d, t, recs, start, trans, delays, catalogue):
    """Figure of the development of the incidents of one dataset and type."""
    ev = [r for r in recs if r["Dataset"] == d and r["Type"] == t and r["Kind"] == "event"]
    co = [r for r in recs if r["Dataset"] == d and r["Type"] == t and r["Kind"] == "control"]
    if len(ev) < 8:
        return None
    units = sorted(catalogue[catalogue["Dataset"] == d]["L1"].unique())
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    title = f"{d}, {t.lower() if t != 'All faults' else 'all faults'}: {len(ev)} incidents"
    if co:
        title += f" (control: {len(co)})"
    fig.suptitle(title, fontsize=12)

    # (a) starting subsystem.
    a = ax[0, 0]
    x = np.arange(len(units))
    for i, (kind, col) in enumerate((("event", EVENT_COLOR), ("control", CONTROL_COLOR))):
        s = start[(start["Dataset"] == d) & (start["Type"] == t) & (start["Kind"] == kind)
                  & (start["Level"] == "subsystem")].set_index("Unit")["Share"]
        if s.empty:
            continue
        a.bar(x + (i - 0.5) * 0.38 if co else x, [s.get(u, 0.0) for u in units],
              width=0.36 if co else 0.6, color=col, label="fault" if kind == "event" else "control")
    a.set_xticks(x)
    a.set_xticklabels([short(u) for u in units], rotation=30, ha="right", fontsize=8)
    a.set_ylabel("Share of incidents")
    a.set_title("(a) Starting subsystem", fontsize=10, loc="left")
    if co:
        a.legend(frameon=False, fontsize=8)

    # (b) probability of reaching each subsystem given the start.
    b = ax[0, 1]
    tr = trans[(trans["Dataset"] == d) & (trans["Type"] == t) & (trans["Kind"] == "event")]
    cols = units + ["(none)"]
    mat = np.full((len(units), len(cols)), np.nan)
    for _, r in tr.iterrows():
        mat[units.index(r["Start"]), cols.index(r["Reached"])] = r["Probability"]
    keep = [i for i, u in enumerate(units) if not np.all(np.isnan(mat[i]))]
    mat = mat[keep]
    im = b.imshow(np.nan_to_num(mat), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]) and mat[i, j] >= 0.005:
                b.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                       color="white" if mat[i, j] > 0.6 else "#222222")
    b.set_xticks(range(len(cols)))
    b.set_xticklabels([short(c) if c != "(none)" else "none" for c in cols], rotation=30, ha="right", fontsize=8)
    b.set_yticks(range(len(keep)))
    b.set_yticklabels([short(units[i]) for i in keep], fontsize=8)
    b.set_xlabel("Reached subsystem")
    b.set_ylabel("Starting subsystem")
    b.set_title("(b) Probability of reaching a subsystem", fontsize=10, loc="left")
    fig.colorbar(im, ax=b, fraction=0.046, pad=0.04)

    # (c) number of groups touched.
    c = ax[1, 0]
    nmax = max(len(r["l2_first"]) for r in ev + co)
    bins = np.arange(1, nmax + 1)
    for i, (rs, col, lab) in enumerate(((ev, EVENT_COLOR, "fault"), (co, CONTROL_COLOR, "control"))):
        if not rs:
            continue
        v = np.array([len(r["l2_first"]) for r in rs])
        h = np.array([(v == k).mean() for k in bins])
        c.bar(bins + (i - 0.5) * 0.38 if co else bins, h, width=0.36 if co else 0.7, color=col, label=lab)
    c.set_xlabel("Groups touched by the incident")
    c.set_ylabel("Share of incidents")
    c.set_title("(c) Spread over groups", fontsize=10, loc="left")
    if co:
        c.legend(frameon=False, fontsize=8)

    # (d) delay to each reached subsystem in dataset time units.
    e = ax[1, 1]
    for kind, col, lab in (("event", EVENT_COLOR, "fault"), ("control", CONTROL_COLOR, "control")):
        v = delays[(delays["Dataset"] == d) & (delays["Type"] == t) & (delays["Kind"] == kind)]["Delay (scaled)"]
        v = np.sort(v[v > 0].values)
        if len(v) == 0:
            continue
        e.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=col, lw=2, label=f"{lab} ({len(v)})")
    e.set_xscale("log")
    e.set_xlabel("Delay to reached subsystem / dataset time unit")
    e.set_ylabel("Cumulative share")
    e.set_title("(d) Delay to reached subsystems", fontsize=10, loc="left")
    if e.get_lines():
        e.legend(frameon=False, fontsize=8)
    else:
        e.text(0.5, 0.5, "no incident reaches a second subsystem", ha="center", va="center",
               transform=e.transAxes, fontsize=9)
    for axx in ax.ravel():
        for sp in ("top", "right"):
            axx.spines[sp].set_visible(False)
    fig.tight_layout()
    name = f"fig_macro_{d.replace(' ', '_').lower()}_{t.replace(' ', '_').lower()}.png"
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    return name


def main():
    """Build every table and figure of the macroscopic map."""
    os.makedirs(OUT, exist_ok=True)
    esa = load_esa()
    other, cat_other, totals = load_other()
    ch = pd.concat([esa, other], ignore_index=True)
    catalogue = pd.concat([esa_catalogue(), cat_other], ignore_index=True)
    scales = time_scales(ch)
    recs = incident_records(ch)
    start, trans, spread, within, roles, delays = analyse(recs, catalogue, scales)
    dur = durations(ch)
    ctrl = control_difference(spread, start)

    write_csv(ch, "channel_table.csv")
    write_csv(catalogue, "unit_catalogue.csv")
    write_csv(totals, "incidents_in_propagation_table.csv")
    write_csv(start, "start_share.csv")
    write_csv(trans, "transitions_subsystem.csv")
    write_csv(spread, "spread.csv")
    write_csv(within, "within_subsystem.csv")
    write_csv(roles, "group_roles.csv")
    write_csv(delays, "delays_subsystem.csv")
    write_csv(dur, "durations.csv")
    write_csv(ctrl, "control_difference.csv")

    figs = []
    for (d, t), _ in spread.groupby(["Dataset", "Type"]):
        f = figure(d, t, recs, start, trans, delays, catalogue)
        if f:
            figs.append(f)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(spread.drop(columns=["Kind"]).assign(Kind=spread["Kind"]).to_string())
    print(dur.to_string())
    print(ctrl.to_string())
    print("figures:", figs)


if __name__ == "__main__":
    main()
