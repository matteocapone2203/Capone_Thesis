"""ESA-ADB missions 1-3: how fault events spread over channels.

For the fault events (categories Anomaly and Rare Event) the script measures the number of
channels per event, the channel-by-channel co-occurrence (counts and Jaccard index), the
confinement of events to one subsystem or one channel group against random channel draws,
the delay between the onsets of the channels of one event, and the overlap in time between
distinct events. Every quantity is computed on the original labels and on the corrected
view of the relabel study (only the (event, channel) pairs with a visible anchored window).
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import FIGURES, NS, TABLES, describe, write_table  # noqa: E402
from esa_common import FAULTS, channel_steps, load_mission  # noqa: E402

RNG = np.random.default_rng(20261103)
N_DRAWS = 500
LABEL_SETS = {"original": False, "corrected (visible pairs)": True}


def event_channels(rows, visible_only):
    """Map fault event ID -> sorted list of channels, from the label rows."""
    r = rows[rows["Category"].isin(FAULTS) & rows["Channel"].notna()]
    if visible_only:
        r = r[r["PairVisible"]]
    return r.groupby("ID")["Channel"].apply(lambda s: sorted(set(s))).to_dict()


def incidence(ev_ch, chans):
    """Boolean events-by-channels matrix in the channel order of chans."""
    pos = dict(zip(chans["Channel"], chans["pos"]))
    ids = list(ev_ch)
    x = np.zeros((len(ids), len(chans)), dtype=np.int64)
    for i, e in enumerate(ids):
        for c in ev_ch[e]:
            x[i, pos[c]] = 1
    return ids, x


def cooccurrence(m, label_set, ev_ch, chans, ev):
    """Co-occurrence counts and Jaccard matrix; most frequent channel pairs."""
    ids, x = incidence(ev_ch, chans)
    c = x.T @ x
    n = np.diag(c)
    union = n[:, None] + n[None, :] - c
    with np.errstate(invalid="ignore", divide="ignore"):
        jac = np.where(union > 0, c / union, np.nan)
    tag = "original" if label_set == "original" else "corrected"
    names = chans["Channel"].tolist()
    pd.DataFrame(c, index=names, columns=names).to_csv(
        os.path.join(TABLES, f"esa_cooccurrence_counts_mission{m}_{tag}.csv"), encoding="utf-8", lineterminator="\n")
    pd.DataFrame(jac, index=names, columns=names).to_csv(
        os.path.join(TABLES, f"esa_cooccurrence_jaccard_mission{m}_{tag}.csv"), encoding="utf-8",
        lineterminator="\n", float_format="%.4f")
    iu = np.triu_indices(len(names), 1)
    pairs = pd.DataFrame({"a": iu[0], "b": iu[1], "Events together": c[iu], "Jaccard": jac[iu]})
    pairs = pairs[pairs["Events together"] > 0]
    sub = chans["Subsystem"].to_numpy()
    grp = chans["Group"].to_numpy()
    pairs["Same subsystem"] = sub[pairs["a"]] == sub[pairs["b"]]
    pairs["Same group"] = grp[pairs["a"]] == grp[pairs["b"]]
    summary = {
        "Mission": m, "Label set": label_set, "Fault events with channels": len(ids),
        "Channels with at least one fault event": int((n > 0).sum()),
        "Channel pairs ever together": len(pairs),
        "Pairs together in 5+ events": int((pairs["Events together"] >= 5).sum()),
        "Pairs with Jaccard >= 0.5 (5+ events)": int(((pairs["Jaccard"] >= 0.5) & (pairs["Events together"] >= 5)).sum()),
        "Share of those pairs in the same subsystem": float(
            pairs.loc[(pairs["Jaccard"] >= 0.5) & (pairs["Events together"] >= 5), "Same subsystem"].mean())
        if ((pairs["Jaccard"] >= 0.5) & (pairs["Events together"] >= 5)).any() else np.nan,
        "Share of those pairs in the same group": float(
            pairs.loc[(pairs["Jaccard"] >= 0.5) & (pairs["Events together"] >= 5), "Same group"].mean())
        if ((pairs["Jaccard"] >= 0.5) & (pairs["Events together"] >= 5)).any() else np.nan,
        "Share of all pairs in the same subsystem (reference)": float(
            np.mean(sub[iu[0]] == sub[iu[1]])),
        "Share of all pairs in the same group (reference)": float(np.mean(grp[iu[0]] == grp[iu[1]])),
    }
    top = pairs.sort_values(["Events together", "Jaccard"], ascending=False).head(15).copy()
    top.insert(0, "Label set", label_set)
    top.insert(0, "Mission", m)
    top["Channel A"] = [names[i] for i in top["a"]]
    top["Channel B"] = [names[i] for i in top["b"]]
    top["Subsystem A"] = sub[top["a"]]
    top["Subsystem B"] = sub[top["b"]]
    top["Group A"] = grp[top["a"]]
    top["Group B"] = grp[top["b"]]
    top = top[["Mission", "Label set", "Channel A", "Channel B", "Subsystem A", "Subsystem B", "Group A",
               "Group B", "Events together", "Jaccard"]]
    return summary, top, jac, n


def confinement(m, label_set, ev_ch, chans):
    """Share of multivariate events inside one subsystem or one group, against random draws."""
    sub = dict(zip(chans["Channel"], chans["Subsystem"]))
    grp = dict(zip(chans["Channel"], chans["Group"]))
    names = chans["Channel"].to_numpy()
    freq = pd.Series([c for v in ev_ch.values() for c in v]).value_counts()
    p_w = np.array([freq.get(c, 0) for c in names], dtype=float)
    p_w /= p_w.sum()
    sub_arr = chans["Subsystem"].to_numpy()
    grp_arr = chans["Group"].to_numpy()
    multi = {e: v for e, v in ev_ch.items() if len(v) >= 2}
    obs_s = np.mean([len({sub[c] for c in v}) == 1 for v in multi.values()])
    obs_g = np.mean([len({grp[c] for c in v}) == 1 for v in multi.values()])
    n_sub = [len({sub[c] for c in v}) for v in multi.values()]
    exp = {"uniform": [0.0, 0.0], "weighted": [0.0, 0.0]}
    n_nonzero = int((p_w > 0).sum())
    for v in multi.values():
        k = len(v)
        for mode in exp:
            hs = hg = 0
            for _ in range(N_DRAWS):
                if mode == "uniform":
                    idx = RNG.choice(len(names), size=k, replace=False)
                else:
                    if k > n_nonzero:
                        continue
                    idx = RNG.choice(len(names), size=k, replace=False, p=p_w)
                hs += len(set(sub_arr[idx])) == 1
                hg += len(set(grp_arr[idx])) == 1
            exp[mode][0] += hs / N_DRAWS
            exp[mode][1] += hg / N_DRAWS
    nm = len(multi)
    return {"Mission": m, "Label set": label_set, "Events with 2+ channels": nm,
            "Median subsystems per event": float(np.median(n_sub)) if nm else np.nan,
            "Observed share in one subsystem": float(obs_s) if nm else np.nan,
            "Random channels: share in one subsystem": exp["uniform"][0] / nm if nm else np.nan,
            "Frequency-weighted channels: share in one subsystem": exp["weighted"][0] / nm if nm else np.nan,
            "Observed share in one group": float(obs_g) if nm else np.nan,
            "Random channels: share in one group": exp["uniform"][1] / nm if nm else np.nan,
            "Frequency-weighted channels: share in one group": exp["weighted"][1] / nm if nm else np.nan}


def subsystem_pairs(m, label_set, ev_ch, chans):
    """Events touching each pair of subsystems (diagonal: events touching the subsystem)."""
    sub = dict(zip(chans["Channel"], chans["Subsystem"]))
    names = sorted(chans["Subsystem"].unique(), key=lambda s: int(s.split("_")[1]))
    idx = {s: i for i, s in enumerate(names)}
    c = np.zeros((len(names), len(names)), dtype=int)
    for v in ev_ch.values():
        ss = sorted({idx[sub[x]] for x in v})
        for a in ss:
            for b in ss:
                c[a, b] += 1
    out = []
    for i, a in enumerate(names):
        row = {"Mission": m, "Label set": label_set, "Subsystem": a}
        row.update({b: int(c[i, j]) for j, b in enumerate(names)})
        out.append(row)
    return out


def onset_lags(m, label_set, rows, ev_ch, steps, chans):
    """Spread of the per-channel onsets inside each multivariate event, compared with sampling steps."""
    r = rows[rows["Category"].isin(FAULTS) & rows["Channel"].notna()]
    if label_set != "original":
        r = r[r["PairVisible"]]
    first = r.groupby(["ID", "Channel"])["s_ns"].min()
    sub = dict(zip(chans["Channel"], chans["Subsystem"]))
    res, leaders = [], []
    for e, v in ev_ch.items():
        if len(v) < 2:
            continue
        t = first.loc[e]
        spread = (t.max() - t.min()) / NS
        coarse = max(steps.get(c, np.nan) for c in v)
        res.append({"ID": e, "spread_s": spread, "coarsest_step_s": coarse, "n": len(v)})
        if spread > coarse:
            lead = t[t == t.min()].index
            for c in v:
                leaders.append({"Subsystem": sub[c], "Leader": c in lead})
    d = pd.DataFrame(res)
    summ = {"Mission": m, "Label set": label_set, "Events with 2+ channels": len(d),
            "Share with identical onsets": float((d["spread_s"] == 0).mean()) if len(d) else np.nan,
            "Share with spread <= coarsest sampling step": float((d["spread_s"] <= d["coarsest_step_s"]).mean())
            if len(d) else np.nan,
            "Share with spread > 1 h": float((d["spread_s"] > 3600).mean()) if len(d) else np.nan}
    late = d[d["spread_s"] > d["coarsest_step_s"]]["spread_s"]
    dd = describe(late)
    summ.update({"Events with spread above the step": dd["n"], "Spread above step, median (s)": dd["median"],
                 "Spread above step, q25 (s)": dd["q25"], "Spread above step, q75 (s)": dd["q75"],
                 "Spread above step, max (s)": dd["max"]})
    lead_tab = []
    if leaders:
        ld = pd.DataFrame(leaders)
        for s, g in ld.groupby("Subsystem"):
            lead_tab.append({"Mission": m, "Label set": label_set, "Subsystem": s,
                             "Channel slots in events with spread": len(g),
                             "Slots that start first": int(g["Leader"].sum()),
                             "Share starting first": float(g["Leader"].mean())})
    return summ, lead_tab, d


def event_overlap(m, label_set, ev, ev_ch):
    """Pairs of distinct events whose time spans overlap, by category pair, and channel sharing."""
    e = ev[ev["Category"].isin(FAULTS + ("Communication Gap", "Invalid Segment"))].copy()
    if label_set != "original":
        e = e[e["Visible"] | ~e["Category"].isin(FAULTS)]
    s = e["onset_ns"].to_numpy()
    t = e["end_ns"].to_numpy()
    cat = e["Category"].to_numpy()
    ids = e["ID"].to_numpy()
    ov = (s[:, None] <= t[None, :]) & (s[None, :] <= t[:, None])
    np.fill_diagonal(ov, False)
    iu = np.triu_indices(len(e), 1)
    mask = ov[iu]
    a, b = iu[0][mask], iu[1][mask]
    out = []
    fault = np.isin(cat, FAULTS)
    n_fault = int(fault.sum())
    ov_ff = ov[np.ix_(fault, fault)]
    share_ff = float(ov_ff.any(axis=1).mean()) if n_fault else np.nan
    pairs_ff = [(i, j) for i, j in zip(a, b) if fault[i] and fault[j]]
    shared = [len(set(ev_ch.get(ids[i], [])) & set(ev_ch.get(ids[j], []))) > 0 for i, j in pairs_ff]
    nested = [(s[j] >= s[i] and t[j] <= t[i]) or (s[i] >= s[j] and t[i] <= t[j]) for i, j in pairs_ff]
    summ = {"Mission": m, "Label set": label_set, "Fault events": n_fault,
            "Fault events overlapping another fault event": int(ov_ff.any(axis=1).sum()),
            "Share": share_ff, "Overlapping fault pairs": len(pairs_ff),
            "Share of pairs sharing a channel": float(np.mean(shared)) if shared else np.nan,
            "Share of pairs where one span contains the other": float(np.mean(nested)) if nested else np.nan}
    for c1 in ("Anomaly", "Rare Event", "Communication Gap", "Invalid Segment"):
        for c2 in ("Anomaly", "Rare Event", "Communication Gap", "Invalid Segment"):
            if c2 < c1:
                continue
            k = int(np.sum(((cat[a] == c1) & (cat[b] == c2)) | ((cat[a] == c2) & (cat[b] == c1))))
            if k:
                out.append({"Mission": m, "Label set": label_set, "Category A": c1, "Category B": c2,
                            "Overlapping pairs": k})
    return summ, out


def jaccard_figure(m, jac, n, chans):
    """Heatmap of the Jaccard index between channels with fault events, ordered by subsystem."""
    keep = np.flatnonzero(n > 0)
    j = jac[np.ix_(keep, keep)]
    sub = chans["Subsystem"].to_numpy()[keep]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(np.nan_to_num(j, nan=0.0), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    edges = np.flatnonzero(sub[1:] != sub[:-1]) + 0.5
    for x in edges:
        ax.axhline(x, color="w", lw=0.8)
        ax.axvline(x, color="w", lw=0.8)
    starts = np.concatenate([[0], np.flatnonzero(sub[1:] != sub[:-1]) + 1])
    ends = np.concatenate([starts[1:], [len(sub)]])
    ax.set_xticks((starts + ends - 1) / 2)
    ax.set_xticklabels([s.replace("subsystem_", "S") for s in sub[starts]], fontsize=8)
    ax.set_yticks((starts + ends - 1) / 2)
    ax.set_yticklabels([s.replace("subsystem_", "S") for s in sub[starts]], fontsize=8)
    ax.set_xlabel("Channels with fault events, grouped by subsystem")
    ax.set_ylabel("Channels with fault events, grouped by subsystem")
    ax.set_title(f"Mission {m}: Jaccard index of fault events shared by two channels")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Jaccard index")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, f"esa_jaccard_mission{m}.png"), dpi=150)
    plt.close(fig)


def channels_per_event_figure(per_mission):
    """Histogram of the number of channels per fault event, per mission and category."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (m, ev) in zip(axes, per_mission):
        for cat, col in (("Anomaly", "#d62728"), ("Rare Event", "#1f77b4")):
            x = ev.loc[ev["Category"] == cat, "n_channels"]
            if len(x):
                bins = np.arange(0.5, max(x.max(), 2) + 1.5)
                ax.hist(x, bins=bins, alpha=0.6, color=col, label=f"{cat} ({len(x)})")
        ax.set_title(f"Mission {m}")
        ax.set_xlabel("Channels per event")
        ax.set_ylabel("Events")
        ax.legend(fontsize=7)
    fig.suptitle("ESA-ADB: number of channels labeled in each fault event (original labels)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "esa_channels_per_event.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    co_sum, tops, conf, subp, lag_sum, lead, ov_sum, ov_pairs, per_m = [], [], [], [], [], [], [], [], []
    for m in (1, 2, 3):
        rows, ev, chans, _ = load_mission(m)
        steps = channel_steps(m, chans["Channel"].tolist())
        print(f"mission {m}: steps known for {len(steps)}/{len(chans)} channels")
        per_m.append((m, ev))
        for label_set, vis in LABEL_SETS.items():
            ev_ch = event_channels(rows, vis)
            s, top, jac, n = cooccurrence(m, label_set, ev_ch, chans, ev)
            co_sum.append(s)
            tops.append(top)
            if label_set == "original" and m in (1, 2):
                jaccard_figure(m, jac, n, chans)
            conf.append(confinement(m, label_set, ev_ch, chans))
            subp += subsystem_pairs(m, label_set, ev_ch, chans)
            ls, lt, _ = onset_lags(m, label_set, rows, ev_ch, steps, chans)
            lag_sum.append(ls)
            lead += lt
            os_, op = event_overlap(m, label_set, ev, ev_ch)
            ov_sum.append(os_)
            ov_pairs += op
    note = ("Fault events = categories Anomaly and Rare Event. 'original' = all label rows; 'corrected "
            "(visible pairs)' = only the (event, channel) pairs with a visible event-anchored window in the "
            "relabel study.")
    write_table(pd.DataFrame(co_sum), "esa_cooccurrence_summary",
                "ESA-ADB: channel pairs that share fault events", note + " Jaccard index of two channels = "
                "events with both / events with at least one. Full matrices: esa_cooccurrence_*_mission*.csv.")
    write_table(pd.concat(tops, ignore_index=True), "esa_cooccurrence_top_pairs",
                "ESA-ADB: the 15 channel pairs that share the most fault events, per mission", note)
    write_table(pd.DataFrame(conf), "esa_subsystem_confinement",
                "ESA-ADB: fault events confined to one subsystem or one channel group",
                note + f" Reference: the same events with their channels drawn at random ({N_DRAWS} draws per "
                "event), either uniformly among all channels of the mission or with probability proportional "
                "to how often each channel appears in fault events.")
    write_table(pd.DataFrame(subp).fillna(0), "esa_subsystem_pairs",
                "ESA-ADB: fault events touching two subsystems (diagonal: events touching the subsystem)", note)
    write_table(pd.DataFrame(lag_sum), "esa_onset_lags",
                "ESA-ADB: delay between the first and the last channel onset inside one fault event",
                note + " Channel onset = first labeled start of the event on that channel. Spread = last "
                "channel onset - first channel onset. Coarsest step = largest median sampling step among the "
                "channels of the event.")
    write_table(pd.DataFrame(lead), "esa_onset_leaders",
                "ESA-ADB: subsystems whose channels start first in events with a spread above the sampling step",
                note)
    write_table(pd.DataFrame(ov_sum), "esa_event_overlap",
                "ESA-ADB: distinct events whose time spans overlap", note + " Span of an event = first start "
                "to last end over all its channels. In the corrected view, fault events without any visible "
                "anchored window are dropped.")
    write_table(pd.DataFrame(ov_pairs), "esa_event_overlap_by_category",
                "ESA-ADB: overlapping event pairs by category", note)
    channels_per_event_figure(per_m)
    for t in (co_sum, conf, lag_sum, ov_sum):
        print(pd.DataFrame(t).to_string())
