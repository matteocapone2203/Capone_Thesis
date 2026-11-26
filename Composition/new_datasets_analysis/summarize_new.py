"""Summary tables and figures of the classification of the new datasets.

Inputs: cache/<dataset>_events.csv written by the four classification scripts, their totals
tables, and the NASA tables of BaselineStudy/dataset_analysis for comparison.
"""
import glob
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import scipy.io as sio  # noqa: E402

from new_common import CACHE, CLASS_COLORS, EXT, FIGURES, TABLES, contiguous, write_table  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OLD = os.path.join(os.path.dirname(os.path.dirname(TABLES)), "dataset_analysis", "tables")
SHOWN = ["Bias", "Drifting", "Erratic_Behavior", "Spikes", "Unclassified"]
NAMES = {"cats": "CATS", "metropt": "MetroPT-3", "marine": "Marine Engine Fault", "alfa": "ALFA"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6})


def load_events():
    """Event tables of every dataset."""
    ev = {k: pd.read_csv(os.path.join(CACHE, f"{k}_events.csv")) for k in NAMES}
    for k in ev:
        ev[k]["Event"] = ev[k]["Event"].astype(str)
    return ev


def main_unit(k, e):
    """Channel-events that stand for the labeled fault: the root-cause channel for CATS."""
    return e[e["Role"] == "root cause"] if k == "cats" else e


def totals():
    """Totals of every dataset in one table."""
    rows = []
    for k, name in NAMES.items():
        t = pd.read_csv(os.path.join(TABLES, f"{k}_totals.csv")).iloc[0]
        ts = t.get("Timestamps", t.get("Timestamps (navigation)"))
        pts = t.get("Points (all channels)", t.get("Points (classified channels)"))
        rows.append({"Dataset": name, "Sector": t["Sector"], "Sampling": t["Sampling"], "Timestamps": ts,
                     "Channels": t.get("Channels", t.get("Channels classified")), "Points": pts,
                     "Labeled timestamps": t["Labeled timestamps"], "Labeled share": t["Labeled share"],
                     "Events": t["Events"]})
    nasa = pd.read_csv(os.path.join(OLD, "nasa_totals.csv"))
    nasa = nasa[nasa["Spacecraft"] == "All"].iloc[0]
    rows.append({"Dataset": "NASA SMAP/MSL (reference)", "Sector": "space", "Sampling": "1 min",
                 "Timestamps": nasa["Total samples"], "Channels": nasa["Channels"],
                 "Points": nasa["Total samples"], "Labeled timestamps": nasa["Labeled points"],
                 "Labeled share": nasa["Labeled share of all"], "Events": nasa["Events"]})
    write_table(pd.DataFrame(rows), "new_totals", "New datasets: size, labeled share and events",
                "Points = timestamps times channels (NASA: telemetry column only). ALFA: the seven "
                "navigation channels that are classified. MetroPT-3 has no label column; its labeled part "
                "is the four reported leaks.")


def class_tables(ev):
    """Class counts of the main channels of every dataset."""
    rows = []
    for k, name in NAMES.items():
        e = main_unit(k, ev[k])
        for c in SHOWN:
            rows.append({"Dataset": name, "Class": c, "Original rule": int((e["ClassOriginal"] == c).sum()),
                         "Corrected rule": int((e["Class"] == c).sum())})
    nasa = pd.read_csv(os.path.join(OLD, "nasa_classes_original_vs_corrected.csv"))
    for c in SHOWN:
        r = nasa[nasa["Class"] == c]
        rows.append({"Dataset": "NASA SMAP/MSL (reference)", "Class": c,
                     "Original rule": int(r["Events, original rule"].iloc[0]),
                     "Corrected rule": int(r["Events, corrected rule"].iloc[0])})
    t = pd.DataFrame(rows)
    tot = t.groupby("Dataset", sort=False)[["Original rule", "Corrected rule"]].transform("sum")
    t["Corrected share"] = t["Corrected rule"] / tot["Corrected rule"]
    write_table(t, "new_classes_original_vs_corrected",
                "Fault class of every channel-event, original and corrected rule",
                "Unit: one labeled event in one channel. CATS: the root-cause channel only. MetroPT-3: 4 leaks "
                "times 7 analogue channels. Marine: 13 runs times the channels with data. ALFA: 36 failure "
                "flights times 7 navigation channels. NASA: one channel per event. The original rule has no "
                "Unclassified outcome.")
    return t


def label_vs_class(ev):
    """Original labels against the assigned classes."""
    out = []
    for k, name in NAMES.items():
        e = main_unit(k, ev[k])
        ct = pd.crosstab(e["EventType"], e["Class"]).reindex(columns=SHOWN, fill_value=0)
        # Numbered CATS categories are ordered by number, other labels alphabetically.
        order = sorted(ct.index, key=lambda v: (int(v.split()[-1]) if str(v).startswith("category ") else 0, str(v)))
        ct = ct.loc[order]
        ct.insert(0, "Channel-events", ct.sum(axis=1))
        ct["Share with a class"] = 1 - ct["Unclassified"] / ct["Channel-events"]
        ct = ct.reset_index().rename(columns={"EventType": "Dataset label"})
        ct.insert(0, "Dataset", name)
        out.append(ct)
    t = pd.concat(out, ignore_index=True)
    write_table(t, "new_label_vs_class", "Dataset label against corrected class (channel-events)",
                "CATS categories are numbered only. Marine and ALFA labels name the fault of the system, "
                "not of a sensor.")
    return t


def event_level(ev):
    """Per event: channels with a class and the most frequent class among them."""
    out, chans = [], []
    for k, name in NAMES.items():
        e = ev[k]
        e = e.assign(Visible=e["Class"] != "Unclassified")
        for eid, g in e.groupby("Event", sort=False):
            vis = g[g["Visible"]]
            top = vis["Class"].value_counts()
            out.append({"Dataset": name, "Event": eid, "EventType": g["EventType"].iloc[0],
                        "Channels": len(g), "Channels with a class": len(vis),
                        "Share": len(vis) / len(g), "Main class": top.index[0] if len(top) else "Unclassified",
                        "Distinct classes": int(vis["Class"].nunique())})
        if k in ("marine", "alfa"):
            r = e.groupby(["EventType", "Channel"])["Visible"].mean().reset_index()
            r = r.sort_values(["EventType", "Visible"], ascending=[True, False]).groupby("EventType").head(5)
            r.insert(0, "Dataset", name)
            chans.append(r.rename(columns={"EventType": "Fault", "Visible": "Share of runs with a class"}))
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(CACHE, "event_level.csv"), index=False, lineterminator="\n")
    s = t.groupby("Dataset", sort=False).agg(
        Events=("Event", "size"), Channels=("Channels", "median"),
        MedianChannelsWithClass=("Channels with a class", "median"),
        EventsWithNoChannel=("Channels with a class", lambda v: int((v == 0).sum())),
        EventsWithOneChannel=("Channels with a class", lambda v: int((v == 1).sum())),
        EventsWithTwoOrMoreClasses=("Distinct classes", lambda v: int((v >= 2).sum()))).reset_index()
    write_table(s, "new_cross_channel", "How many channels show each event",
                "A channel shows the event when the corrected rule gives it a class. CATS: the 10 telemetry "
                "channels, so a value of 1 means the root-cause channel alone.")
    mc = pd.crosstab(t["Dataset"], t["Main class"]).reindex(columns=SHOWN, fill_value=0).reset_index()
    write_table(mc, "new_event_main_class", "Most frequent class among the channels that show the event",
                "Unclassified: no channel shows the event.")
    write_table(pd.concat(chans, ignore_index=True), "new_channels_by_fault",
                "Marine and ALFA: the five channels that most often show each fault")
    return t


def onset_tables():
    """Onset position tables of the Marine runs and ALFA flights."""
    m = pd.read_csv(os.path.join(TABLES, "marine_runs.csv"))
    a = pd.read_csv(os.path.join(TABLES, "alfa_flights.csv"))
    a = a[a["Onset_s"].notna()]
    rows = [{"Dataset": "Marine Engine Fault", "Runs": int(m["Onset row"].notna().sum()),
             "Median onset share of record": m["Onset share of run"].median(),
             "Min onset share": m["Onset share of run"].min(), "Max onset share": m["Onset share of run"].max(),
             "Median samples after onset": float((m["Rows"] - m["Onset row"]).median())},
            {"Dataset": "ALFA", "Runs": len(a),
             "Median onset share of record": (a["Onset_s"] / a["Duration_s"]).median(),
             "Min onset share": (a["Onset_s"] / a["Duration_s"]).min(),
             "Max onset share": (a["Onset_s"] / a["Duration_s"]).max(),
             "Median samples after onset": float((a["After onset_s"] * a["Rate_Hz"]).median())}]
    write_table(pd.DataFrame(rows), "new_onset_position", "Marine and ALFA: where the fault starts in each record",
                "One fault per record, lasting to its end. Arrival laws cannot be estimated from one onset per run.")


# ----------------------------------------------------------------------------- figures

def fig_classes(t):
    """Figure of the class shares per dataset."""
    ds = list(t["Dataset"].unique())
    fig, axs = plt.subplots(1, len(ds), figsize=(2.6 * len(ds), 2.8), sharey=False)
    for ax, d in zip(axs, ds):
        g = t[t["Dataset"] == d].set_index("Class").reindex(SHOWN)
        x = np.arange(len(SHOWN))
        ax.bar(x - 0.2, g["Original rule"], 0.38, color="#c9c9c9", label="original rule")
        ax.bar(x + 0.2, g["Corrected rule"], 0.38, color=[CLASS_COLORS[c] for c in SHOWN], label="corrected rule")
        ax.set_xticks(x, ["Bias", "Drift", "Erratic", "Spikes", "Uncl."], rotation=35, ha="right", fontsize=8)
        ax.set_title(d.replace(" (reference)", "\n(reference)"), fontsize=9)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("channel-events")
    axs[0].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.12), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_new_classes.png"), dpi=200)
    plt.close(fig)


def fig_label_vs_class(lv):
    """Figure of the original labels against the assigned classes."""
    ds = list(lv["Dataset"].unique())
    fig, axs = plt.subplots(len(ds), 1, figsize=(7.5, 1.0 + 0.32 * len(lv)),
                            gridspec_kw={"height_ratios": [max(1, (lv["Dataset"] == d).sum()) for d in ds]})
    for ax, d in zip(axs, ds):
        g = lv[lv["Dataset"] == d].iloc[::-1]
        left = np.zeros(len(g))
        for c in SHOWN:
            share = g[c] / g["Channel-events"]
            ax.barh(np.arange(len(g)), share, left=left, color=CLASS_COLORS[c], edgecolor="white",
                    linewidth=0.8, label=c.replace("_", " "))
            left += share.to_numpy()
        ax.set_yticks(np.arange(len(g)), [f"{a} ({n})" for a, n in zip(g["Dataset label"], g["Channel-events"])],
                      fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_title(d, fontsize=9, loc="left")
        ax.grid(axis="y", visible=False)
    axs[-1].set_xlabel("share of channel-events")
    axs[0].legend(ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0, 1.25), loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_new_label_vs_class.png"), dpi=200)
    plt.close(fig)


def load_cats():
    """CATS telemetry as a table with named columns."""
    m = sio.loadmat(os.path.join(CACHE, "cats_data.mat"))
    names = [str(n[0]) if not isinstance(n, str) else n for n in m["numeric_names"].ravel()]
    return pd.DataFrame(m["X"], columns=names)


def fig_cats(ev, cats):
    """Figure of the CATS events by category and channel role."""
    e = ev["cats"]
    root = e[e["Role"] == "root cause"].copy()
    root["Category"] = root["EventType"].str.replace("category ", "").astype(int)
    day = root["Start"] / 86400
    # Timeline: onset day against category, coloured by the corrected class of the root-cause channel.
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    for c in SHOWN:
        s = root["Class"] == c
        ax.scatter(day[s], root["Category"][s], s=14, color=CLASS_COLORS[c], label=c.replace("_", " "),
                   edgecolor="white", linewidth=0.4)
    ax.axvline(root["Start"].min() / 86400, color="#999999", lw=0.8, ls="--")
    ax.set_xlabel("day from the start of the series")
    ax.set_ylabel("category")
    ax.set_yticks(range(1, 14))
    ax.set_xlim(0, 5_000_000 / 86400)
    ax.legend(ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0, 1.02), loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_cats_timeline.png"), dpi=200)
    plt.close(fig)

    # Quiet time between events and durations.
    s = np.sort(root["Start"].to_numpy())
    en = root.set_index("Start").loc[s, "End"].to_numpy()
    quiet = (s[1:] - en[:-1] - 1) / 3600
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 2.6))
    axs[0].hist(quiet, bins=30, color="#4c78a8", edgecolor="white")
    xx = np.linspace(0, quiet.max(), 200)
    w = (quiet.max() - quiet.min()) / 30
    axs[0].plot(xx, len(quiet) * w * np.exp(-xx / quiet.mean()) / quiet.mean(), color="#333333", lw=1.2,
                label="exponential, same mean")
    axs[0].set_xlabel("quiet time between events (h)")
    axs[0].set_ylabel("count")
    axs[0].legend(frameon=False, fontsize=8)
    d, c = np.unique(root["Length"], return_counts=True)
    axs[1].bar([str(v) for v in d], c, color="#4c78a8")
    axs[1].set_xlabel("event duration (s)")
    axs[1].grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_cats_gaps_durations.png"), dpi=200)
    plt.close(fig)

    # One event per category: root-cause and affected channel, event shaded.
    fig, axs = plt.subplots(5, 3, figsize=(7.5, 9.0))
    axs = axs.ravel()
    aff = e[e["Role"] == "affected"].set_index("Event")
    for i, cat in enumerate(range(1, 14)):
        g = root[root["Category"] == cat].sort_values("Length")
        r = g.iloc[len(g) // 2]
        L = int(r["Length"])
        a, b = max(0, int(r["Start"]) - L), min(len(cats), int(r["End"]) + L + 1)
        tt = np.arange(a, b) - int(r["Start"])
        ax = axs[i]
        ax.plot(tt, cats[r["Channel"]].to_numpy()[a:b], color="#1f1f1f", lw=0.9, label="root cause")
        ax2 = ax.twinx()
        ac = aff.loc[r["Event"], "Channel"]
        ax2.plot(tt, cats[ac].to_numpy()[a:b], color="#9c9c9c", lw=0.8)
        ax2.set_yticks([])
        ax2.spines[["top", "right"]].set_visible(False)
        ax.axvspan(0, L - 1, color=CLASS_COLORS[r["Class"]], alpha=0.15, lw=0)
        ax.set_title(f"category {cat}: {r['Channel']} / {ac}\n{r['Class'].replace('_', ' ')}", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axs[13:]:
        ax.axis("off")
    axs[13].text(0, 0.6, "black: root-cause channel (left scale)\ngrey: affected channel (own scale)\n"
                 "shading: event, coloured by the corrected\nclass of the root-cause channel\n"
                 "x: seconds from the onset", fontsize=8, va="top")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_cats_categories.png"), dpi=200)
    plt.close(fig)


def signal(k, r, cats):
    """Signal of one channel-event row, for the example figure."""
    if k == "cats":
        return cats[r["Channel"]].to_numpy()
    if k == "metropt":
        p = os.path.join(EXT, "MetroPT3", "extracted_metropt3", "MetroPT3(AirCompressor).csv")
        return pd.read_csv(p, usecols=[r["Channel"]])[r["Channel"]].to_numpy(dtype=float)
    if k == "marine":
        root = os.path.join(EXT, "Marine_Engine_Fault", "extracted_Marine_Engine_Fault_Data_v1",
                            "Marine_Engine_Fault_Data")
        f = glob.glob(os.path.join(root, "*", r["Event"] + ".csv"))[0]
        d = pd.read_csv(f, header=0, skiprows=[1, 2], low_memory=False)
        return contiguous(pd.to_numeric(d[r["Channel"]], errors="coerce").to_numpy())[0]
    topic = {"roll": ("nav_info-roll", "field.measured"), "pitch": ("nav_info-pitch", "field.measured"),
             "yaw": ("nav_info-yaw", "field.measured"), "airspeed": ("nav_info-airspeed", "field.measured"),
             "altitude error": ("nav_info-errors", "field.alt_error"),
             "airspeed error": ("nav_info-errors", "field.aspd_error"),
             "cross-track error": ("nav_info-errors", "field.xtrack_error")}[r["Channel"]]
    f = glob.glob(os.path.join(EXT, "ALFA", "extracted_processed", "processed", r["Event"],
                               f"*mavros-{topic[0]}.csv"))[0]
    return contiguous(pd.read_csv(f)[topic[1]].to_numpy())[0]


def fig_examples(ev, cats):
    """Figure of example events per dataset and class."""
    cls = ["Bias", "Drifting", "Erratic_Behavior", "Spikes", "Unclassified"]
    fig, axs = plt.subplots(len(NAMES), len(cls), figsize=(10, 7.2))
    for i, (k, name) in enumerate(NAMES.items()):
        e = main_unit(k, ev[k])
        for j, c in enumerate(cls):
            ax = axs[i, j]
            g = e[e["Class"] == c].sort_values("ShiftOverScale")
            if j == 0:
                ax.set_ylabel(name, fontsize=9)
            if i == 0:
                ax.set_title(c.replace("_", " "), fontsize=9)
            if len(g) == 0:
                ax.text(0.5, 0.5, "none", ha="center", va="center", transform=ax.transAxes, color="#777777")
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            r = g.iloc[len(g) // 2]
            x = signal(k, r, cats)
            s, en = int(r["Start"]), int(r["End"])
            L = en - s + 1
            a, b = max(0, s - L), min(len(x), en + L + 1)
            ax.plot(np.arange(a, b) - s, x[a:b], color="#1f1f1f", lw=0.7)
            ax.axvspan(0, L - 1, color=CLASS_COLORS[c], alpha=0.18, lw=0)
            ax.set_xlabel(f"{r['Channel']}, {str(r['EventType'])[:18]}", fontsize=7)
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_new_examples.png"), dpi=200)
    plt.close(fig)


def main():
    """Write every summary table and figure."""
    ev = load_events()
    totals()
    t = class_tables(ev)
    lv = label_vs_class(ev)
    el = event_level(ev)
    onset_tables()
    fig_classes(t)
    fig_label_vs_class(lv)
    cats = load_cats()
    fig_cats(ev, cats)
    fig_examples(ev, cats)
    print(t.to_string())
    print(pd.read_csv(os.path.join(TABLES, "new_cross_channel.csv")).to_string())
    print(pd.read_csv(os.path.join(TABLES, "new_event_main_class.csv")).to_string())


if __name__ == "__main__":
    main()
