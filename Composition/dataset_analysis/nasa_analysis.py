"""NASA SMAP/MSL: counts, labeled points, event lengths and per-channel temporal analysis.

Sources (read only): Datasets/data/train and data/test (one .npy per channel, first column
= telemetry value), Datasets/Scripts/labeled_anomalies.csv (0-based index pairs into the test
series), relabel/Dataset_SMAP_MSL_relabel/events.csv (class of every event by the original
and by the corrected taxonomy rule). The NASA series have no timestamps: every time quantity
is expressed in samples.
"""
import ast
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import DATASETS, FIGURES, RELABEL, describe, write_table  # noqa: E402
from stats_tools import fit_durations, interarrival_stats  # noqa: E402

CLASS_COLORS = {"Bias": "#1f77b4", "Drifting": "#ff7f0e", "Erratic_Behavior": "#2ca02c",
                "Spikes": "#d62728", "Unclassified": "#7f7f7f"}


def load():
    """Per-channel lengths and the event list with both taxonomies.

    Every .npy file is one channel. labeled_anomalies.csv lists channel P-2 twice, with two
    overlapping intervals; both rows are kept as events (as in events.csv) and the labeled
    points are counted on their union. Channel T-10 has telemetry but no row in the label
    file, so it has no events. The spacecraft of a channel follows from the number of
    columns of its files (25 for SMAP, 55 for MSL) and is checked against the label file.
    """
    lab = pd.read_csv(os.path.join(DATASETS, "Scripts", "labeled_anomalies.csv"))
    ev = pd.read_csv(os.path.join(RELABEL, "Dataset_SMAP_MSL_relabel", "events.csv"))
    names = sorted(f[:-4] for f in os.listdir(os.path.join(DATASETS, "data", "test")) if f.endswith(".npy"))
    rows = []
    for ch in names:
        tr = np.load(os.path.join(DATASETS, "data", "train", f"{ch}.npy"))
        te = np.load(os.path.join(DATASETS, "data", "test", f"{ch}.npy"))
        sub = lab[lab["chan_id"] == ch]
        seq, kinds = [], []
        for _, r in sub.iterrows():
            seq += ast.literal_eval(r["anomaly_sequences"])
            kinds += [k.strip() for k in r["class"].strip("[]").split(",")]
        mask = np.zeros(len(te), dtype=bool)
        for a, b in seq:
            mask[a:b + 1] = True
        sc_cols = {25: "SMAP", 55: "MSL"}.get(te.shape[1], "unknown")
        sc_csv = sub["spacecraft"].iloc[0] if len(sub) else ""
        rows.append({"Channel": ch, "Spacecraft": sc_cols, "Spacecraft (label file)": sc_csv,
                     "Rows in label file": len(sub), "Train samples": len(tr), "Test samples": len(te),
                     "num_values (csv)": int(sub["num_values"].iloc[0]) if len(sub) else np.nan,
                     "Train NaN": int(np.isnan(tr[:, 0]).sum()), "Test NaN": int(np.isnan(te[:, 0]).sum()),
                     "Events": len(seq), "Labeled points": int(mask.sum()),
                     "Max label index": int(max(b for _, b in seq)) if seq else -1,
                     "Point events": kinds.count("point"), "Contextual events": kinds.count("contextual")})
    ch = pd.DataFrame(rows)
    ch["Labeled share of test"] = ch["Labeled points"] / ch["Test samples"]
    ev["Start0"] = ev["Start"] - 1  # 0-based index, as in labeled_anomalies.csv
    ev = ev.merge(ch[["Channel", "Spacecraft", "Test samples"]], on="Channel", how="left")
    return ch, ev


def counts_tables(ch, ev):
    """Totals per spacecraft and per class; event lengths."""
    write_table(ch, "nasa_channels", "NASA SMAP/MSL: per-channel samples and labeled points",
                "Labels: labeled_anomalies.csv (original NASA labels). Labeled points = samples of "
                "the test series inside at least one labeled interval (union). The train series carry "
                "no labels.")
    tot = []
    for sc, g in list(ch.groupby("Spacecraft")) + [("All", ch)]:
        tr, te = g["Train samples"].sum(), g["Test samples"].sum()
        lp = g["Labeled points"].sum()
        tot.append({"Spacecraft": sc, "Channels": len(g), "Channels without labels": int((g["Events"] == 0).sum()),
                    "Train samples": int(tr), "Test samples": int(te),
                    "Total samples": int(tr + te), "Labeled points": int(lp),
                    "Labeled share of test": lp / te, "Labeled share of all": lp / (tr + te),
                    "Events": int(g["Events"].sum()), "Point events": int(g["Point events"].sum()),
                    "Contextual events": int(g["Contextual events"].sum()),
                    "Channels with 1 event": int((g["Events"] == 1).sum()),
                    "Channels with 2 events": int((g["Events"] == 2).sum()),
                    "Channels with 3+ events": int((g["Events"] >= 3).sum())})
    write_table(pd.DataFrame(tot), "nasa_totals",
                "NASA SMAP/MSL: totals per spacecraft",
                "Labels: original NASA labels (labeled_anomalies.csv). Samples are telemetry points of the "
                "first column of each .npy file (the other columns encode commands).")
    lens = []
    for col, name in (("ClassOriginal", "original rule"), ("Class", "corrected rule")):
        for c, g in ev.groupby(col):
            d = describe(g["Length"])
            lens.append({"Taxonomy": name, "Class": c, **d})
    for k, g in ev.groupby("NasaKind"):
        lens.append({"Taxonomy": "NASA kind", "Class": k, **describe(g["Length"])})
    lens.append({"Taxonomy": "all", "Class": "all events", **describe(ev["Length"])})
    write_table(pd.DataFrame(lens), "nasa_event_lengths",
                "NASA SMAP/MSL: event length in samples per class",
                "Label sets: class by the original taxonomy rule, by the corrected rule, and the NASA "
                "point/contextual kind. Length = number of samples of the labeled interval.")


def temporal(ch, ev):
    """Position of events in the test series, inter-arrival within channels, duration laws."""
    ev = ev.sort_values(["Channel", "Start"]).copy()
    ev["rel_onset"] = ev["Start0"] / ev["Test samples"]
    ev["rel_end"] = (ev["End"] - 1) / ev["Test samples"]
    ks_u = stats.kstest(ev["rel_onset"], "uniform")
    pos = {"Events": len(ev), "Median relative onset": float(ev["rel_onset"].median()),
           "Share of onsets in the last half": float((ev["rel_onset"] >= 0.5).mean()),
           "Share of onsets in the last quarter": float((ev["rel_onset"] >= 0.75).mean()),
           "Share of onsets in the first quarter": float((ev["rel_onset"] < 0.25).mean()),
           "KS statistic against uniform": float(ks_u.statistic), "KS p-value": float(ks_u.pvalue)}
    for sc, g in ev.groupby("Spacecraft"):
        k = stats.kstest(g["rel_onset"], "uniform")
        pos[f"{sc}: median relative onset"] = float(g["rel_onset"].median())
        pos[f"{sc}: KS p-value"] = float(k.pvalue)
    write_table(pd.DataFrame([pos]).T.reset_index().rename(columns={"index": "Quantity", 0: "Value"}),
                "nasa_onset_position",
                "NASA SMAP/MSL: where events start inside the test series",
                "Labels: original NASA labels. Relative onset = onset index / test length (0 = start of "
                "the test series, 1 = end). Under events placed at random it is uniform on [0, 1].")
    gaps = []
    for c, g in ev.groupby("Channel"):
        # Overlapping intervals of one channel (only P-2) are merged into one occurrence.
        occ = []
        for s0, e0 in zip(g["Start0"], g["End"] - 1):
            if occ and s0 <= occ[-1][1]:
                occ[-1][1] = max(occ[-1][1], e0)
            else:
                occ.append([s0, e0])
        s = np.array([o[0] for o in occ])
        e = np.array([o[1] for o in occ])
        L = e - s + 1
        for i in range(len(occ) - 1):
            gaps.append({"Channel": c, "Onset gap (samples)": int(s[i + 1] - s[i]),
                         "Quiet gap (samples)": int(s[i + 1] - e[i]), "Duration (samples)": int(L[i])})
    gp = pd.DataFrame(gaps)
    ia = interarrival_stats(gp["Onset gap (samples)"])
    rho = stats.spearmanr(gp["Duration (samples)"], gp["Quiet gap (samples)"]) if len(gp) > 3 else None
    summ = [{"Quantity": "Channels with 2 or more separate events", "Value": int(gp["Channel"].nunique())},
            {"Quantity": "Within-channel onset gaps", "Value": ia["n_gaps"]},
            {"Quantity": "Median onset gap (samples)", "Value": ia["median"]},
            {"Quantity": "Coefficient of variation of onset gaps (pooled channels)", "Value": ia["cv"]},
            {"Quantity": "Spearman rho, duration vs following quiet gap", "Value": rho.statistic if rho else np.nan},
            {"Quantity": "Spearman p-value", "Value": rho.pvalue if rho else np.nan}]
    write_table(gp, "nasa_within_channel_gaps",
                "NASA SMAP/MSL: gaps between consecutive events of the same channel (samples)",
                "Labels: original NASA labels. Onset gap = next onset - onset; quiet gap = next onset - "
                "end of the event; duration = length of the earlier event.")
    write_table(pd.DataFrame(summ), "nasa_within_channel_summary",
                "NASA SMAP/MSL: summary of within-channel gaps",
                "Labels: original NASA labels. Only channels with at least two events contribute; gaps of "
                "different channels are pooled, although the channels have different lengths.")
    fits = []
    for name, sub in [("all events", ev)] + [(f"corrected {c}", g) for c, g in ev.groupby("Class")]:
        f = fit_durations(sub["Length"])
        fits.append({"Events": name, **f})
    write_table(pd.DataFrame(fits), "nasa_duration_fits",
                "NASA SMAP/MSL: event length laws compared by AIC (lengths in samples)",
                "Labels: original NASA intervals, grouped by the corrected class. Lower AIC is better; "
                "classes with fewer than 5 events are not fitted.")
    return ev, pos, ia


def raster(ev, ch):
    """Labeled intervals of every channel on the relative time axis of its test series."""
    sc_rank = ch["Spacecraft"].map({"SMAP": 0, "MSL": 1})
    order = ch.assign(r=sc_rank).sort_values(["r", "Channel"])["Channel"].tolist()
    ypos = {c: i for i, c in enumerate(order)}
    fig, ax = plt.subplots(figsize=(9, 12))
    for _, r in ev.iterrows():
        y = ypos[r["Channel"]]
        x0, x1 = r["rel_onset"], max(r["rel_end"], r["rel_onset"] + 0.003)
        ax.add_patch(plt.Rectangle((x0, y - 0.4), x1 - x0, 0.8, color=CLASS_COLORS.get(r["Class"], "k")))
    n_smap = int((ch["Spacecraft"] == "SMAP").sum())
    ax.axhline(n_smap - 0.5, color="k", lw=0.8, ls="--")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=5)
    ax.set_ylim(-1, len(order))
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("Position in the test series (0 = start, 1 = end)")
    ax.set_ylabel("Channel (SMAP above the dashed line, MSL below)")
    ax.set_title("NASA SMAP/MSL: labeled events per channel, colored by corrected class")
    handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in CLASS_COLORS.values()]
    ax.legend(handles, [k.replace("_", " ") for k in CLASS_COLORS], loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "nasa_event_raster.png"), dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(ev["rel_onset"], bins=np.linspace(0, 1, 21), color="#4c72b0", edgecolor="white")
    ax.axhline(len(ev) / 20, color="k", ls="--", lw=1, label="Expected if uniform")
    ax.set_xlabel("Relative onset position in the test series")
    ax.set_ylabel("Number of events")
    ax.set_title("NASA SMAP/MSL: event onsets along the test series")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "nasa_onset_position.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    ch, ev = load()
    lab_ch = ch[ch["Rows in label file"] > 0]
    print("channels:", len(ch), "with labels:", len(lab_ch))
    print("num_values equal to test length:", bool((lab_ch["num_values (csv)"] == lab_ch["Test samples"]).all()))
    print("max label index < test length:", bool((lab_ch["Max label index"] < lab_ch["Test samples"]).all()))
    print("spacecraft from columns agrees with label file:",
          bool((lab_ch["Spacecraft"] == lab_ch["Spacecraft (label file)"]).all()))
    print("train/test lengths:", describe(ch["Train samples"]), describe(ch["Test samples"]))
    print("NaN train/test:", int(ch["Train NaN"].sum()), int(ch["Test NaN"].sum()))
    print("events.csv rows:", len(ev), "labels rows sum:", int(ch["Events"].sum()))
    counts_tables(ch, ev)
    ev2, pos, ia = temporal(ch, ev)
    raster(ev2, ch)
    print(pos)
    print(ia)
