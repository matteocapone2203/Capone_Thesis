"""Aggregate the cached channel scan of ESA-ADB missions 1-3 into per-channel and per-mission tables.

Label set: original labels (labels.csv). Labeled samples of a category are the samples of a
channel that fall inside the union of the label rows of that category on that channel;
Invalid Segments of mission 3 apply to every channel.
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import FIGURES, NS, write_table  # noqa: E402
from esa_common import DAY_NS, DAY_ORIGIN, channel_order, observed_clock, scan_stats  # noqa: E402
from common import DATASETS  # noqa: E402

CATS = ["Anomaly", "Rare Event", "Anomaly or Rare Event", "Communication Gap", "Invalid Segment", "Any label"]


def iso(t_ns):
    """ISO date-time string of an int64 nanosecond time."""
    return str(np.datetime64(int(t_ns), "ns"))[:19]


def channel_rows(m):
    """One row per channel with sample counts, sampling regularity, gaps and labeled samples."""
    chans = channel_order(pd.read_csv(os.path.join(DATASETS, f"ESA-Mission{m}", "channels.csv")))
    sc = scan_stats(m, chans["Channel"].tolist())
    out = []
    for _, c in chans.iterrows():
        v = sc[c["Channel"]]
        st = v["stats"]
        n = st["n_samples"]
        row = {"Mission": m, "Channel": c["Channel"], "Subsystem": c["Subsystem"], "Group": c["Group"],
               "Target": c.get("Target", ""), "Samples": n, "Missing values": st["n_nan_values"],
               "Value type": st["value_dtype"], "First sample": iso(st["t_first"]), "Last sample": iso(st["t_last"]),
               "Span (days)": (st["t_last"] - st["t_first"]) / DAY_NS,
               "Median step (s)": st["step_median_s"], "Mean step (s)": st["step_mean_s"],
               "Share of steps within 1% of median": st["share_steps_within_1pct_of_median"],
               "Distinct steps (ms)": st["n_distinct_steps_ms"],
               "Most common step (ms)": st["top_steps_ms"][0], "Its share": st["top_steps_share"][0],
               "Step p01 (s)": st["step_p01_s"], "Step p99 (s)": st["step_p99_s"],
               "Duplicate times": st["n_duplicate_times"], "Out-of-order times": st["n_nonmonotonic"],
               "Gaps over 1 h": st["n_gaps_over_1h"], "Time in gaps over 1 h (days)": st["time_in_gaps_over_1h_s"] / 86400,
               "Samples outside day grid": st["samples_out_of_day_range"]}
        for cat in CATS:
            row[f"Labeled: {cat}"] = st["labeled_samples"][cat]
        row["Share labeled Anomaly or Rare Event"] = st["labeled_samples"]["Anomaly or Rare Event"] / n
        out.append(row)
    return pd.DataFrame(out), chans


def mission_row(m, ch, chans):
    """Totals of one mission."""
    first, last, obs, cum, share = observed_clock(m, chans["Channel"].tolist())
    d0 = (first - DAY_ORIGIN) // DAY_NS
    d1 = (last - DAY_ORIGIN) // DAY_NS
    n = int(ch["Samples"].sum())
    regular = ch["Share of steps within 1% of median"] >= 0.99
    row = {"Mission": m, "Channels": len(ch), "Samples": n, "Missing values": int(ch["Missing values"].sum()),
           "First sample": iso(first), "Last sample": iso(last), "Span (days)": (last - first) / DAY_NS,
           "Days with data on at least half of the channels": int(obs.sum()),
           "Share of span": float(obs.sum() / (d1 - d0 + 1)),
           "Distinct median steps": int(ch["Median step (s)"].round(3).nunique()),
           "Smallest median step (s)": float(ch["Median step (s)"].min()),
           "Largest median step (s)": float(ch["Median step (s)"].max()),
           "Channels with 99% of steps within 1% of median": int(regular.sum()),
           "Duplicate times": int(ch["Duplicate times"].sum()),
           "Median gaps over 1 h per channel": float(ch["Gaps over 1 h"].median())}
    for cat in CATS:
        k = int(ch[f"Labeled: {cat}"].sum())
        row[f"Labeled: {cat}"] = k
        row[f"Share: {cat}"] = k / n
    return row, share, obs, first, last


def step_table(ch):
    """Channels per mission and median sampling step, with the regularity of the step."""
    t = ch.assign(step=ch["Median step (s)"].round(3)).groupby(["Mission", "step"]).agg(
        Channels=("Channel", "size"), Samples=("Samples", "sum"),
        Min_share_within_1pct=("Share of steps within 1% of median", "min"),
        Median_share_within_1pct=("Share of steps within 1% of median", "median")).reset_index()
    return t.rename(columns={"step": "Median step (s)", "Min_share_within_1pct": "Lowest share of steps within 1%",
                             "Median_share_within_1pct": "Median share of steps within 1%"})


def coverage_figure(cov):
    """Share of channels with data per day, per mission."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharey=True)
    for ax, (m, share, first, last) in zip(axes, cov):
        d0 = (first - DAY_ORIGIN) // DAY_NS
        d1 = (last - DAY_ORIGIN) // DAY_NS
        days = np.arange(d0, d1 + 1)
        x = (DAY_ORIGIN + days * DAY_NS).astype("datetime64[ns]")
        ax.fill_between(x, share[d0:d1 + 1], step="post", color="#4c72b0", lw=0)
        ax.axhline(0.5, color="k", ls="--", lw=0.8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Share of channels")
        ax.set_title(f"Mission {m}", fontsize=10)
    axes[-1].set_xlabel("Date (as given in the dataset)")
    fig.suptitle("ESA-ADB: share of channels with at least one sample per day (dashed: threshold for an observed day)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "esa_daily_coverage.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    per_ch, per_m, cov = [], [], []
    for m in (1, 2, 3):
        ch, chans = channel_rows(m)
        per_ch.append(ch)
        row, share, obs, first, last = mission_row(m, ch, chans)
        per_m.append(row)
        cov.append((m, share, first, last))
    ch = pd.concat(per_ch, ignore_index=True)
    write_table(ch, "esa_channels_scan",
                "ESA-ADB: per-channel samples, sampling step, gaps and labeled samples",
                "Label set: original labels. Samples counted on the raw channel files. A gap over 1 h is a step "
                "longer than one hour and longer than three median steps. Labeled samples of a category = samples "
                "inside the union of the label rows of that category on the channel.")
    t = pd.DataFrame(per_m)
    write_table(t, "esa_missions_totals",
                "ESA-ADB: totals per mission",
                "Label set: original labels. Shares are labeled samples over all samples of the mission (all "
                "channels together). An observed day has at least one sample on at least half of the channels.")
    write_table(step_table(ch), "esa_sampling_steps",
                "ESA-ADB: channels per median sampling step",
                "Share of steps within 1% = fraction of consecutive-sample intervals within 1% of the median step "
                "of that channel (1 = perfectly regular sampling).")
    coverage_figure(cov)
    print(t.T.to_string())
    print(step_table(ch).to_string())
