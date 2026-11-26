"""CATS: counts, class of every event in every telemetry channel, timing and channel coupling.

Sources (read only): cache/cats_data.mat (converted from Datasets_Esterni/CATS/data.parquet by
cats_parquet_to_mat.m) and Datasets_Esterni/CATS/metadata.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
import scipy.io as sio

from new_common import CACHE, EXT, classify_events, write_table
from stats_tools import fano, fit_durations, interarrival_stats, rayleigh

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
COMMANDS = ["aimp", "amud", "adbr", "adfl"]
STIMULI = ["arnd", "asin1", "asin2"]
TELEMETRY = ["bed1", "bed2", "bfo1", "bfo2", "bso1", "bso2", "bso3", "ced1", "cfo1", "cso1"]


def load():
    """Telemetry matrix and time axis of the CATS cache."""
    m = sio.loadmat(os.path.join(CACHE, "cats_data.mat"))
    names = [str(n[0]) if not isinstance(n, str) else n for n in m["numeric_names"].ravel()]
    X = m["X"]
    t = m["x__index_level_0___posix"].ravel()
    return pd.DataFrame(X, columns=names), t


def main():
    """Classify every CATS event per channel and write counts, timing and coupling tables."""
    df, t = load()
    meta = pd.read_csv(os.path.join(EXT, "CATS", "metadata.csv"))
    t0 = t[0]
    assert np.all(np.diff(t) == 1), "CATS timestamps are not contiguous at 1 Hz"
    def posix(col):
        """Seconds since the Unix epoch of one metadata column."""
        return ((pd.to_datetime(meta[col]) - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).to_numpy()

    s_idx = (posix("start_time") - int(t0)).astype(int)
    # The per-sample label column stops one second before end_time: the end is exclusive.
    e_idx = (posix("end_time") - int(t0)).astype(int) - 1
    assert s_idx.min() >= 0 and e_idx.max() < len(df), "metadata times outside the series"
    meta["affected"] = meta["affected"].str.strip("[]'")
    order = np.argsort(s_idx)
    meta, s_idx, e_idx = meta.iloc[order].reset_index(drop=True), s_idx[order], e_idx[order]
    meta["Event"] = np.arange(1, len(meta) + 1)

    # Agreement of the metadata intervals with the per-sample label column y.
    y = df["y"].to_numpy() > 0
    lab = np.zeros(len(df), dtype=bool)
    for s, e in zip(s_idx, e_idx):
        lab[s:e + 1] = True
    print("labeled samples: y", int(y.sum()), "metadata", int(lab.sum()),
          "disagreeing samples", int((y != lab).sum()))

    ranges = list(zip(s_idx.tolist(), e_idx.tolist()))
    rows = []
    for ch in TELEMETRY:
        x = df[ch].to_numpy(dtype=float)
        mm = []
        for k, r in meta.iterrows():
            role = "root cause" if ch == r["root_cause"] else ("affected" if ch == r["affected"] else "other")
            mm.append({"Event": int(r["Event"]), "EventType": f"category {int(r['category'])}",
                       "Role": role, "RootCause": r["root_cause"], "Affected": r["affected"]})
        rows += classify_events("CATS", x, ranges, ch, mm)
    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(CACHE, "cats_events.csv"), index=False, lineterminator="\n")

    # Totals.
    n = len(df)
    tot = pd.DataFrame([{
        "Dataset": "CATS", "Sector": "simulated aerospace-like system", "Sampling": "1 s",
        "Timestamps": n, "Channels": 17, "Telemetry channels": 10, "Points (all channels)": n * 17,
        "Labeled timestamps": int(y.sum()), "Labeled share": y.mean(), "Events": len(meta),
        "Nominal-only part (timestamps)": int(s_idx.min()),
    }])
    write_table(tot, "cats_totals", "CATS: size and labeled share",
                "Labeled timestamps from the per-sample label column. Channels: 4 commands, 3 external "
                "stimuli, 10 telemetry readings. Metadata intervals are taken with end_time excluded, as in "
                f"the label column; disagreement with the label column: {int((y != lab).sum())} samples.")

    # Events per category: count and duration.
    dur = (e_idx - s_idx + 1).astype(float)
    meta["Duration_s"] = dur
    cat = meta.groupby("category").agg(Events=("Event", "size"), MedianDuration_s=("Duration_s", "median"),
                                       MinDuration_s=("Duration_s", "min"), MaxDuration_s=("Duration_s", "max"),
                                       RootCauses=("root_cause", lambda v: ", ".join(sorted(set(v)))))
    write_table(cat.reset_index().rename(columns={"category": "Category"}), "cats_categories",
                "CATS: events per numbered category",
                "The dataset gives categories as numbers only; their shape is read from the signals below.")

    # Timing over the part that contains anomalies.
    gaps_ss = np.diff(s_idx).astype(float)
    gaps_es = (s_idx[1:] - e_idx[:-1] - 1).astype(float)
    trows = []
    for name, g in (("start to start", gaps_ss), ("end to start (quiet time)", gaps_es)):
        trows.append({"Gap": name, **interarrival_stats(g)})
    write_table(pd.DataFrame(trows), "cats_interarrival",
                "CATS: time between events (seconds)",
                "KS against an exponential with the sample mean; p-value by parametric bootstrap. "
                "CV 1 and a high p-value mean Poisson-like arrivals.")
    lo, hi = s_idx.min(), n
    frows = []
    for w_h in (1, 6, 24, 72, 168):
        w = w_h * 3600
        edges = np.arange(lo, hi + 1, w)
        c, _ = np.histogram(s_idx, edges)
        f, p = fano(c)
        frows.append({"Bin_h": w_h, "Bins": len(c), "MeanCount": c.mean(), "Fano": f, "p_dispersion": p})
    write_table(pd.DataFrame(frows), "cats_fano",
                "CATS: dispersion of event counts by bin width",
                "Fano 1 at every width means a constant rate; above 1 means clustering or a varying rate.")
    fd = fit_durations(dur)
    vals, cnt = np.unique(dur, return_counts=True)
    write_table(pd.DataFrame([fd]), "cats_duration_fit", "CATS: duration fits (seconds)",
                "Durations take only these values (seconds: count): "
                + ", ".join(f"{int(v)}: {c}" for v, c in zip(vals, cnt))
                + ". They are set by the generator, so a continuous law is only a summary.")
    r, p = rayleigh(((s_idx + t0) % 86400) / 86400)
    pos = (s_idx - lo) / (hi - lo)
    write_table(pd.DataFrame([{"Daily phase resultant": r, "Daily phase p": p,
                               "Onsets in first half of anomalous part": float(np.mean(pos < 0.5)),
                               "Onsets in last quarter": float(np.mean(pos >= 0.75))}]),
                "cats_phase", "CATS: onset phase within the day and position in the series",
                "Rayleigh test of uniform time of day; positions measured over the part that contains anomalies.")

    # Channel coupling.
    pair = pd.crosstab(meta["root_cause"], meta["affected"])
    write_table(pair.reset_index().rename(columns={"root_cause": "Root cause"}), "cats_root_affected",
                "CATS: root-cause channel against affected channel (events)")
    ev["Visible"] = ev["Class"] != "Unclassified"
    per_event = ev.groupby("Event").agg(VisibleChannels=("Visible", "sum"))
    role_vis = ev.groupby("Role")["Visible"].agg(["size", "mean"]).reset_index()
    role_vis.columns = ["Role", "Channel-events", "Share with a class"]
    write_table(role_vis, "cats_visibility_by_role",
                "CATS: share of channel-events with a fault class, by role of the channel",
                f"Telemetry channels with a class per event: median {per_event['VisibleChannels'].median():.0f}, "
                f"mean {per_event['VisibleChannels'].mean():.2f}, max {per_event['VisibleChannels'].max()}.")
    root = ev[ev["Role"] == "root cause"].set_index("Event")
    aff = ev[ev["Role"] == "affected"].set_index("Event")
    lag = (aff["FirstExcOffset"] - root["FirstExcOffset"]).dropna()
    write_table(pd.DataFrame([{"Events with excursion in both": len(lag), "Median lag_s": lag.median(),
                               "Share affected later": float(np.mean(lag > 0)),
                               "Share same second": float(np.mean(lag == 0)),
                               "Share affected earlier": float(np.mean(lag < 0))}]),
                "cats_lag", "CATS: delay of the first excursion in the affected channel after the root cause",
                "First sample beyond the excursion threshold of the corrected rule, in each channel.")
    print(ev.groupby("Role")[["Class"]].value_counts().unstack(fill_value=0))


if __name__ == "__main__":
    main()
