"""ESA-ADB missions 1-3: events per category, class and subclass; event and label-row lengths.

Label sets: original labels (labels.csv and anomaly_types.csv of each mission) and the
corrected view of the relabel study (an event counts as visible when one of its
event-anchored windows is marked visible).
"""
import numpy as np
import pandas as pd

from common import NS, describe, write_table
from esa_common import load_mission

CAT_ORDER = ["Anomaly", "Rare Event", "Communication Gap", "Invalid Segment"]


def category_table(m, rows, ev):
    """One line per category: events, label rows, channels, descriptors, visibility."""
    out = []
    for cat in CAT_ORDER:
        g = ev[ev["Category"] == cat]
        if not len(g):
            continue
        r = rows[rows["Category"] == cat]
        out.append({
            "Mission": m, "Category": cat, "Events": len(g), "Label rows": len(r),
            "Channels involved": int(r["Channel"].nunique()),
            "Rows without channel (all channels)": int(r["Channel"].isna().sum()),
            "Multivariate": int((g["Dimensionality"] == "Multivariate").sum()),
            "Univariate": int((g["Dimensionality"] == "Univariate").sum()),
            "Global": int((g["Locality"] == "Global").sum()), "Local": int((g["Locality"] == "Local").sum()),
            "Subsequence": int((g["Length"] == "Subsequence").sum()), "Point": int((g["Length"] == "Point").sum()),
            "Zero-length label rows": int((r["e_ns"] == r["s_ns"]).sum()),
            "Reversed label rows": int(r["Reversed"].sum()),
            "Events with anchored windows": int((g["Anchored windows"] > 0).sum()),
            "Events visible (corrected)": int(g["Visible"].sum()),
        })
    return out


def class_table(m, ev):
    """Events per category, class and subclass, with the visible count."""
    out = []
    for (cat, cl, sub), g in ev.groupby(["Category", "Class", "Subclass"], dropna=False):
        out.append({"Mission": m, "Category": cat, "Class": cl, "Subclass": sub, "Events": len(g),
                    "Visible (corrected)": int(g["Visible"].sum()),
                    "Multivariate": int((g["Dimensionality"] == "Multivariate").sum()),
                    "Median duration (s)": float(g["duration_s"].median())})
    return out


def length_table(m, rows, ev):
    """Distribution of event duration, covered time, label-row length, channels and rows per event."""
    out = []
    for cat in CAT_ORDER:
        g = ev[ev["Category"] == cat]
        if not len(g):
            continue
        r = rows[rows["Category"] == cat]
        gv = g[g["Visible"]]
        items = [
            ("Event duration, first start to last end (s), original", g["duration_s"]),
            ("Event duration (s), visible events only (corrected)", gv["duration_s"]),
            ("Covered time of the event (s), original", g["covered_s"]),
            ("Label row length (s), original", (r["e_ns"] - r["s_ns"]) / NS),
            ("Channels per event, original", g["n_channels"]),
            ("Label rows per event, original", g["n_rows"]),
            ("Time blocks per event, original", g["n_blocks"]),
        ]
        for name, x in items:
            if cat == "Invalid Segment" and name.startswith("Channels"):
                continue
            out.append({"Mission": m, "Category": cat, "Quantity": name, **describe(x)})
    return out


def year_table(m, ev):
    """Events per mission year (year 1 starts at the first label onset of the mission)."""
    t0 = ev["onset_ns"].min()
    yr = ((ev["onset_ns"] - t0) / (365.25 * 86400 * NS)).astype(int) + 1
    ct = pd.crosstab(yr, ev["Category"])
    ct = ct.reindex(columns=[c for c in CAT_ORDER if c in ct.columns])
    ct.insert(0, "Mission year", ct.index)
    ct.insert(0, "Mission", m)
    return ct.reset_index(drop=True)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    cats, classes, lens, years, missing = [], [], [], [], []
    for m in (1, 2, 3):
        rows, ev, chans, miss = load_mission(m)
        cats += category_table(m, rows, ev)
        classes += class_table(m, ev)
        lens += length_table(m, rows, ev)
        years.append(year_table(m, ev))
        missing.append(f"mission {m}: {len(miss)} IDs of anomaly_types.csv without label rows {miss[:5]}")
        print(f"mission {m}: {len(ev)} events, {len(rows)} label rows, channels in channels.csv {len(chans)}")
    print("\n".join(missing))
    t = pd.DataFrame(cats)
    write_table(t, "esa_events_by_category",
                "ESA-ADB: events and label rows per category",
                "Label sets: original labels (labels.csv, anomaly_types.csv); last column = events with at "
                "least one visible event-anchored window in the relabel study (corrected view). An event is "
                "one ID of anomaly_types.csv; a label row is one (ID, channel, start, end) interval. "
                "Invalid Segments of mission 3 have no channel and apply to every channel.")
    print(t.to_string())
    write_table(pd.DataFrame(classes), "esa_events_by_class",
                "ESA-ADB: events per category, class and subclass",
                "Label sets: original labels; visible count from the corrected view. Class and subclass "
                "names are the anonymised names of the dataset.")
    write_table(pd.DataFrame(lens), "esa_event_lengths",
                "ESA-ADB: event durations, label-row lengths, channels and rows per event",
                "Label sets as stated in each line. Durations in seconds. Event duration runs from the "
                "first start to the last end over all channels; covered time is the union of the label "
                "rows of the event; a time block is a stretch without interruption.")
    yt = pd.concat(years, ignore_index=True).fillna(0)
    write_table(yt, "esa_events_per_year",
                "ESA-ADB: events per mission year and category (original labels)",
                "Mission year 1 starts at the first labeled onset of the mission.")
    print(pd.DataFrame(lens).to_string())
