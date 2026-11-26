"""Shared paths and helpers for the dataset analysis scripts."""
import os

import numpy as np
import pandas as pd

DATASETS = os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets")
RELABEL = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"relabel")
HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(HERE, "tables")
FIGURES = os.path.join(HERE, "figures")
CACHE = os.path.join(HERE, "cache")
NS = 1_000_000_000
FAULT_CATEGORIES = ("Anomaly", "Rare Event")
ALL_CATEGORIES = ("Anomaly", "Rare Event", "Communication Gap", "Invalid Segment")

os.makedirs(TABLES, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)


def _fmt(v):
    """Format one cell for a Markdown table."""
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        if v != 0 and (abs(v) >= 1e6 or abs(v) < 1e-3):
            return f"{v:.3g}"
        if float(v).is_integer():
            return f"{int(v)}"
        return f"{v:.3f}".rstrip("0").rstrip(".")
    return str(v).replace("|", "/")


def write_table(df, name, title, note=""):
    """Write a table as CSV and as a Markdown copy with a title and an optional note."""
    csv_path = os.path.join(TABLES, f"{name}.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8", lineterminator="\n")
    lines = [f"# {title}", ""]
    if note:
        lines += [note, ""]
    cols = [str(c) for c in df.columns]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    with open(os.path.join(TABLES, f"{name}.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return csv_path


def to_ns(series):
    """Parse ISO-8601 strings (UTC) into int64 nanoseconds since the epoch."""
    t = pd.to_datetime(series, utc=True, format="ISO8601").dt.tz_convert(None)
    return t.astype("datetime64[ns]").astype(np.int64).to_numpy()


def load_esa_labels(mission):
    """Label rows of one ESA mission joined with the event table; reversed intervals swapped.

    Returns (rows, events, channels): rows has s_ns and e_ns in int64 nanoseconds; rows
    without a channel (Invalid Segments of mission 3) keep Channel = NaN.
    """
    d = os.path.join(DATASETS, f"ESA-Mission{mission}")
    lab = pd.read_csv(os.path.join(d, "labels.csv"))
    types = pd.read_csv(os.path.join(d, "anomaly_types.csv"))
    chans = pd.read_csv(os.path.join(d, "channels.csv"))
    s, e = to_ns(lab["StartTime"]), to_ns(lab["EndTime"])
    lab["Reversed"] = e < s
    lab["s_ns"] = np.minimum(s, e)
    lab["e_ns"] = np.maximum(s, e)
    lab = lab.merge(types, on="ID", how="left")
    return lab, types, chans


def event_table(rows):
    """One row per event ID: category, class, onset, end, channels, label rows, time blocks.

    A time block is a maximal stretch covered by the label rows of the event (on any
    channel); covered_s is the total length of the blocks and duration_s the time from
    the first start to the last end.
    """
    out = []
    for eid, g in rows.groupby("ID", sort=False):
        s, e = g["s_ns"].to_numpy(), g["e_ns"].to_numpy()
        order = np.argsort(s)
        blocks, cur_s, cur, covered = 1, s[order[0]], e[order[0]], 0
        for i in order[1:]:
            if s[i] > cur:
                blocks += 1
                covered += cur - cur_s
                cur_s, cur = s[i], e[i]
            else:
                cur = max(cur, e[i])
        covered += cur - cur_s
        out.append({"ID": eid, "Category": g["Category"].iloc[0], "Class": g["Class"].iloc[0],
                    "Subclass": g["Subclass"].iloc[0], "Dimensionality": g["Dimensionality"].iloc[0],
                    "Locality": g["Locality"].iloc[0], "Length": g["Length"].iloc[0],
                    "onset_ns": int(s.min()), "end_ns": int(e.max()),
                    "n_channels": int(g["Channel"].nunique()), "n_rows": len(g), "n_blocks": blocks,
                    "covered_s": covered / NS})
    ev = pd.DataFrame(out)
    ev["duration_s"] = (ev["end_ns"] - ev["onset_ns"]) / NS
    return ev.sort_values("onset_ns").reset_index(drop=True)


def describe(x):
    """Count, median, quartiles and extremes of a numeric sample."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return {"n": 0, "min": np.nan, "q25": np.nan, "median": np.nan, "q75": np.nan, "max": np.nan}
    q = np.percentile(x, [25, 50, 75])
    return {"n": len(x), "min": x.min(), "q25": q[0], "median": q[1], "q75": q[2], "max": x.max()}
