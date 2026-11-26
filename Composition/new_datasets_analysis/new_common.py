"""Shared paths and helpers for the analysis of the new datasets (CATS, MetroPT-3, Marine, ALFA)."""
import os
import sys

import numpy as np
import pandas as pd

from taxonomy_rules import classify_corrected, classify_original

EXT = os.environ.get("TESI_EXTERNAL_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets_Esterni")
HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(HERE, "tables")
FIGURES = os.path.join(HERE, "figures")
CACHE = os.path.join(HERE, "cache")
for d in (TABLES, FIGURES, CACHE):
    os.makedirs(d, exist_ok=True)

# The temporal statistics reuse the helpers written for the ESA and NASA analysis.
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "dataset_analysis"))
from common import write_table as _write_table  # noqa: E402
import common as _c  # noqa: E402

_c.TABLES = TABLES

CLASSES = ["Bias", "Drifting", "Erratic_Behavior", "Spikes", "Stuck", "Data_Loss", "Unclassified"]
CLASS_COLORS = {"Bias": "#1f77b4", "Drifting": "#ff7f0e", "Erratic_Behavior": "#2ca02c",
                "Spikes": "#d62728", "Stuck": "#9467bd", "Data_Loss": "#8c564b",
                "Unclassified": "#7f7f7f"}


def write_table(df, name, title, note=""):
    """Write a table as CSV and Markdown in this folder's tables directory."""
    return _write_table(df, name, title, note)


def classify_events(dataset, x, ranges, channel, meta):
    """Both classes of every labeled interval of one channel.

    ranges: list of (start, end), 0-based inclusive, all intervals that must stay out of the
    reference. meta: one dict per interval with the dataset fields (event id, type, role).
    Returns one row per interval present in meta.
    """
    rows = []
    for k, m in enumerate(meta):
        if m is None:
            continue
        c = classify_corrected(x, ranges, k)
        o = classify_original(x, ranges, k)
        s, e = ranges[k]
        rows.append({"Dataset": dataset, **m, "Channel": channel, "Start": int(s), "End": int(e),
                     "Length": int(e - s + 1), "RefLength": c["ref_len"], "RefSide": c["ref_side"],
                     "ClassOriginal": o, "Class": c["cls"], "Branch": c["branch"],
                     "ShiftOverScale": c["shift"] / c["scale"] if c["scale"] == c["scale"] else np.nan,
                     "FlatFrac": c["flat_frac"], "ExcFrac": c["exc_frac"], "MaxRun": c["max_run"],
                     "R2": c["r2"], "HfStdRatio": c["ratio"], "R2Step": c["r2_step"],
                     "JumpShare": c["jump_share"], "RefActive": c["ref_active"],
                     "Restored": c["restored"], "NumRuns": c["n_runs"], "NumSteps": c["n_steps"],
                     "FirstExcOffset": c["first_exc"] - s if c["first_exc"] >= 0 else np.nan})
    return rows


def contiguous(x):
    """Signal with missing values filled by linear interpolation, and the share filled."""
    s = pd.Series(np.asarray(x, dtype=float))
    miss = float(s.isna().mean())
    if miss > 0:
        s = s.interpolate(limit_direction="both")
    return s.to_numpy(), miss
