"""ALFA: counts and class of every in-flight failure in the navigation channels.

Source (read only): Datasets_Esterni/ALFA/extracted_processed/processed (one folder per flight).
The failure starts at the first sample of the failure_status topic and lasts to the end of the
flight; the reference is the flight before the failure.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

from new_common import CACHE, EXT, classify_events, contiguous, write_table

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.join(EXT, "ALFA", "extracted_processed", "processed")
CHANNELS = [("nav_info-roll", "field.measured", "roll"), ("nav_info-pitch", "field.measured", "pitch"),
            ("nav_info-yaw", "field.measured", "yaw"), ("nav_info-airspeed", "field.measured", "airspeed"),
            ("nav_info-errors", "field.alt_error", "altitude error"),
            ("nav_info-errors", "field.aspd_error", "airspeed error"),
            ("nav_info-errors", "field.xtrack_error", "cross-track error")]


def fault_type(folder):
    """Readable failure type from the name of a flight folder."""
    name = re.sub(r"^carbonZ_\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}_(\d_)?", "", folder)
    name = re.sub(r"_+failure", "", name.replace("_with_emr_traj", ""))
    return name.replace("__", " + ").replace("_", " ").strip()


def topic(folder, name):
    """One telemetry topic of a flight, or None when it is missing."""
    f = glob.glob(os.path.join(ROOT, folder, f"*mavros-{name}.csv"))
    return pd.read_csv(f[0]) if f else None


def main():
    """Classify every failure of the navigation channels and write the tables."""
    rows, flights = [], []
    for folder in sorted(os.listdir(ROOT)):
        ft = fault_type(folder)
        fs = glob.glob(os.path.join(ROOT, folder, "*failure_status*.csv"))
        cache = {}
        for name, _, _ in CHANNELS:
            if name not in cache:
                cache[name] = topic(folder, name)
        base = cache["nav_info-roll"]
        t = base["%time"].to_numpy(dtype=float)
        fl = {"Flight": folder, "Failure": ft, "Samples (roll)": len(base), "Duration_s": (t[-1] - t[0]) / 1e9,
              "Rate_Hz": 1e9 / np.median(np.diff(t))}
        if not fs:
            fl["Onset_s"] = np.nan
            flights.append(fl)
            continue
        st = pd.read_csv(fs[0])
        on = st.loc[st["field.data"] != 0, "%time"]
        t_on = float(on.iloc[0] if len(on) else st["%time"].iloc[0])
        fl["Onset_s"] = (t_on - t[0]) / 1e9
        fl["After onset_s"] = (t[-1] - t_on) / 1e9
        fl["Failure topics"] = len(fs)
        flights.append(fl)
        for name, col, label in CHANNELS:
            d = cache[name]
            tt = d["%time"].to_numpy(dtype=float)
            s = int(np.searchsorted(tt, t_on))
            if s <= 0 or s >= len(d):
                continue
            x, miss = contiguous(d[col].to_numpy())
            meta = [{"Event": folder, "EventType": ft}]
            r = classify_events("ALFA", x, [(s, len(d) - 1)], label, meta)
            for q in r:
                q["MissingFilled"] = miss
            rows += r
    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(CACHE, "alfa_events.csv"), index=False, lineterminator="\n")
    fl = pd.DataFrame(flights)
    write_table(fl, "alfa_flights", "ALFA: flights, failure type and onset time",
                "Times in seconds from the first navigation sample. Flights without a failure topic are "
                "fault-free (or without ground truth) and give no event.")
    fail = fl[fl["Onset_s"].notna()]
    n_ts = int(fl["Samples (roll)"].sum())
    lab = int(sum(round(a * r) for a, r in zip(fail["After onset_s"], fail["Rate_Hz"])))
    tot = pd.DataFrame([{
        "Dataset": "ALFA", "Sector": "aviation (fixed-wing UAV)", "Sampling": "about 20 Hz (navigation)",
        "Flights": len(fl), "Flights with failure": len(fail), "Timestamps (navigation)": n_ts,
        "Channels classified": len(CHANNELS), "Points (classified channels)": n_ts * len(CHANNELS),
        "Labeled timestamps": lab, "Labeled share": lab / n_ts, "Events": len(fail), "Channel-events": len(ev),
    }])
    write_table(tot, "alfa_totals", "ALFA: size and labeled share",
                "Timestamps of the roll topic; the other navigation topics share its rate. "
                "Labeled part: from the failure onset to the end of each failure flight.")
    print(fl[["Failure", "Duration_s", "Onset_s", "After onset_s"]].to_string())
    print(pd.crosstab(ev["EventType"], ev["Class"]))


if __name__ == "__main__":
    main()
