"""MetroPT-3: counts and class of the four reported air leaks in every analogue channel.

Source (read only): Datasets_Esterni/MetroPT3/extracted_metropt3/MetroPT3(AirCompressor).csv.
The file has no label column; the leak intervals come from the failure reports in the dataset
description. Classes are computed on the sample sequence, as for the other datasets.
"""
import os
import sys

import numpy as np
import pandas as pd

from new_common import CACHE, EXT, classify_events, write_table

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
DIGITAL = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]
LEAKS = [("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"),
         ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00")]


def main():
    """Classify the four air leaks in every analogue channel and write the tables."""
    path = os.path.join(EXT, "MetroPT3", "extracted_metropt3", "MetroPT3(AirCompressor).csv")
    df = pd.read_csv(path, usecols=["timestamp"] + ANALOG + DIGITAL)
    ts = pd.to_datetime(df["timestamp"])
    assert ts.is_monotonic_increasing
    n = len(df)
    step = ts.diff().dt.total_seconds()

    ranges, meta, lab = [], [], np.zeros(n, dtype=bool)
    for k, (a, b) in enumerate(LEAKS, 1):
        s = int(np.searchsorted(ts.values, np.datetime64(pd.Timestamp(a))))
        e = int(np.searchsorted(ts.values, np.datetime64(pd.Timestamp(b)), side="right")) - 1
        ranges.append((s, e))
        lab[s:e + 1] = True
        meta.append({"Event": k, "EventType": "air leak", "Severity": "high stress",
                     "StartTime": str(ts.iloc[s]), "EndTime": str(ts.iloc[e])})

    rows = []
    for ch in ANALOG:
        rows += classify_events("MetroPT-3", df[ch].to_numpy(dtype=float), ranges, ch, meta)
    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(CACHE, "metropt_events.csv"), index=False, lineterminator="\n")

    tot = pd.DataFrame([{
        "Dataset": "MetroPT-3", "Sector": "railway (train air compressor)", "Sampling": "about 10 s",
        "Timestamps": n, "Channels": len(ANALOG) + len(DIGITAL), "Analogue channels": len(ANALOG),
        "Points (all channels)": n * (len(ANALOG) + len(DIGITAL)), "Labeled timestamps": int(lab.sum()),
        "Labeled share": lab.mean(), "Events": len(LEAKS), "Gaps over 1 h": int((step > 3600).sum()),
        "Longest gap_h": float(step.max() / 3600),
    }])
    write_table(tot, "metropt_totals", "MetroPT-3: size and labeled share",
                "No label column in the file: the labeled part is the four leak intervals of the failure "
                "reports. The description gives 1 Hz sampling; the published file has one row about every "
                "10 s. Digital channels are counted but not classified.")

    evs = pd.DataFrame(meta)
    evs["Samples"] = [e - s + 1 for s, e in ranges]
    evs["Duration_h"] = [(ts.iloc[e] - ts.iloc[s]).total_seconds() / 3600 for s, e in ranges]
    evs["DaysSincePrevious"] = [np.nan] + [(ts.iloc[ranges[i][0]] - ts.iloc[ranges[i - 1][1]]).total_seconds()
                                           / 86400 for i in range(1, len(ranges))]
    evs["MaxGapInside_s"] = [float(step.iloc[s + 1:e + 1].max()) for s, e in ranges]
    write_table(evs, "metropt_events", "MetroPT-3: the four reported air leaks",
                "Four events are too few for an arrival law; they are listed instead.")
    print(ev[["Event", "Channel", "ClassOriginal", "Class", "Branch"]].to_string())


if __name__ == "__main__":
    main()
