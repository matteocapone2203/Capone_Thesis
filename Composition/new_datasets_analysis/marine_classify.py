"""Marine Engine Fault: counts and class of every fault onset in every engine channel.

Source (read only): Datasets_Esterni/Marine_Engine_Fault/extracted_Marine_Engine_Fault_Data_v1.
Each scenario file is one test run with a single switch of the anomaly state from 0 to 1; the
event runs from the switch to the end of the run and the reference is the part before it.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from new_common import CACHE, EXT, classify_events, contiguous, write_table

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.join(EXT, "Marine_Engine_Fault", "extracted_Marine_Engine_Fault_Data_v1", "Marine_Engine_Fault_Data")
TIME = ["Time_abs", "Time_rel", "Anomaly State"]


def read(path):
    """Read one Marine file without the two unit rows."""
    return pd.read_csv(path, header=0, skiprows=[1, 2], low_memory=False)


def main():
    """Classify every fault onset in every engine channel and write the tables."""
    files = sorted(glob.glob(os.path.join(ROOT, "*", "*.csv")))
    ref = read(os.path.join(ROOT, "Reference_Data.csv"))
    rows, runs = [], []
    for f in files:
        d = read(f)
        fault = os.path.basename(os.path.dirname(f)).replace("_", " ")
        name = os.path.splitext(os.path.basename(f))[0]
        st = pd.to_numeric(d["Anomaly State"], errors="coerce").fillna(0).to_numpy() > 0
        chans = [c for c in d.columns if c not in TIME]
        X = d[chans].apply(pd.to_numeric, errors="coerce")
        empty = [c for c in chans if X[c].isna().all()]
        run = {"Run": name, "Fault": fault, "Rows": len(d), "Channels with data": len(chans) - len(empty),
               "Empty channels": ", ".join(empty), "Anomalous rows": int(st.sum()),
               "Switches": int(np.sum(np.diff(st.astype(int)) != 0))}
        if st.all() or not st.any():
            run["Onset row"] = np.nan
            run["Note"] = "no state change: no clean reference, not classified"
            runs.append(run)
            continue
        s = int(np.argmax(st))
        run["Onset row"] = s
        run["Onset share of run"] = s / len(d)
        run["Note"] = ""
        runs.append(run)
        load = name.split("_")[-2] if name.endswith("_Load") else ""
        meta = [{"Event": name, "EventType": fault, "Load": load}]
        for c in chans:
            if c in empty:
                continue
            x, miss = contiguous(X[c].to_numpy())
            if np.nanstd(x[:s]) == 0 and np.nanstd(x[s:]) == 0 and x[0] == x[-1]:
                continue
            r = classify_events("Marine Engine Fault", x, [(s, len(d) - 1)], c, meta)
            for q in r:
                q["MissingFilled"] = miss
            rows += r
    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(CACHE, "marine_events.csv"), index=False, lineterminator="\n")
    runs = pd.DataFrame(runs)
    write_table(runs, "marine_runs", "Marine Engine Fault: test runs and fault onset",
                "One state change per run; the injector runs are anomalous from the first row.")

    # Scenario files carry 70 channels; the reference file lacks the turbine back pressure.
    nch = int(runs["Channels with data"].max())
    lab = int(runs["Anomalous rows"].sum())
    allrows = int(runs["Rows"].sum()) + len(ref)
    tot = pd.DataFrame([{
        "Dataset": "Marine Engine Fault", "Sector": "maritime (four-stroke engine test bed)",
        "Sampling": "about 2 s", "Files": len(files) + 1, "Timestamps": allrows,
        "Channels": nch, "Points (all channels)": int(runs["Rows"].sum()) * nch + len(ref) * (ref.shape[1] - 1),
        "Labeled timestamps": lab,
        "Labeled share": lab / allrows, "Events": int(runs["Onset row"].notna().sum()) + int(runs["Onset row"].isna().sum()),
        "Classifiable events": int(runs["Onset row"].notna().sum()),
        "Channel-events": len(ev),
    }])
    write_table(tot, "marine_totals", "Marine Engine Fault: size and labeled share",
                "Timestamps include the fault-free reference file. One event per scenario run.")
    print(pd.crosstab(ev["EventType"], ev["Class"]))


if __name__ == "__main__":
    main()
