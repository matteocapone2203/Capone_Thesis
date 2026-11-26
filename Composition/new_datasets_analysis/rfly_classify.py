"""RflyMAD real flights: class of every injected motor or sensor fault in 18 flight signals.

Source (read only): Datasets_Esterni/RflyMAD/*.zip, read in place; flight index from rfly_index.py.
The fault lasts from the first to the last injection message of the rfly_ctrl_lxl topic (the
messages repeat while the fault is active; where the test workbook gives both times, their
difference matches this span within about two seconds). The reference is the rest of the flight.
The injected identifier gives the target: 123450 motor, 123452 accelerometer, 123453 gyroscope,
123454 barometer, 123455 magnetometer, 123456 GPS. The signals of the target are the "target"
role, the other signals the "other" role. Motor outputs are averaged in blocks of 10 samples
(from about 660 Hz to about 66 Hz); the other signals keep their logged rate.
Control: the 51 fault-free flights, with a mock fault starting at the median onset of the fault
flights of the same flight pattern and lasting the median fault span of that pattern.
"""
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

from new_common import CACHE, EXT, classify_events, contiguous, write_table
from summarize_batch2 import compare

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.join(EXT, "RflyMAD")
WORKERS = 4
MOTOR_BLOCK = 10
TARGET = {"123450": "motor", "123452": "accelerometer", "123453": "gyroscope", "123454": "barometer",
          "123455": "magnetometer", "123456": "GPS"}
# (topic, column, channel name, sensor group)
CHANNELS = [("sensor_combined_0", f"accelerometer_m_s2[{i}]", f"accelerometer {a}", "accelerometer")
            for i, a in enumerate("xyz")] + \
           [("sensor_combined_0", f"gyro_rad[{i}]", f"gyroscope {a}", "gyroscope") for i, a in enumerate("xyz")] + \
           [("vehicle_magnetometer_0", f"magnetometer_ga[{i}]", f"magnetometer {a}", "magnetometer")
            for i, a in enumerate("xyz")] + \
           [("vehicle_air_data_0", "baro_alt_meter", "barometric altitude", "barometer")] + \
           [("vehicle_gps_position_0", c, n, "GPS") for c, n in
            [("alt", "GPS altitude"), ("vel_n_m_s", "GPS velocity north"), ("vel_e_m_s", "GPS velocity east"),
             ("vel_d_m_s", "GPS velocity down")]] + \
           [("actuator_outputs_0", f"output[{i}]", f"motor output {i + 1}", "motor") for i in range(4)]


def read_topic(z, prefix, topic, cols):
    """Selected columns of one flight topic, or None when it is missing."""
    name = f"{prefix}_{topic}.csv"
    try:
        d = pd.read_csv(z.open(name), usecols=["timestamp"] + cols)
    except KeyError:
        return None
    if topic == "actuator_outputs_0":
        n = len(d) // MOTOR_BLOCK * MOTOR_BLOCK
        d = d.iloc[:n].groupby(np.arange(n) // MOTOR_BLOCK).mean()
    return d


def one_flight(job):
    """Rows of the 18 signals of one flight for the interval [t0, t1] (log clock, microseconds)."""
    zname, prefix, t0, t1, meta = job
    rows = []
    with zipfile.ZipFile(os.path.join(ROOT, zname)) as z:
        topics = {}
        for topic, col, _, _ in CHANNELS:
            topics.setdefault(topic, []).append(col)
        data = {tp: read_topic(z, prefix, tp, cols) for tp, cols in topics.items()}
    for topic, col, name, group in CHANNELS:
        d = data[topic]
        if d is None:
            continue
        t = d["timestamp"].to_numpy(dtype=float)
        s, e = int(np.searchsorted(t, t0, "left")), int(np.searchsorted(t, t1, "right")) - 1
        if s <= 0 or e - s + 1 < 2:
            continue
        x, miss = contiguous(d[col].to_numpy())
        role = "target" if group == meta["Target"] else "other"
        r = classify_events("RflyMAD", x, [(s, e)], name, [{**meta, "Group": group, "Role": role}])
        for q in r:
            q["MissingFilled"] = miss
            q["Rate_Hz"] = 1e6 / float(np.median(np.diff(t)))
        rows += r
    return rows


def main():
    """Classify every injected fault in the flight signals and write the tables."""
    idx = pd.read_csv(os.path.join(CACHE, "rfly_index.csv"), dtype={"InjectIDs": str})
    idx["InjectIDs"] = idx["InjectIDs"].fillna("").str.replace(".0", "", regex=False)
    fault = idx[idx["Onset_us"].notna()].copy()
    fault["Target"] = fault["InjectIDs"].map(TARGET)
    fault["Span_s"] = (fault["LastInject_us"] - fault["Onset_us"]) / 1e6
    free = idx[idx["Group"] == "no fault"].copy()
    med = fault.groupby("Mode")[["Onset_s", "Span_s"]].median()
    jobs = [(r.Zip, r.LogPrefix, r.Onset_us, r.LastInject_us,
             {"Event": r.Flight, "EventType": r.Target, "Target": r.Target, "Mode": r.Mode, "Folder": r.Folder})
            for r in fault.itertuples()]
    cjobs = []
    for r in free.itertuples():
        on = r.LogStart_us + med.loc[r.Mode, "Onset_s"] * 1e6
        cjobs.append((r.Zip, r.LogPrefix, on, on + med.loc[r.Mode, "Span_s"] * 1e6,
                      {"Event": r.Flight, "EventType": "fault-free", "Target": "none", "Mode": r.Mode,
                       "Folder": r.Folder}))
    with Pool(WORKERS) as pool:
        ev = pd.DataFrame([q for rr in pool.map(one_flight, jobs, chunksize=4) for q in rr])
        cc = pd.DataFrame([q for rr in pool.map(one_flight, cjobs, chunksize=4) for q in rr])
    ev.to_csv(os.path.join(CACHE, "rfly_events.csv"), index=False, lineterminator="\n")
    cc.to_csv(os.path.join(CACHE, "rfly_control.csv"), index=False, lineterminator="\n")

    fl = fault.groupby("Target").agg(Flights=("Flight", "size"), Median_flight_s=("Duration_s", "median"),
                                     Median_onset_s=("Onset_s", "median"), Median_fault_s=("Span_s", "median"))
    fl.loc["fault-free"] = [len(free), free["Duration_s"].median(), np.nan, np.nan]
    write_table(fl.reset_index(), "rfly_flights", "RflyMAD real flights: flights and fault timing per target",
                f"Fault span: first to last injection message. {int(idx['Onset_us'].isna().sum() - len(free))} "
                "motor flights without injection messages are left out.")
    dur = idx["Duration_s"].sum()
    tot = pd.DataFrame([{"Dataset": "RflyMAD", "Sector": "aviation (real quadcopter flights)",
                         "Sampling": "5 to 200 Hz by signal", "Flights": len(fault) + len(free),
                         "Flights with a fault": len(fault), "Signals classified": len(CHANNELS),
                         "Flight time_s": float(fault["Duration_s"].sum() + free["Duration_s"].sum()),
                         "Fault time_s": float(fault["Span_s"].sum()),
                         "Labeled share": float(fault["Span_s"].sum() / (fault["Duration_s"].sum() + free["Duration_s"].sum())),
                         "Events": len(fault), "Channel-events": len(ev)}])
    write_table(tot, "rfly_totals", "RflyMAD real flights: size and labeled share",
                "Labeled share: fault time over flight time of the flights used.")

    cmp_rows = []
    for role in ["target", "other"]:
        r_all = ev[ev["Role"] == role]
        for tg, g in r_all.groupby("Target"):
            groups = g["Group"].unique()
            c = cc[cc["Group"].isin(groups)].assign(Visible=lambda d: d["Class"] != "Unclassified")
            cmp_rows.append(compare("RflyMAD", role, tg, g.assign(Visible=g["Class"] != "Unclassified"), c))
    cmp = pd.DataFrame(cmp_rows)
    write_table(cmp, "rfly_label_vs_control", "RflyMAD: each fault target against fault-free flights",
                "Target role: the signals of the faulty part (motor outputs for motor faults). The control uses "
                "the same signal groups in the fault-free flights. Above control: more than two standard errors.")
    allr = pd.concat([ev.assign(Set="fault"), cc.assign(Set="control")], ignore_index=True)
    cls = pd.crosstab([allr["Set"], allr["Role"], allr["Target"]], allr["Class"])
    write_table(cls.reset_index(), "rfly_class_by_target", "RflyMAD: class of the signal-events per fault target",
                "Corrected rule. Control rows: all 18 signals of the fault-free flights (role other).")
    orig = pd.DataFrame({"Original rule": ev["ClassOriginal"].value_counts(),
                         "Corrected rule": ev["Class"].value_counts(),
                         "Control, corrected rule": cc["Class"].value_counts()}).fillna(0).astype(int)
    write_table(orig.reset_index(names="Class"), "rfly_classes_original_vs_corrected",
                "RflyMAD: classes with the original and corrected rule, and control")
    print(tot.to_string())
    print(fl.to_string())
    print(cmp.iloc[:, :9].to_string())
    print(cls.to_string())
    print(orig.to_string())


if __name__ == "__main__":
    main()
