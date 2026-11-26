"""ORNL CAN intermittent faults: counts and class of every fault interval in the decoded CAN signals.

Source (read only): Datasets_Esterni/ORNL_CAN_Intermittent (Power_wire.csv, Spark_plug.csv, the AST
files with the signal names, metadata.json). Each capture alternates fault and fault-free intervals
(Fault_Status 1 and 0) at 0.1 s. Only signals with more than 20 distinct values are classified:
the others are flags or counters. Control: in every fault-free interval of at least 60 samples,
the second half against the first half.
"""
import os
import sys

import numpy as np
import pandas as pd

from new_common import CACHE, EXT, classify_events, write_table

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.join(EXT, "ORNL_CAN_Intermittent")
CAPTURES = [("Power_wire.csv", "AST_power_wire.csv", "power wire disconnected"),
            ("Spark_plug.csv", "AST_spark_plug.csv", "spark plug unplugged")]
STEP_S = 0.1
MIN_VALUES = 20


def runs(flag):
    """Start and end (inclusive) of every run of True."""
    f = np.r_[False, flag, False].astype(int)
    d = np.diff(f)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def load(csv, ast):
    """Decoded signals and fault status of one CAN capture."""
    d = pd.read_csv(os.path.join(ROOT, csv), index_col=0)
    a = pd.read_csv(os.path.join(ROOT, ast), index_col=0)
    a.columns = ["Arbitration", "Index", "Name"]
    status = d["Fault_Status"].to_numpy() > 0
    X = d.drop(columns=[c for c in ("Time", "Fault_Status") if c in d.columns])
    X.columns = [f"{a.loc[int(c), 'Arbitration']}:{a.loc[int(c), 'Index']} ({a.loc[int(c), 'Name']})" for c in X.columns]
    X = X.loc[:, X.nunique() > MIN_VALUES]
    return X, status


def main():
    """Classify every fault interval in the decoded signals and write the tables."""
    rows, ctrl, tot = [], [], []
    for csv, ast, kind in CAPTURES:
        X, status = load(csv, ast)
        fault = runs(status)
        free = [r for r in runs(~status) if r[1] - r[0] + 1 >= 60]
        name = csv[:-4]
        for ch in X.columns:
            x = X[ch].to_numpy(dtype=float)
            meta = [{"Event": f"{name}-{k + 1}", "EventType": kind} for k in range(len(fault))]
            rows += classify_events("ORNL CAN", x, fault, ch, meta)
            for j, (s, e) in enumerate(free):
                h = s + (e - s + 1) // 2
                rng = fault + [(h, e)]
                m = [None] * len(fault) + [{"Event": f"{name}-free-{j + 1}", "EventType": kind}]
                ctrl += classify_events("ORNL CAN", x, rng, ch, m)
        lab = int(status.sum())
        tot.append({"Dataset": "ORNL CAN", "Capture": name, "Fault": kind, "Timestamps": len(status),
                    "Duration_s": len(status) * STEP_S, "Signals classified": X.shape[1],
                    "Fault intervals": len(fault), "Labeled timestamps": lab, "Labeled share": lab / len(status),
                    "Fault-free intervals used as control": len(free)})
    ev, cc = pd.DataFrame(rows), pd.DataFrame(ctrl)
    ev.to_csv(os.path.join(CACHE, "ornl_events.csv"), index=False, lineterminator="\n")
    cc.to_csv(os.path.join(CACHE, "ornl_control.csv"), index=False, lineterminator="\n")
    t = pd.DataFrame(tot)
    write_table(t, "ornl_totals", "ORNL CAN: captures, fault intervals and labeled share",
                f"Sampling {STEP_S} s. Signals: decoded CAN signals with more than {MIN_VALUES} distinct values.")
    print(t.to_string())
    print(ev["Class"].value_counts().to_string())
    print(cc["Class"].value_counts().to_string())


if __name__ == "__main__":
    main()
