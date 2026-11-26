"""Tennessee Eastman (Rieth et al. 2017): class of every process fault in the 52 process variables.

Source: cache/tep_faulty_testing.npz and cache/tep_faultfree_testing.npz (written by tep_extract.py).
Each testing run lasts 960 samples of 3 min; the fault is introduced from the 161st sample and lasts
to the end of the run. Ten runs of each of the 20 faults are classified. The dataset does not state
which variables each fault acts on, so every variable is classified.
Control: the first 50 fault-free testing runs with a mock onset at the same sample.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from new_common import CACHE, classify_events, write_table

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ONSET = 160
STEP_MIN = 3
WORKERS = 4
# Fault descriptions from Downs and Vogel (1993); 16 to 20 are listed there as unknown.
KIND = {1: "step", 2: "step", 3: "step", 4: "step", 5: "step", 6: "step", 7: "step",
        8: "random variation", 9: "random variation", 10: "random variation", 11: "random variation",
        12: "random variation", 13: "slow drift", 14: "sticking", 15: "sticking",
        16: "unknown", 17: "unknown", 18: "unknown", 19: "unknown", 20: "unknown"}


def one_run(args):
    """Rows of every variable of one run (X: samples x variables)."""
    X, names, meta = args
    rows = []
    for v, ch in enumerate(names):
        rows += classify_events("Tennessee Eastman", X[:, v].astype(float), [(ONSET, X.shape[0] - 1)], ch, [meta])
    return rows


def main():
    """Classify every process fault in the process variables and write the tables."""
    f = np.load(os.path.join(CACHE, "tep_faulty_testing.npz"))
    g = np.load(os.path.join(CACHE, "tep_faultfree_testing.npz"))
    names = [str(n) for n in f["names"]]
    jobs = [(f["X"][i], names, {"Event": f"fault{int(f['fault'][i])}-run{int(f['run'][i])}",
                                "Fault": int(f["fault"][i]), "EventType": KIND[int(f["fault"][i])]})
            for i in range(f["X"].shape[0])]
    cjobs = [(g["X"][i], names, {"Event": f"free-run{int(g['run'][i])}", "Fault": 0, "EventType": "fault-free"})
             for i in range(g["X"].shape[0])]
    with Pool(WORKERS) as pool:
        rows = [r for rr in pool.map(one_run, jobs, chunksize=5) for r in rr]
        ctrl = [r for rr in pool.map(one_run, cjobs, chunksize=5) for r in rr]
    ev, cc = pd.DataFrame(rows), pd.DataFrame(ctrl)
    ev.to_csv(os.path.join(CACHE, "tep_events.csv"), index=False, lineterminator="\n")
    cc.to_csv(os.path.join(CACHE, "tep_control.csv"), index=False, lineterminator="\n")
    n_run = f["X"].shape[0] + g["X"].shape[0]
    tot = pd.DataFrame([{"Dataset": "Tennessee Eastman", "Sector": "chemical process, simulated",
                         "Sampling": f"{STEP_MIN} min", "Runs used": n_run, "Runs with a fault": f["X"].shape[0],
                         "Faults": 20, "Variables": len(names), "Timestamps": n_run * 960,
                         "Labeled timestamps": f["X"].shape[0] * (960 - ONSET),
                         "Labeled share": f["X"].shape[0] * (960 - ONSET) / (n_run * 960),
                         "Events": f["X"].shape[0], "Channel-events": len(ev)}])
    write_table(tot, "tep_totals", "Tennessee Eastman: size of the classified subset",
                "Ten testing runs per fault and 50 fault-free testing runs out of 500 of each.")
    by_fault = pd.crosstab(ev["Fault"], ev["Class"])
    by_fault.insert(0, "Fault type", [KIND[k] for k in by_fault.index])
    write_table(by_fault.reset_index(), "tep_class_by_fault", "Tennessee Eastman: class of the variable-events per fault",
                "Each row: 10 runs x 52 variables = 520 variable-events.")
    print(tot.to_string())
    print(by_fault.to_string())
    print(cc["Class"].value_counts().to_string())


if __name__ == "__main__":
    main()
