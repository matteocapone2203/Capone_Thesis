"""Checks the Python port of the taxonomy rules against the MATLAB classes of the NASA events.

Reference: relabel/Dataset_SMAP_MSL_relabel/events.csv (columns ClassOriginal and Class,
1-based Start and End into the test series of each channel). Read only.
"""
import os
import sys

import numpy as np
import pandas as pd

from taxonomy_rules import classify_corrected, classify_original

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets"), r"data\test")
EVENTS = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"relabel\Dataset_SMAP_MSL_relabel\events.csv")

ev = pd.read_csv(EVENTS)
rows = []
for ch, g in ev.groupby("Channel", sort=False):
    x = np.load(os.path.join(DATA, f"{ch}.npy"))[:, 0].astype(float)
    ranges = [(int(s) - 1, int(e) - 1) for s, e in zip(g["Start"], g["End"])]
    for k, (_, r) in enumerate(g.iterrows()):
        c = classify_corrected(x, ranges, k)
        o = classify_original(x, ranges, k)
        rows.append({"Channel": ch, "Event": r["Event"], "MatlabOriginal": r["ClassOriginal"],
                     "PythonOriginal": o, "MatlabCorrected": r["Class"], "PythonCorrected": c["cls"],
                     "MatlabBranch": r["Branch"], "PythonBranch": c["branch"]})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, "tables", "port_check_nasa.csv"), index=False, lineterminator="\n")
same_o = (out["MatlabOriginal"] == out["PythonOriginal"]).mean()
same_c = (out["MatlabCorrected"] == out["PythonCorrected"]).mean()
print(f"events {len(out)}; original rule agreement {same_o:.3f}; corrected rule agreement {same_c:.3f}")
print(out[(out["MatlabOriginal"] != out["PythonOriginal"]) | (out["MatlabCorrected"] != out["PythonCorrected"])])
print(pd.crosstab(out["MatlabCorrected"], out["PythonCorrected"]))
