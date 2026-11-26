"""LiU-ICE engine test bench: counts and class of every sensor fault and leak in the engine signals.

Source (read only): Datasets_Esterni/LiU_ICE/extracted_trainingdata. Two drive cycles (FTP75 city
and WLTP), one fault per run from the onset to the end of the run: gain faults of 0.85 to 1.15 on
the intercooler pressure (pic), intake manifold pressure (pim) and air mass flow (waf) sensors,
and intake manifold leaks of 4 and 6 mm (iml, WLTP only).
Onset: the times listed in ftp75city2_fault_time.txt for FTP75. No times are given for WLTP; the
ratio to the fault-free run changes between 60 and 180 s in every gain fault, so the labeled part
starts at 125 s and the part from 100 to 125 s is kept out of the reference.
Control: the fault-free runs and the part before the onset of the faulty runs, with a mock onset.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from new_common import CACHE, EXT, classify_events, write_table

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.join(EXT, "LiU_ICE", "extracted_trainingdata")
SENSOR = {"pic": "Intercooler_pressure", "pim": "intake_manifold_pressure", "waf": "air_mass_flow"}
FAULT = {"pic": "intercooler pressure sensor gain", "pim": "intake manifold pressure sensor gain",
         "waf": "air mass flow sensor gain", "iml": "intake manifold leak"}
WLTP_ONSET, WLTP_GUARD = 125.0, 100.0


def onsets():
    """Fault onset of every test file."""
    t = pd.read_csv(os.path.join(ROOT, "ftp75city2_fault_time.txt"), sep=r"\s+", skiprows=1, header=None,
                    names=["File", "Onset"])
    return dict(zip(t["File"], t["Onset"]))


def read(f):
    """Time axis and signals of one test file."""
    d = pd.read_csv(f)
    return d["time"].to_numpy(dtype=float), d.drop(columns=["time"])


def main():
    """Classify every sensor fault and leak in the engine signals and write the tables."""
    on = onsets()
    rows, ctrl, runs = [], [], []
    for f in sorted(glob.glob(os.path.join(ROOT, "*.csv"))):
        name = os.path.basename(f)[:-4]
        cycle = "FTP75" if name.startswith("ftp75") else "WLTP"
        t, X = read(f)
        if "_f_" in name:
            code = name.split("_f_")[1][:3]
            t_on = on[name] if cycle == "FTP75" else WLTP_ONSET
            s = int(np.searchsorted(t, t_on))
            g = s if cycle == "FTP75" else int(np.searchsorted(t, WLTP_GUARD))
            for ch in X.columns:
                x = X[ch].to_numpy(dtype=float)
                rng = [(s, len(x) - 1)] if g == s else [(g, s - 1), (s, len(x) - 1)]
                meta = [{"Event": name, "EventType": FAULT[code], "Cycle": cycle,
                         "Role": "faulty sensor" if SENSOR.get(code) == ch else "other"}]
                rows += classify_events("LiU-ICE", x, rng, ch, ([None] if g != s else []) + meta)
                # Control on the same run: the part before the guard, mock onset half way.
                h = g // 2
                ctrl += classify_events("LiU-ICE", x[:g], [(h, g - 1)], ch,
                                        [{"Event": name, "EventType": FAULT[code], "Cycle": cycle,
                                          "Part": "before the fault", "Role": "faulty sensor" if SENSOR.get(code) == ch else "other"}])
            runs.append({"Run": name, "Cycle": cycle, "Fault": FAULT[code], "Onset_s": t_on,
                         "Duration_s": t[-1], "Samples": len(t)})
        else:
            # Fault-free run: mock onset at the onset used for the faulty runs of the same cycle.
            t_on = float(np.median(list(on.values()))) if cycle == "FTP75" else WLTP_ONSET
            s = int(np.searchsorted(t, t_on))
            for ch in X.columns:
                ctrl += classify_events("LiU-ICE", X[ch].to_numpy(dtype=float), [(s, len(t) - 1)], ch,
                                        [{"Event": name, "EventType": "fault-free", "Cycle": cycle,
                                          "Part": "fault-free run", "Role": "other"}])
            runs.append({"Run": name, "Cycle": cycle, "Fault": "none", "Onset_s": np.nan,
                         "Duration_s": t[-1], "Samples": len(t)})
    ev, cc, rr = pd.DataFrame(rows), pd.DataFrame(ctrl), pd.DataFrame(runs)
    ev.to_csv(os.path.join(CACHE, "liu_events.csv"), index=False, lineterminator="\n")
    cc.to_csv(os.path.join(CACHE, "liu_control.csv"), index=False, lineterminator="\n")
    fr = rr[rr["Fault"] != "none"]
    lab = int(sum(((rr["Fault"] != "none") * (rr["Duration_s"] - rr["Onset_s"].fillna(0)) * 20)))
    tot = pd.DataFrame([{"Dataset": "LiU-ICE", "Sector": "automotive, engine test bench", "Sampling": "20 Hz",
                         "Runs": len(rr), "Runs with a fault": len(fr), "Timestamps": int(rr["Samples"].sum()),
                         "Channels": 10, "Points": int(rr["Samples"].sum()) * 10, "Labeled timestamps": lab,
                         "Labeled share": lab / rr["Samples"].sum(), "Events": len(fr), "Channel-events": len(ev)}])
    write_table(rr, "liu_runs", "LiU-ICE: runs, fault and onset",
                "FTP75 onsets from the dataset file; WLTP onset fixed at 125 s (see the script header).")
    write_table(tot, "liu_totals", "LiU-ICE: size and labeled share")
    print(tot.to_string())
    print(pd.crosstab(ev["Role"], ev["Class"]).to_string())
    print(pd.crosstab(cc["Role"], cc["Class"]).to_string())


if __name__ == "__main__":
    main()
