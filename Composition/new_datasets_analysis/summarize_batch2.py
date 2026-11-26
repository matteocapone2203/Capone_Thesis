"""Summary tables of the second group of new datasets: ORNL CAN, LiU-ICE, SynCAN, Tennessee Eastman, 3W
and voraus-AD.

Inputs: cache/<key>_events.csv and cache/<key>_control.csv written by the six classification scripts.
Every comparison is against the control of the same dataset: a share of channel-events with a class
is evidence of the fault only when it is above the control share by more than two standard errors.
"""
import os
import sys

import numpy as np
import pandas as pd

from new_common import CACHE, write_table

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
NAMES = {"ornl": "ORNL CAN", "liu": "LiU-ICE", "syncan": "SynCAN", "tep": "Tennessee Eastman",
         "w3": "3W", "voraus": "voraus-AD"}
SHOWN = ["Bias", "Drifting", "Erratic_Behavior", "Spikes", "Stuck", "Data_Loss", "Unclassified"]


def load(k):
    """Event and control tables of one dataset."""
    e = pd.read_csv(os.path.join(CACHE, f"{k}_events.csv"), low_memory=False)
    c = pd.read_csv(os.path.join(CACHE, f"{k}_control.csv"), low_memory=False)
    for d in (e, c):
        d["Visible"] = d["Class"] != "Unclassified"
        d["EventType"] = d["EventType"].astype(str)
    return e, c


def units(k, e, c):
    """(unit name, real rows, control rows, group column or None) compared in the tables."""
    if k == "liu":
        return [("faulty sensor", e[e["Role"] == "faulty sensor"], c[c["Role"] == "faulty sensor"], "EventType"),
                ("other engine signals", e[e["Role"] == "other"], c[c["Role"] == "other"], "EventType")]
    if k == "w3":
        return [("analog well signals", e, c, "EventType")]
    if k == "tep":
        return [("process variables", e, c, "Fault")]
    if k == "voraus":
        return [("robot signals", e, c, "Category")]
    if k == "syncan":
        return [("decoded signals", e, c, "EventType")]
    return [("signals with more than 20 values", e, c, "EventType")]


def compare(name, unit, label, r, c):
    """Visible share of real events against control, with the standard error."""
    p, q = r["Visible"].mean(), c["Visible"].mean()
    se = np.sqrt(p * (1 - p) / len(r) + q * (1 - q) / len(c))
    row = {"Dataset": name, "Channels": unit, "Label": label, "Real channel-events": len(r),
           "Real share with a class": p, "Control channel-events": len(c), "Control share with a class": q,
           "Difference": p - q, "Above control": bool(p - q > 2 * se)}
    for cl in ["Bias", "Drifting", "Erratic_Behavior", "Spikes"]:
        row[f"Real {cl}"] = float((r["Class"] == cl).mean())
        row[f"Control {cl}"] = float((c["Class"] == cl).mean())
    return row


def main():
    """Write the summary tables of the second group of datasets."""
    cls_rows, ctrl_rows, lab_rows = [], [], []
    for k, name in NAMES.items():
        e, c = load(k)
        for cl in SHOWN:
            cls_rows.append({"Dataset": name, "Class": cl, "Original rule": int((e["ClassOriginal"] == cl).sum()),
                             "Corrected rule": int((e["Class"] == cl).sum()),
                             "Control, corrected rule": int((c["Class"] == cl).sum())})
        for unit, r, cc, col in units(k, e, c):
            ctrl_rows.append(compare(name, unit, "all", r, cc))
            # Per label: each label against the whole control of the dataset (the control has no label).
            for lab, g in r.groupby(col):
                lab_rows.append(compare(name, unit, str(lab), g, cc))
    t = pd.DataFrame(cls_rows)
    write_table(t, "batch2_classes_original_vs_corrected",
                "Second group: class of every channel-event, original and corrected rule, and control",
                "Unit: one labeled event in one channel. The original rule has no Unclassified outcome.")
    write_table(pd.DataFrame(ctrl_rows), "batch2_control",
                "Second group: real events against fault-free control intervals",
                "Shares of channel-events with a class (corrected rule). Above control: the real share exceeds "
                "the control share by more than two standard errors.")
    lt = pd.DataFrame(lab_rows)
    write_table(lt, "batch2_label_vs_control",
                "Second group: every dataset label against the control of its dataset",
                "SynCAN normal rows are the control itself. Tennessee Eastman labels are fault numbers, voraus-AD "
                "labels are category codes.")
    print(t.pivot(index="Class", columns="Dataset", values="Corrected rule").to_string())
    print(pd.DataFrame(ctrl_rows).iloc[:, :9].to_string())
    print(lt[["Dataset", "Channels", "Label", "Real channel-events", "Real share with a class",
              "Control share with a class", "Above control"]].to_string())


if __name__ == "__main__":
    main()
