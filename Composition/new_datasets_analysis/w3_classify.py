"""3W (Petrobras), real well instances: class of every undesirable event in the analog well signals.

Source: cache/w3_mat/<label>/WELL-*.mat (written by w3_parquet_to_mat.m from the 3W parquet files).
Sampling 1 Hz. Per timestamp the class is 0 (normal), 1 to 9 (steady state of the event) or 101 to
109 (transient towards it). The event interval runs from the first to the last timestamp with a
nonzero class. Only analog variables are classified (the ESTADO-* valve states are left out);
per instance a variable is skipped when more than half of it is missing or it is constant.
Control: up to 200 normal instances (label 0) with a mock interval that starts at the median relative
onset of the real events and lasts to the end.
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.io import loadmat

from new_common import CACHE, classify_events, contiguous, write_table

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SRC = os.path.join(CACHE, "w3_mat")
EVENT = {1: "abrupt increase of BSW", 2: "spurious closure of DHSV", 3: "severe slugging",
         4: "flow instability", 5: "rapid productivity loss", 6: "quick restriction in PCK",
         7: "scaling in PCK", 8: "hydrate in production line", 9: "hydrate in service line"}
N_CONTROL = 200
WORKERS = 4


def load(path):
    # The names stored in the MAT files are MATLAB strings; the plain-text list written by w3_names.m
    # holds the same columns in the same order for every instance.
    """Signals, classes and time axis of one well instance."""
    m = loadmat(path, variable_names=["X", "cls", "t"])
    names = pd.read_csv(os.path.join(CACHE, "w3_names.csv"), header=None)[0].tolist()
    assert len(names) == m["X"].shape[1]
    return m["X"], names, np.ravel(m["cls"]), np.ravel(m["t"])


def usable(x):
    """True when a signal has at least half finite values and a nonzero spread."""
    ok = ~np.isnan(x)
    return ok.mean() >= 0.5 and np.nanstd(x) > 0


def interval(cls):
    """First and last index of the undesirable event, or None."""
    nz = np.flatnonzero(np.nan_to_num(cls, nan=0) != 0)
    return (int(nz[0]), int(nz[-1])) if len(nz) else None


def one(args):
    """Classify the event of one well instance in every usable signal."""
    path, lab, mock = args
    X, names, cls, _ = load(path)
    inst = os.path.basename(path)[:-4]
    n = len(cls)
    if mock is None:
        r = interval(cls)
        if r is None:
            return [], {"Instance": inst, "Label": lab, "Samples": n, "Onset": np.nan, "End": np.nan}
        kind = EVENT[lab]
    else:
        r = (int(mock * n), n - 1)
        kind = "normal"
    rows = []
    for v, ch in enumerate(names):
        if ch.startswith("ESTADO"):
            continue
        x = X[:, v].astype(float)
        if not usable(x):
            continue
        x, miss = contiguous(x)
        rows += [dict(d, Missing=miss) for d in classify_events(
            "3W", x, [r], ch, [{"Event": inst, "Label": lab, "EventType": kind}])]
    return rows, {"Instance": inst, "Label": lab, "Samples": n, "Onset": r[0], "End": r[1]}


def main():
    """Classify every real well instance and write the tables."""
    files = {lab: sorted(glob.glob(os.path.join(SRC, str(lab), "WELL-*.mat"))) for lab in range(10)}
    with Pool(WORKERS) as pool:
        res = pool.map(one, [(p, lab, None) for lab in range(1, 10) for p in files[lab]], chunksize=4)
        inst = pd.DataFrame([r[1] for r in res])
        ev = pd.DataFrame([row for r in res for row in r[0]])
        rel = (inst["Onset"] / inst["Samples"]).dropna()
        mock = float(rel.median())
        rng = np.random.default_rng(0)
        normal = list(rng.choice(files[0], size=min(N_CONTROL, len(files[0])), replace=False))
        cres = pool.map(one, [(p, 0, mock) for p in normal], chunksize=4)
        cc = pd.DataFrame([row for r in cres for row in r[0]])
    inst["No normal part before"] = inst["Onset"] < 10
    ev.to_csv(os.path.join(CACHE, "w3_events.csv"), index=False, lineterminator="\n")
    cc.to_csv(os.path.join(CACHE, "w3_control.csv"), index=False, lineterminator="\n")
    inst.to_csv(os.path.join(CACHE, "w3_instances.csv"), index=False, lineterminator="\n")
    per = inst.groupby("Label").agg(Instances=("Instance", "size"),
                                    Without_event=("Onset", lambda s: int(s.isna().sum())),
                                    Event_at_start=("No normal part before", "sum"),
                                    Median_samples=("Samples", "median")).reset_index()
    per.insert(1, "Event", per["Label"].map(EVENT))
    ce = ev.groupby("Label").size().rename("Channel-events")
    per = per.merge(ce, on="Label", how="left")
    write_table(per, "w3_instances_by_label", "3W: real instances per event type",
                f"Event at start: the event interval begins in the first 10 s. Control: {len(normal)} normal "
                f"instances with a mock onset at {mock:.2f} of their length.")
    n_ts = int(inst["Samples"].sum())
    lab_ts = int((inst["End"] - inst["Onset"] + 1).fillna(0).sum())
    tot = pd.DataFrame([{"Dataset": "3W", "Sector": "oil wells, offshore", "Sampling": "1 s",
                         "Instances": len(inst), "Normal instances available": len(files[0]),
                         "Timestamps (event instances)": n_ts, "Labeled timestamps": lab_ts,
                         "Labeled share": lab_ts / n_ts, "Events": int(inst["Onset"].notna().sum()),
                         "Channel-events": len(ev)}])
    write_table(tot, "w3_totals", "3W: size and labeled share of the real instances with an event")
    print(tot.to_string())
    print(per.to_string())
    print(pd.crosstab(ev["Label"], ev["Class"]).to_string())
    print(cc["Class"].value_counts().to_string())


if __name__ == "__main__":
    main()
