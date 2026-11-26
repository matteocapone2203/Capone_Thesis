"""voraus-AD (100 Hz), industrial robot pick-and-place: class of every anomalous episode in the robot signals.

Source: cache/voraus_100hz_v7.mat (written by voraus_parquet_to_mat.m and voraus_to_v7.m): 2122 episodes
(samples) of the same pick-and-place cycle, 28 measured signals (per joint motor torque, motor current,
joint velocity and electrical power; robot-level voltage and currents).
The label is given per episode, not per timestamp: an anomalous episode carries the anomaly over its whole
length, so there is no fault-free part before it. The reference is therefore a normal episode of the
same cycle placed before it: the series is [normal episode, anomalous episode] and the interval is the
anomalous episode. The category names are not in the files; categories are reported by their code.
Control: [normal episode, another normal episode], with the second one as the mock interval.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.io import loadmat

from new_common import CACHE, classify_events, write_table

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PER_CATEGORY = 20
N_CONTROL = 200
WORKERS = 4
_D = {}


def init():
    """Load the robot signals into the worker process."""
    m = loadmat(os.path.join(CACHE, "voraus_100hz_v7.mat"))
    _D["X"] = m["X"]
    _D["names"] = [n.strip() for n in m["names"]]
    sample = np.ravel(m["sample"]).astype(int)
    order = np.argsort(sample, kind="stable")
    bounds = np.flatnonzero(np.diff(sample[order])) + 1
    _D["rows"] = dict(zip(np.unique(sample), np.split(order, bounds)))


def pair(args):
    """Classify one anomalous episode against its reference episode."""
    ref, ep, meta = args
    a, b = _D["rows"][ref], _D["rows"][ep]
    rows = []
    for v, ch in enumerate(_D["names"]):
        x = np.r_[_D["X"][a, v], _D["X"][b, v]].astype(float)
        rows += classify_events("voraus-AD", x, [(len(a), len(a) + len(b) - 1)], ch,
                                [dict(meta, Reference=int(ref))])
    return rows


def main():
    """Classify every anomalous episode and write the tables."""
    m = loadmat(os.path.join(CACHE, "voraus_100hz_v7.mat"), variable_names=["sample", "anomaly", "category"])
    s, an, cat = (np.ravel(m[k]).astype(int) for k in ("sample", "anomaly", "category"))
    ep = pd.DataFrame({"sample": s, "anomaly": an, "category": cat}).groupby("sample").agg(
        anomaly=("anomaly", "max"), category=("category", "first"), rows=("anomaly", "size")).reset_index()
    rng = np.random.default_rng(0)
    normal = ep.loc[ep["anomaly"] == 0, "sample"].to_numpy()
    jobs, chosen = [], []
    for c, g in ep[ep["anomaly"] == 1].groupby("category"):
        pick = rng.choice(g["sample"].to_numpy(), size=min(PER_CATEGORY, len(g)), replace=False)
        chosen += list(pick)
        jobs += [(int(rng.choice(normal)), int(p), {"Event": f"episode {p}", "EventType": f"category {c}",
                                                     "Category": int(c)}) for p in pick]
    cjobs = []
    for _ in range(N_CONTROL):
        r, p = rng.choice(normal, size=2, replace=False)
        cjobs.append((int(r), int(p), {"Event": f"episode {p}", "EventType": "normal", "Category": -1}))
    with Pool(WORKERS, initializer=init) as pool:
        ev = pd.DataFrame([r for rr in pool.map(pair, jobs, chunksize=4) for r in rr])
        cc = pd.DataFrame([r for rr in pool.map(pair, cjobs, chunksize=4) for r in rr])
    ev.to_csv(os.path.join(CACHE, "voraus_events.csv"), index=False, lineterminator="\n")
    cc.to_csv(os.path.join(CACHE, "voraus_control.csv"), index=False, lineterminator="\n")
    per = ep.groupby(["anomaly", "category"]).agg(Episodes=("sample", "size"),
                                                  Median_rows=("rows", "median")).reset_index()
    per["Classified"] = [int((ep.loc[ep["category"] == c, "sample"].isin(chosen)).sum()) if a else 0
                         for a, c in zip(per["anomaly"], per["category"])]
    write_table(per, "voraus_episodes", "voraus-AD: episodes per anomaly flag and category code",
                f"At most {PER_CATEGORY} anomalous episodes per category are classified, each against a "
                f"random normal episode; control: {N_CONTROL} pairs of normal episodes.")
    n_rows = int(ep["rows"].sum())
    lab = int(ep.loc[ep["anomaly"] == 1, "rows"].sum())
    tot = pd.DataFrame([{"Dataset": "voraus-AD", "Sector": "industrial robot", "Sampling": "100 Hz",
                         "Episodes": len(ep), "Anomalous episodes": int(ep["anomaly"].sum()),
                         "Timestamps": n_rows, "Signals classified": len(ev["Channel"].unique()),
                         "Labeled timestamps": lab, "Labeled share": lab / n_rows,
                         "Events classified": len(jobs), "Channel-events": len(ev)}])
    write_table(tot, "voraus_totals", "voraus-AD: size and labeled share")
    print(tot.to_string())
    print(per.to_string())
    print(pd.crosstab(ev["Category"], ev["Class"]).to_string())
    print(cc["Class"].value_counts().to_string())


if __name__ == "__main__":
    main()
