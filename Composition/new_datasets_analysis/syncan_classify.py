"""SynCAN (ETAS), synthetic CAN bus: class of every attack interval in the 20 decoded signals.

Source (read only): Datasets_Esterni/SynCAN/extracted_test_<type>/test_<type>.csv. Each row is one CAN
message: Label, Time (ms), ID (id1 to id10) and the values of the signals of that ID. During an attack
the label is 1 on every message, so the attack interval is a contiguous run of Label 1 in time; it is
mapped to the message stream of every signal. The dataset does not say which signal each attack acts
on, so all 20 signals are classified and the attack also counts at event level when at least one of
its signals has a class. Plateau, continuous and playback change the values of one signal; suppress
removes the messages of one ID and flooding adds messages, so these two act on timing more than on
values. An interval with fewer than 2 messages of a signal is counted, not classified.
Control: test_normal with mock intervals of the same durations as the classified attacks.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from new_common import CACHE, EXT, classify_events, write_table

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.join(EXT, "SynCAN")
TYPES = ["plateau", "continuous", "playback", "suppress", "flooding"]
PER_TYPE = 50
N_CONTROL = 100
WORKERS = 4


def read(kind):
    """Test file of one attack kind sorted by time."""
    d = pd.read_csv(os.path.join(ROOT, f"extracted_test_{kind}", f"test_{kind}.csv"))
    return d.sort_values("Time", kind="stable").reset_index(drop=True)


def runs(flag):
    """Start and end indices of the runs of true values."""
    f = np.r_[False, flag, False].astype(int)
    dd = np.diff(f)
    return list(zip(np.flatnonzero(dd == 1), np.flatnonzero(dd == -1) - 1))


def streams(d):
    """(signal name, message times, values) for every signal with values."""
    out = []
    for i, g in d.groupby("ID"):
        for k in range(1, 5):
            col = f"Signal{k}_of_ID"
            v = g[col].to_numpy(dtype=float)
            if np.isnan(v).all():
                continue
            out.append((f"{i} signal {k}", g["Time"].to_numpy(), v))
    return out


def classify(d, kind, intervals, chosen, label):
    """Rows for the chosen intervals (times in ms); all intervals stay out of the reference."""
    rows, empty = [], []
    for ch, t, v in streams(d):
        idx = [(int(np.searchsorted(t, a, "left")), int(np.searchsorted(t, b, "right")) - 1) for a, b in intervals]
        keep = [(j, r) for j, r in enumerate(idx) if r[1] - r[0] + 1 >= 2]
        rng = [r for _, r in keep]
        meta = [{"Event": f"{label} {j + 1}", "EventType": label, "Duration_ms": intervals[j][1] - intervals[j][0]}
                if j in chosen else None for j, _ in keep]
        rows += classify_events("SynCAN", v, rng, ch, meta)
        empty += [{"EventType": label, "Event": f"{label} {j + 1}", "Channel": ch}
                  for j, r in enumerate(idx) if j in chosen and r[1] - r[0] + 1 < 2]
    return rows, empty


def attack(kind):
    """Classify every attack interval of one kind."""
    d = read(kind)
    t = d["Time"].to_numpy()
    iv = [(t[s], t[e]) for s, e in runs(d["Label"].to_numpy() > 0)]
    rng = np.random.default_rng(TYPES.index(kind))
    chosen = set(rng.choice(len(iv), size=min(PER_TYPE, len(iv)), replace=False).tolist())
    rows, empty = classify(d, kind, iv, chosen, kind)
    info = {"Attack": kind, "Messages": len(d), "Duration_s": (t[-1] - t[0]) / 1000,
            "Attacks": len(iv), "Attacks classified": len(chosen),
            "Labeled share": float((d["Label"] > 0).mean()),
            "Median attack duration_s": float(np.median([b - a for a, b in iv]) / 1000)}
    return rows, empty, info, [iv[j][1] - iv[j][0] for j in sorted(chosen)]


def control(durations):
    """Control intervals of the normal file with the given durations."""
    d = read("normal")
    t = d["Time"].to_numpy()
    rng = np.random.default_rng(10)
    dur = rng.choice(durations, size=N_CONTROL, replace=True)
    # Non-overlapping mock intervals: one per equal slot of the recording.
    edges = np.linspace(t[0], t[-1], N_CONTROL + 1)
    iv = []
    for k, L in enumerate(dur):
        a = edges[k] + rng.uniform(0, max(edges[k + 1] - edges[k] - L, 0))
        iv.append((a, min(a + L, edges[k + 1])))
    rows, empty = classify(d, "normal", iv, set(range(len(iv))), "normal")
    return rows, empty


def main():
    """Classify every attack and control interval and write the tables."""
    with Pool(WORKERS) as pool:
        res = pool.map(attack, TYPES)
    ev = pd.DataFrame([r for x in res for r in x[0]])
    emp = pd.DataFrame([r for x in res for r in x[1]])
    info = pd.DataFrame([x[2] for x in res])
    durations = [L for x in res[:3] for L in x[3]]
    cr, ce = control(durations)
    cc, cemp = pd.DataFrame(cr), pd.DataFrame(ce)
    ev.to_csv(os.path.join(CACHE, "syncan_events.csv"), index=False, lineterminator="\n")
    cc.to_csv(os.path.join(CACHE, "syncan_control.csv"), index=False, lineterminator="\n")
    pd.concat([emp, cemp]).to_csv(os.path.join(CACHE, "syncan_empty.csv"), index=False, lineterminator="\n")
    info["Signal-events"] = info["Attack"].map(ev.groupby("EventType").size()).fillna(0).astype(int)
    info["Signal intervals without messages"] = info["Attack"].map(
        emp.groupby("EventType").size() if len(emp) else pd.Series(dtype=int)).fillna(0).astype(int)
    write_table(info, "syncan_attacks", "SynCAN: test files, attacks and classified subset",
                f"Control: test_normal with {N_CONTROL} mock intervals drawn from the durations of the "
                "classified plateau, continuous and playback attacks.")
    # Event level: an attack counts when at least one of its signals has a class.
    both = pd.concat([ev, cc], ignore_index=True)
    hit = both.assign(H=both["Class"] != "Unclassified").groupby(["EventType", "Event"])["H"].any()
    lvl = hit.groupby("EventType").agg(["size", "sum", "mean"]).rename(
        columns={"size": "Intervals", "sum": "With a classified signal", "mean": "Share"}).reset_index()
    write_table(lvl, "syncan_event_level", "SynCAN: attacks with at least one classified signal, against control")
    print(info.to_string())
    print(pd.crosstab(both["EventType"], both["Class"]).to_string())
    print(lvl.to_string())


if __name__ == "__main__":
    main()
