"""RflyMAD real flights: cross-channel structure of the injected faults.

Every flight carries one injected fault on one part (motor or one sensor), so the question is whether
the fault also appears on the signals of the other parts, and whether it changes how the signals move
together. Three measures, each read against the 51 fault-free flights with the mock fault interval of
rfly_classify.py:
1. Spread by group: share of the signals of each sensor group that receive a class (corrected rule)
   during a fault on another part, from the cached classification of rfly_classify.py.
2. Signal correlation: the 18 signals are put on a common 10 Hz grid (bin means, gaps held); for every
   signal pair the absolute Pearson correlation of block means inside the fault interval is compared
   with a window of the same length just before it (cross_channel_new.collect).
3. Onset order: per signal, the onset detector of onset_lag_new.py; per group, the earliest onset of its
   signals. Reports which groups react and how long after the faulty part.
"""
import os
import sys
import warnings
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

import cross_channel_new as cc
from new_common import CACHE, write_table
from onset_lag_new import onsets
from rfly_classify import CHANNELS, ROOT, TARGET, read_topic

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore", category=RuntimeWarning)
WORKERS = 4
STEP_US = 100_000
GROUPS = ["motor", "accelerometer", "gyroscope", "magnetometer", "barometer", "GPS"]
NAMES = [c[2] for c in CHANNELS]
GROUP_OF = {c[2]: c[3] for c in CHANNELS}


def grid_flight(job):
    """Signals of one flight on the 10 Hz grid, the interval indices and the per-signal onsets."""
    zname, prefix, t_start, t_end, t0, t1, meta = job
    with zipfile.ZipFile(os.path.join(ROOT, zname)) as z:
        topics = {}
        for topic, col, _, _ in CHANNELS:
            topics.setdefault(topic, []).append(col)
        data = {tp: read_topic(z, prefix, tp, cols) for tp, cols in topics.items()}
    n = int((t_end - t_start) // STEP_US) + 1
    X = np.full((len(CHANNELS), n), np.nan)
    for i, (topic, col, _, _) in enumerate(CHANNELS):
        d = data[topic]
        if d is None:
            continue
        b = ((d["timestamp"].to_numpy(dtype=float) - t_start) // STEP_US).astype(int)
        v = d[col].to_numpy(dtype=float)
        ok = (b >= 0) & (b < n) & np.isfinite(v)
        if ok.sum() < 2:
            continue
        s = pd.Series(v[ok]).groupby(b[ok]).mean()
        X[i, s.index.to_numpy()] = s.to_numpy()
        X[i] = pd.Series(X[i]).ffill().bfill().to_numpy()
    s = int((t0 - t_start) // STEP_US)
    e = min(int((t1 - t_start) // STEP_US), n - 1)
    keep = ~np.isnan(X).all(axis=1)
    chans = [c for c, k in zip(NAMES, keep) if k]
    Xk = X[keep]
    rows = cc.collect("RflyMAD", Xk, chans, [(meta["Event"], s, e, 0)], meta["Kind"])
    for r in rows:
        r.update({"Target": meta["Target"], "GroupA": GROUP_OF[r["A"]], "GroupB": GROUP_OF[r["B"]]})
    on, k, W = onsets(Xk, s, e, 0)
    orows = []
    if on is not None:
        for c, o in zip(chans, on):
            orows.append({"Event": meta["Event"], "Kind": meta["Kind"], "Target": meta["Target"],
                          "Mode": meta["Mode"], "Channel": c, "Group": GROUP_OF[c],
                          "Onset_s": o * STEP_US / 1e6, "k_s": k * STEP_US / 1e6, "Window_s": W * STEP_US / 1e6})
    return rows, orows


def spread_table():
    """Share of classified channels per group, events against control."""
    ev = pd.read_csv(os.path.join(CACHE, "rfly_events.csv"))
    ct = pd.read_csv(os.path.join(CACHE, "rfly_control.csv"))
    ctl = ct.assign(V=ct["Class"] != "Unclassified").groupby("Group")["V"].agg(["mean", "size"])
    rows = []
    for (tg, grp), g in ev.groupby(["Target", "Group"]):
        v = (g["Class"] != "Unclassified")
        p, n = float(v.mean()), len(v)
        pc, nc = float(ctl.loc[grp, "mean"]), int(ctl.loc[grp, "size"])
        se = np.sqrt(p * (1 - p) / n + pc * (1 - pc) / nc)
        rows.append({"Fault on": tg, "Signal group": grp, "Role": "faulty part" if tg == grp else "other part",
                     "Signal-events": n, "Share with a class": p, "Control share": pc,
                     "Excess": p - pc, "Above control": bool(p - pc > 2 * se)})
    return pd.DataFrame(rows)


def main():
    """Measure the cross-channel structure of the injected faults and write the tables."""
    idx = pd.read_csv(os.path.join(CACHE, "rfly_index.csv"), dtype={"InjectIDs": str})
    idx["InjectIDs"] = idx["InjectIDs"].fillna("").str.replace(".0", "", regex=False)
    fault = idx[idx["Onset_us"].notna()].copy()
    fault["Target"] = fault["InjectIDs"].map(TARGET)
    fault["Span_s"] = (fault["LastInject_us"] - fault["Onset_us"]) / 1e6
    free = idx[idx["Group"] == "no fault"].copy()
    med = fault.groupby("Mode")[["Onset_s", "Span_s"]].median()
    jobs = [(r.Zip, r.LogPrefix, r.LogStart_us, r.LogEnd_us, r.Onset_us, r.LastInject_us,
             {"Event": r.Flight, "Target": r.Target, "Mode": r.Mode, "Kind": "event"})
            for r in fault.itertuples()]
    for r in free.itertuples():
        on = r.LogStart_us + med.loc[r.Mode, "Onset_s"] * 1e6
        jobs.append((r.Zip, r.LogPrefix, r.LogStart_us, r.LogEnd_us, on, on + med.loc[r.Mode, "Span_s"] * 1e6,
                     {"Event": r.Flight, "Target": "none", "Mode": r.Mode, "Kind": "control"}))
    with Pool(WORKERS) as pool:
        out = pool.map(grid_flight, jobs, chunksize=4)
    R = pd.DataFrame([q for rr, _ in out for q in rr])
    O = pd.DataFrame([q for _, oo in out for q in oo])
    R["Rise"] = R["AbsInside"] - R["AbsBefore"]
    R.to_csv(os.path.join(CACHE, "rfly_cross_pairs.csv"), index=False, lineterminator="\n")
    O.to_csv(os.path.join(CACHE, "rfly_cross_onsets.csv"), index=False, lineterminator="\n")

    S = spread_table()
    write_table(S, "rfly_cross_spread", "RflyMAD: share of each signal group with a class, per faulty part",
                "Corrected rule. Control: the same signal group in the fault-free flights with the mock interval. "
                "Above control: excess over two standard errors.")

    # Correlation: pairs within one group and pairs across groups, split by whether the faulty part is involved.
    R["Pair"] = np.where(R["GroupA"] == R["GroupB"], "same group", "different groups")
    R["Involves faulty part"] = (R["GroupA"] == R["Target"]) | (R["GroupB"] == R["Target"])
    rows = []
    for tg in ["all"] + sorted(fault["Target"].dropna().unique()):
        e = R[R["Kind"] == "event"] if tg == "all" else R[(R["Kind"] == "event") & (R["Target"] == tg)]
        c = R[R["Kind"] == "control"]
        for pair in ["same group", "different groups"]:
            for inv in ([None] if tg == "all" else [True, False]):
                ee = e[e["Pair"] == pair] if inv is None else e[(e["Pair"] == pair) & (e["Involves faulty part"] == inv)]
                cc_ = c[c["Pair"] == pair]
                if inv is not None:
                    cc_ = cc_[(cc_["GroupA"] == tg) | (cc_["GroupB"] == tg)] if inv else \
                        cc_[(cc_["GroupA"] != tg) & (cc_["GroupB"] != tg)]
                if len(ee) == 0:
                    continue
                rows.append({"Fault on": tg, "Pairs": pair,
                             "With the faulty part": "" if inv is None else ("yes" if inv else "no"),
                             "Pair-events": len(ee), "Median |r| before": ee["AbsBefore"].median(),
                             "Median |r| inside": ee["AbsInside"].median(),
                             f"Share rising over {cc.JUMP}": float((ee["Rise"] > cc.JUMP).mean()),
                             "Control median |r| before": cc_["AbsBefore"].median(),
                             "Control median |r| inside": cc_["AbsInside"].median(),
                             f"Control share rising over {cc.JUMP}": float((cc_["Rise"] > cc.JUMP).mean())})
    C = pd.DataFrame(rows)
    write_table(C, "rfly_cross_corr", "RflyMAD: signal-pair correlation inside the fault and just before it",
                "Absolute Pearson correlation of block means on a 10 Hz grid. Control: fault-free flights; for a "
                "faulty part, the control uses the pairs of the same groups.")

    # Onsets per group: earliest signal of the group; reaction share and delay after the faulty part.
    G = O.groupby(["Kind", "Event", "Target", "Group"])["Onset_s"].min().reset_index()
    orows = []
    for tg in sorted(fault["Target"].dropna().unique()):
        e = G[(G["Kind"] == "event") & (G["Target"] == tg)]
        own = e[e["Group"] == tg].set_index("Event")["Onset_s"]
        for grp in GROUPS:
            q = e[e["Group"] == grp].set_index("Event")["Onset_s"]
            cq = G[(G["Kind"] == "control") & (G["Group"] == grp)]["Onset_s"]
            lag = (q - own.reindex(q.index)).dropna() if grp != tg else pd.Series(dtype=float)
            orows.append({"Fault on": tg, "Signal group": grp, "Flights": len(q),
                          "Share reacting": float(q.notna().mean()) if len(q) else np.nan,
                          "Control share reacting": float(cq.notna().mean()) if len(cq) else np.nan,
                          "Median onset after injection_s": float(q.median()) if q.notna().any() else np.nan,
                          "Flights with both reacting": len(lag),
                          "Median delay after the faulty part_s": float(lag.median()) if len(lag) else np.nan,
                          "Share reacting after the faulty part": float((lag > 0).mean()) if len(lag) else np.nan})
    T = pd.DataFrame(orows)
    write_table(T, "rfly_cross_onsets", "RflyMAD: which signal groups react to the fault, and when",
                "Onset: first time the moving mean of a signal stays more than 4 reference standard deviations "
                "away for k samples (onset_lag_new.py); group onset: earliest of its signals. Control: the same "
                "detector on the mock interval of the fault-free flights.")
    pd.set_option("display.width", 250)
    print(S.to_string())
    print(C.to_string())
    print(T.to_string())


if __name__ == "__main__":
    main()
