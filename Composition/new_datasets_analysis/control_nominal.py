"""Control: the corrected rule applied to fault-free intervals with the same lengths as the events.

A class found on a fault-free interval is a false class. The share of false classes is the floor
against which the share of real events with a class is read.
CATS: random intervals in the nominal-only first part, matched to each event length and channel.
MetroPT-3: random intervals at least one day away from every reported leak, matched to each leak.
Marine: in each run, the part before the onset, with a mock onset half way.
ALFA: fault-free flights and the part before the onset of the failure flights, mock onset at the
same relative position as the median real onset.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import scipy.io as sio

from new_common import CACHE, EXT, TABLES, classify_events, contiguous, write_table

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RNG = np.random.default_rng(20261103)
TELEMETRY = ["bed1", "bed2", "bfo1", "bfo2", "bso1", "bso2", "bso3", "ced1", "cfo1", "cso1"]


def cats():
    """Control intervals of CATS classified with the corrected rule."""
    m = sio.loadmat(os.path.join(CACHE, "cats_data.mat"))
    names = [str(n[0]) if not isinstance(n, str) else n for n in m["numeric_names"].ravel()]
    X = pd.DataFrame(m["X"], columns=names)
    ev = pd.read_csv(os.path.join(CACHE, "cats_events.csv"))
    root = ev[ev["Role"] == "root cause"]
    n0 = int(root["Start"].min())
    rows = []
    for _, r in root.iterrows():
        L = int(r["Length"])
        s = int(RNG.integers(L, n0 - 2 * L))
        for ch in TELEMETRY:
            q = classify_events("CATS", X[ch].to_numpy(dtype=float), [(s, s + L - 1)], ch,
                                [{"Event": int(r["Event"]), "Role": "root cause" if ch == r["Channel"] else "other"}])
            rows += q
    return pd.DataFrame(rows)


def metropt():
    """Control intervals of MetroPT-3 classified with the corrected rule."""
    from metropt_classify import ANALOG, LEAKS
    p = os.path.join(EXT, "MetroPT3", "extracted_metropt3", "MetroPT3(AirCompressor).csv")
    df = pd.read_csv(p, usecols=["timestamp"] + ANALOG)
    ts = pd.to_datetime(df["timestamp"]).values
    bad = np.zeros(len(df), dtype=bool)
    leaks = []
    for a, b in LEAKS:
        s = int(np.searchsorted(ts, np.datetime64(pd.Timestamp(a))))
        e = int(np.searchsorted(ts, np.datetime64(pd.Timestamp(b)), side="right")) - 1
        leaks.append(e - s + 1)
        lo = np.searchsorted(ts, ts[s] - np.timedelta64(1, "D"))
        hi = np.searchsorted(ts, ts[e] + np.timedelta64(1, "D"))
        bad[lo:hi] = True
    rows = []
    for k, L in enumerate(leaks, 1):
        got = 0
        while got < 10:
            s = int(RNG.integers(L, len(df) - 2 * L))
            if bad[s - L:s + 2 * L].any():
                continue
            got += 1
            for ch in ANALOG:
                rows += classify_events("MetroPT-3", df[ch].to_numpy(dtype=float), [(s, s + L - 1)], ch,
                                        [{"Event": f"{k}-{got}"}])
    return pd.DataFrame(rows)


def marine():
    """Control intervals of the Marine dataset classified with the corrected rule."""
    from marine_classify import ROOT, TIME, read
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "*", "*.csv"))):
        d = read(f)
        st = pd.to_numeric(d["Anomaly State"], errors="coerce").fillna(0).to_numpy() > 0
        if st.all() or not st.any():
            continue
        s = int(np.argmax(st))
        h = s // 2
        name = os.path.splitext(os.path.basename(f))[0]
        for c in [c for c in d.columns if c not in TIME]:
            v = pd.to_numeric(d[c], errors="coerce").to_numpy()[:s]
            if np.isnan(v).all():
                continue
            x, _ = contiguous(v)
            if np.std(x) == 0:
                continue
            rows += classify_events("Marine Engine Fault", x, [(h, s - 1)], c, [{"Event": name}])
    return pd.DataFrame(rows)


def alfa():
    """Control intervals of ALFA classified with the corrected rule."""
    from alfa_classify import CHANNELS, ROOT
    fl = pd.read_csv(os.path.join(TABLES, "alfa_flights.csv"))
    pos = float((fl["Onset_s"] / fl["Duration_s"]).median())
    rows = []
    for _, f in fl.iterrows():
        if f["Failure"] == "no ground truth":
            continue
        for name, col, label in CHANNELS:
            g = glob.glob(os.path.join(ROOT, f["Flight"], f"*mavros-{name}.csv"))[0]
            d = pd.read_csv(g)
            x, _ = contiguous(d[col].to_numpy())
            if not np.isnan(f["Onset_s"]):
                t = d["%time"].to_numpy(dtype=float)
                cut = int(np.searchsorted(t, t[0] + f["Onset_s"] * 1e9))
                x = x[:cut]
            s = int(round(pos * len(x)))
            if s < 10 or len(x) - s < 10:
                continue
            kind = "fault-free flight" if np.isnan(f["Onset_s"]) else "before the failure"
            rows += classify_events("ALFA", x, [(s, len(x) - 1)], label, [{"Event": f["Flight"], "Part": kind}])
    return pd.DataFrame(rows)


def main():
    """Classify the control intervals of every dataset and write the tables."""
    out, summ = {}, []
    for k, fn in (("cats", cats), ("metropt", metropt), ("marine", marine), ("alfa", alfa)):
        c = fn()
        c.to_csv(os.path.join(CACHE, f"{k}_control.csv"), index=False, lineterminator="\n")
        real = pd.read_csv(os.path.join(CACHE, f"{k}_events.csv"))
        if k == "cats":
            pairs = [("root-cause channel", c[c["Role"] == "root cause"], real[real["Role"] == "root cause"]),
                     ("other telemetry channels", c[c["Role"] == "other"], real[real["Role"] == "other"])]
        else:
            pairs = [("all classified channels", c, real)]
        for unit, cc, rr in pairs:
            row = {"Dataset": c["Dataset"].iloc[0], "Channels": unit,
                   "Real channel-events": len(rr), "Real share with a class": float((rr["Class"] != "Unclassified").mean()),
                   "Control channel-events": len(cc),
                   "Control share with a class": float((cc["Class"] != "Unclassified").mean())}
            for cl in ["Bias", "Drifting", "Erratic_Behavior", "Spikes"]:
                row[f"Real {cl}"] = int((rr["Class"] == cl).sum())
                row[f"Control {cl}"] = int((cc["Class"] == cl).sum())
            summ.append(row)
        print(k, "done", flush=True)
    t = pd.DataFrame(summ)
    write_table(t, "new_control_nominal", "Real events against fault-free control intervals of the same length",
                "Control: the same rule on intervals without a labeled fault (see the script header for how they "
                "are drawn). A class on a control interval is a false class. Real classes well above the control "
                "rate are evidence of the fault; classes near it are not.")
    print(t.to_string())


if __name__ == "__main__":
    main()
