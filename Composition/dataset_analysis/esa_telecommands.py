"""ESA-ADB missions 1-2: telecommands and listed mission events around the onsets of fault events.

For a time window w, a fault onset is 'preceded' by a telecommand when the command was executed
in [onset - w, onset], and 'followed' when it was executed in [onset, onset + w]. The share of
onsets preceded (followed) by a command is compared with the share expected for a time drawn
uniformly over the mission, which equals the fraction of the mission covered by the union of
the intervals [execution, execution + w]. For single telecommands the number of onsets with that
command in the window is compared with a binomial law with that probability; p-values are
Bonferroni-corrected over the telecommands of the mission. The listed mission events of
mission 2 (events.csv) are treated in the same way with their whole start-end interval.
Label sets: original labels and the corrected view (fault events with a visible
event-anchored window); onsets of events are the first labeled start over all channels.
"""
import os
import pickle
import zipfile

import numpy as np
import pandas as pd
from scipy import stats

from common import DATASETS, NS, write_table
from esa_common import FAULTS, load_mission

WINDOWS_S = (600, 3600)


def load_telecommands(m):
    """Execution times (sorted int64 ns) of every telecommand of a mission, and their priority."""
    d = os.path.join(DATASETS, f"ESA-Mission{m}")
    meta = pd.read_csv(os.path.join(d, "telecommands.csv"))
    out = {}
    for name in meta["Telecommand"]:
        p = os.path.join(d, "telecommands", name + ".zip")
        if not os.path.exists(p):
            continue
        with zipfile.ZipFile(p) as z:
            with z.open(z.infolist()[0]) as f:
                df = pickle.load(f)
        out[name] = np.sort(df.index.to_numpy().astype("datetime64[ns]").astype(np.int64))
    return out, dict(zip(meta["Telecommand"], meta["Priority"]))


def union_length(times, w, lo, hi):
    """Length of the union of [t, t + w] over the given sorted times, clipped to [lo, hi]."""
    t = times[(times >= lo - w) & (times <= hi)]
    if not len(t):
        return 0
    s = np.maximum(t, lo)
    e = np.minimum(t + w, hi)
    total, cur_s, cur_e = 0, s[0], e[0]
    for a, b in zip(s[1:], e[1:]):
        if a > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = a, b
        else:
            cur_e = max(cur_e, b)
    return total + cur_e - cur_s


def hits(times, onsets, w, side):
    """Boolean per onset: an execution lies in [onset - w, onset] (before) or [onset, onset + w] (after)."""
    if side == "before":
        i = np.searchsorted(times, onsets - w, side="left")
        return (i < len(times)) & (times[np.minimum(i, len(times) - 1)] <= onsets)
    i = np.searchsorted(times, onsets, side="left")
    return (i < len(times)) & (times[np.minimum(i, len(times) - 1)] <= onsets + w)


def interval_hits(s, e, onsets, margin):
    """Boolean per onset: inside some interval [s - margin, e + margin]."""
    out = np.zeros(len(onsets), bool)
    for a, b in zip(s - margin, e + margin):
        out |= (onsets >= a) & (onsets <= b)
    return out


def interval_coverage(s, e, margin, lo, hi):
    """Fraction of [lo, hi] covered by the union of the widened intervals."""
    order = np.argsort(s)
    a = np.clip(s[order] - margin, lo, hi)
    b = np.clip(e[order] + margin, lo, hi)
    total, cs, ce = 0, a[0], b[0]
    for x, y in zip(a[1:], b[1:]):
        if x > ce:
            total += ce - cs
            cs, ce = x, y
        else:
            ce = max(ce, y)
    return (total + ce - cs) / (hi - lo)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    totals, anyrows, enriched, evrows = [], [], [], []
    for m in (1, 2):
        rows, ev, chans, _ = load_mission(m)
        tcs, prio = load_telecommands(m)
        n_empty = sum(len(v) == 0 for v in tcs.values())
        tcs = {k: v for k, v in tcs.items() if len(v)}
        allt = np.sort(np.concatenate(list(tcs.values())))
        lo, hi = int(allt.min()), int(allt.max())
        lo = min(lo, int(ev["onset_ns"].min()))
        hi = max(hi, int(ev["end_ns"].max()))
        span = hi - lo
        n_exec = np.array([len(v) for v in tcs.values()])
        totals.append({"Mission": m, "Telecommands with executions": len(tcs),
                       "Telecommand files without executions": n_empty, "Executions": int(n_exec.sum()),
                       "Median executions per telecommand": float(np.median(n_exec)),
                       "Largest executions of one telecommand": int(n_exec.max()),
                       "Executions per day": n_exec.sum() / (span / NS / 86400),
                       "Telecommands with a single execution": int((n_exec == 1).sum()),
                       "First execution": str(np.datetime64(int(allt.min()), "ns"))[:19],
                       "Last execution": str(np.datetime64(int(allt.max()), "ns"))[:19]})
        fault = ev[ev["Category"].isin(FAULTS)]
        sets = {}
        for cat in list(FAULTS) + ["Anomaly + Rare Event"]:
            g = fault if cat == "Anomaly + Rare Event" else fault[fault["Category"] == cat]
            sets[("original", cat)] = np.sort(g["onset_ns"].to_numpy())
            sets[("corrected (visible events)", cat)] = np.sort(g.loc[g["Visible"], "onset_ns"].to_numpy())
        for w_s in WINDOWS_S:
            w = w_s * NS
            cov_any = union_length(allt, w, lo, hi) / span
            cov_tc = {k: union_length(v, w, lo, hi) / span for k, v in tcs.items()}
            for (ls, cat), on in sets.items():
                if len(on) < 5:
                    continue
                for side in ("before", "after"):
                    h = hits(allt, on, w, side)
                    k = int(h.sum())
                    anyrows.append({"Mission": m, "Label set": ls, "Events": cat, "Window": f"{w_s // 60} min",
                                    "Side": side, "Onsets": len(on), "With a telecommand": k,
                                    "Share": k / len(on), "Expected share at random times": cov_any,
                                    "p-value (binomial, one-sided)": stats.binom.sf(k - 1, len(on), cov_any)})
                    if ls != "original":
                        continue
                    for name, times in tcs.items():
                        q = cov_tc[name]
                        kk = int(hits(times, on, w, side).sum())
                        if kk < 3 or q <= 0:
                            continue
                        p = stats.binom.sf(kk - 1, len(on), q) * len(tcs)
                        if p < 0.05:
                            enriched.append({"Mission": m, "Events": cat, "Window": f"{w_s // 60} min", "Side": side,
                                             "Telecommand": name, "Priority": prio.get(name),
                                             "Executions": len(times), "Onsets with it": kk, "Onsets": len(on),
                                             "Share": kk / len(on), "Expected share": q, "Ratio": kk / len(on) / q,
                                             "p-value (Bonferroni)": min(p, 1.0)})
        if m == 2:
            me = pd.read_csv(os.path.join(DATASETS, "ESA-Mission2", "events.csv"))
            s = pd.to_datetime(me["StartTime"], utc=True, format="ISO8601").dt.tz_convert(None)
            e = pd.to_datetime(me["EndTime"], utc=True, format="ISO8601").dt.tz_convert(None)
            s = s.astype("datetime64[ns]").astype(np.int64).to_numpy()
            e = e.astype("datetime64[ns]").astype(np.int64).to_numpy()
            s, e = np.minimum(s, e), np.maximum(s, e)
            for margin_s in (0, 3600):
                cov = interval_coverage(s, e, margin_s * NS, lo, hi)
                for (ls, cat), on in sets.items():
                    if len(on) < 5:
                        continue
                    k = int(interval_hits(s, e, on, margin_s * NS).sum())
                    evrows.append({"Mission": m, "Label set": ls, "Events": cat, "Margin": f"{margin_s // 60} min",
                                   "Listed mission events": len(s), "Onsets": len(on), "Onsets inside": k,
                                   "Share": k / len(on), "Expected share at random times": cov,
                                   "p-value (binomial, one-sided)": stats.binom.sf(k - 1, len(on), cov)})
        print(f"mission {m} done", flush=True)
    write_table(pd.DataFrame(totals), "esa_telecommand_totals", "ESA-ADB: telecommands of missions 1 and 2",
                "Mission 3 has no telecommands. One execution = one time stamp of a telecommand file.")
    write_table(pd.DataFrame(anyrows), "esa_telecommand_around_onsets",
                "ESA-ADB: fault onsets with at least one telecommand shortly before or after",
                "Label sets as stated. Expected share = fraction of the mission within w after (before) some "
                "execution, i.e. the share for onsets placed at random times.")
    en = pd.DataFrame(enriched)
    if len(en):
        en = en.sort_values(["Mission", "Events", "Window", "Side", "p-value (Bonferroni)"])
    write_table(en, "esa_telecommand_enriched",
                "ESA-ADB: single telecommands found around fault onsets more often than at random times",
                "Label set: original labels. Only telecommands with at least 3 onsets in the window and a "
                "Bonferroni-corrected p-value below 0.05.")
    write_table(pd.DataFrame(evrows), "esa_mission2_listed_events",
                "ESA-ADB mission 2: fault onsets inside the listed mission events (events.csv)",
                "Label sets as stated. Margin widens each listed event on both sides. Expected share = fraction "
                "of the mission covered by the widened listed events.")
    print(pd.DataFrame(totals).to_string())
    print(pd.DataFrame(anyrows).to_string())
    if len(en):
        print(en.groupby(["Mission", "Events", "Window", "Side"]).size().to_string())
        print(en.head(40).to_string())
    print(pd.DataFrame(evrows).to_string())
