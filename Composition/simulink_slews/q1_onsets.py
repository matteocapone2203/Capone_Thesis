"""
Missions 1 and 2, fitting half: share of fault onsets with a telecommand
shortly before (and after) the onset, against a circular-shift control.

Events: rows of labels.csv of the mission (longrun/real_events.labels) on the
fitting channels (mission 1: improve_data/fitting_downstream.fitting_channels;
mission 2: slews_common.channel_split, same rule); one event per ID, onset =
earliest start among its fitting-channel rows, category of the ID. Onsets
outside the telecommand span are dropped.

Windows: 10 min, 1 h and 1, 5, 30 median window durations of the mission
(relabeled metadata). Control: the execution times of the set are shifted
circularly by a uniform offset over the telecommand span (R repetitions),
which keeps the bursts and the rate of the set and breaks only the alignment
with the onsets. p = (1 + #control >= observed) / (1 + R).

Per type: number of onsets with an execution of the type within 1 h and
within 1 window before the onset, against the Poisson expectation of the
type's average rate (one-sided binomial tail).

Outputs (simulink_slews/results): q1_onsets_share.csv, q1_onsets_types.csv
Usage: python q1_onsets.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "improve_data"))
sys.path.insert(0, os.path.join(BS, "longrun"))
import slews_common as S  # noqa: E402

R = 500


def fitting(m):
    """Fitting-half channels of one mission."""
    if m == 1:
        import fitting_downstream as FD
        return list(FD.fitting_channels())
    meta = pd.read_csv(os.path.join(S.RELABEL, f"Dataset_AI_relabel_M{m}", "metadata.csv"), usecols=["Channel"])
    return S.channel_split(meta.Channel.unique())


def window_hours(m):
    """Median window length of one mission in hours."""
    meta = pd.read_csv(os.path.join(S.RELABEL, f"Dataset_AI_relabel_M{m}", "metadata.csv"),
                       usecols=["StartTime", "EndTime"])
    return float(np.median(S.seconds(meta.EndTime) - S.seconds(meta.StartTime)) / 3600)


def hits(times, onsets, lo, hi):
    """Boolean per onset: an element of the sorted times lies in [onset + lo, onset + hi)."""
    i0 = np.searchsorted(times, onsets + lo, "left")
    i1 = np.searchsorted(times, onsets + hi, "left")
    return i1 > i0


def main():
    """Share of fault onsets preceded by a telecommand, against a shuffled control."""
    import real_events as RE
    rng = np.random.default_rng(0)
    rows, trows = [], []
    for m in (1, 2):
        fit = set(fitting(m))
        lab = RE.labels(m)
        # Times in seconds independent of the datetime resolution of pandas.
        a, b = S.seconds(lab.StartTime), S.seconds(lab.EndTime)
        lab = lab.assign(t0=np.minimum(a, b), t1=np.maximum(a, b))
        lab = lab[lab.Channel.isin(fit)]
        ev = lab.groupby("ID").agg(onset=("t0", "min"), cat=("cat", "first"), n_ch=("Channel", "nunique"))
        tcs, prio = S.load_telecommands(m)
        allt = np.concatenate(list(tcs.values()))
        t_lo, t_hi = float(allt.min()), float(allt.max())
        span = t_hi - t_lo
        sets = S.telecommand_sets(tcs, prio, span / 86400)
        if m == 2:
            sets.pop("priority >= 2", None)
        ev = ev[(ev.onset >= t_lo) & (ev.onset <= t_hi)]
        wh = window_hours(m)
        wins = {"10 min": 600.0, "1 h": 3600.0, "1 window": wh * 3600, "5 windows": 5 * wh * 3600,
                "30 windows": 30 * wh * 3600}
        print(f"mission {m}: {len(fit)} fitting channels, {len(ev)} events in the telecommand span, "
              f"window {wh:.1f} h", flush=True)
        for cat in ("all", "Anomaly", "Rare_Event", "Comm_Gap"):
            on = ev.onset.values if cat == "all" else ev.onset[ev["cat"] == cat].values
            if len(on) == 0:
                continue
            for sname, t in sets.items():
                shifts = rng.uniform(0, span, R)
                ctrl_t = [np.sort((t - t_lo + s) % span + t_lo) for s in shifts]
                for wname, wsec in wins.items():
                    for side, lo, hi in (("before", -wsec, 0.0), ("after", 0.0, wsec)):
                        obs = hits(t, on, lo, hi).mean()
                        ctrl = np.array([hits(c, on, lo, hi).mean() for c in ctrl_t])
                        rows.append(dict(mission=m, category=cat, n_onsets=len(on), set=sname, window=wname,
                                         window_h=wsec / 3600, side=side, observed=obs,
                                         control_mean=ctrl.mean(), control_lo=np.percentile(ctrl, 2.5),
                                         control_hi=np.percentile(ctrl, 97.5),
                                         ratio=obs / ctrl.mean() if ctrl.mean() > 0 else np.nan,
                                         p=(1 + (ctrl >= obs).sum()) / (1 + R)))
            print(f"  {cat} done", flush=True)
        # Per type enrichment before the onsets.
        on = ev.onset.values
        for name, t in tcs.items():
            rate = len(t) / span
            for wname in ("1 h", "1 window"):
                wsec = wins[wname]
                h = hits(t, on, -wsec, 0.0)
                k = int(h.sum())
                if k < 3:
                    continue
                q = 1 - np.exp(-rate * wsec)
                cats = ev["cat"].values[h]
                trows.append(dict(mission=m, telecommand=name, priority=prio.get(name), per_day=rate * 86400,
                                  window=wname, onsets_hit=k, n_onsets=len(on), expected=q * len(on),
                                  ratio=k / (q * len(on)), p_binom=float(binom.sf(k - 1, len(on), q)),
                                  hit_anomaly=int((cats == "Anomaly").sum()),
                                  hit_rare=int((cats == "Rare_Event").sum())))
    d = pd.DataFrame(rows)
    S.write_csv(d, "q1_onsets_share.csv")
    t = pd.DataFrame(trows).sort_values(["mission", "window", "p_binom"])
    S.write_csv(t, "q1_onsets_types.csv")
    pd.set_option("display.width", 250)
    sel = d[(d.side == "before") & (d.category != "Comm_Gap")]
    print(sel.round(3).to_string())
    print(t.groupby(["mission", "window"]).head(8).round(4).to_string())


if __name__ == "__main__":
    main()
