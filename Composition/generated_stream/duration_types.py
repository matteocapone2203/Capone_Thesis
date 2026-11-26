"""
Interval durations per incident type on the held-out half: real, frozen plans and speed-aware plans.

For every split, the held-out channels are those of generated_plan.py. The saved plans
(draw 0 of each split) are read without modification:
  frozen layer        results/generated_samples_plan_seed<s>.csv
  speed-aware choice  results/generated_speed_samples_chanrep_plan_seed<s>.csv
Real intervals come from the stream cache of the same channels. Lengths in samples are
converted to seconds through the window knots of the receiving channel (timing_metrics).

Per split, source and type:
  intervals           number of intervals
  median_s            median interval duration in seconds
  median_samples      median interval length in samples
  total_s_channel     labeled seconds per channel (union of the intervals of the type), mean over channels
  share_channels      share of held-out channels with at least one interval of the type

Outputs (results/): duration_types_rows.csv, duration_types_summary.csv, duration_types_run.log.
Usage: python duration_types.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generated_plan as GP  # noqa: E402

HE, EP, TM = GP.HE, GP.EP, GP.TM
OUT = GP.OUT
PLANS = {"frozen layer": "generated_samples_plan_seed{}.csv",
         "speed-aware choice": "generated_speed_samples_chanrep_plan_seed{}.csv"}


def union_len(a, b):
    """Total length of the union of the intervals [a, b)."""
    if len(a) == 0:
        return 0.0
    o = np.argsort(a)
    a, b = np.asarray(a, float)[o], np.asarray(b, float)[o]
    tot, s, e = 0.0, a[0], b[0]
    for x, y in zip(a[1:], b[1:]):
        if x > e:
            tot += e - s
            s, e = x, y
        else:
            e = max(e, y)
    return tot + e - s


def plan_events(path, chans):
    """Plan file as {channel: (category index, u0, u1)} over the given channels."""
    p = pd.read_csv(path)
    idx = {t: k for k, t in enumerate(EP.CATS)}
    out = {}
    for c in chans:
        g = p[p.channel == c]
        out[c] = (g.cat.map(idx).to_numpy(int), g.u0.to_numpy(float), g.u1.to_numpy(float))
    return out


def describe(seq, events, chans, typ):
    """Statistics of one type (or all types) over the given channels."""
    secs, samp, tot, lit = [], [], [], 0
    for c in chans:
        t0, t1, k = seq[c]
        kk, u0, u1 = events[c]
        m = np.ones(len(k), bool) if typ == "all" else (k == EP.CATS.index(typ))
        mu = np.ones(len(kk), bool) if typ == "all" else (np.asarray(kk) == EP.CATS.index(typ))
        secs.extend(np.clip(t1[m] - t0[m], 0, None))
        samp.extend(np.clip(np.asarray(u1, float)[mu] - np.asarray(u0, float)[mu], 0, None))
        tot.append(union_len(t0[m], t1[m]))
        lit += int(m.any())
    secs, samp = np.asarray(secs), np.asarray(samp)
    return dict(intervals=len(secs), median_s=float(np.median(secs)) if len(secs) else np.nan,
                median_samples=float(np.median(samp)) if len(samp) else np.nan,
                total_s_channel=float(np.mean(tot)), share_channels=lit / len(chans))


def main():
    """Compare interval durations per incident type on the held-out half."""
    logf = open(os.path.join(OUT, "duration_types_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")

    ch, starts, events = EP.load()
    K = TM.knots()
    names = np.unique(ch.index.values)
    rows = []
    for s in EP.SEEDS:
        rs = np.random.default_rng(s)
        half = set(rs.choice(names, len(names) // 2, replace=False))
        ref = [c for c in names if c in half]
        real = {c: events[c] for c in ref}
        sources = {"real": real}
        for name, pat in PLANS.items():
            path = os.path.join(OUT, pat.format(s))
            chans = set(pd.read_csv(path).channel)
            if not chans <= set(ref):
                raise RuntimeError(f"{path}: channels outside the held-out half")
            sources[name] = plan_events(path, ref)
        for src, evs in sources.items():
            seq = TM.sequences(ref, evs, K)
            for t in list(EP.CATS) + ["all"]:
                rows.append(dict(seed=s, source=src, type=t, **describe(seq, evs, ref, t)))
        log(f"split {s}: {len(ref)} held-out channels")
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "duration_types_rows.csv"), index=False, encoding="utf-8", lineterminator="\n")
    m = r.groupby(["type", "source"], sort=False)[["intervals", "median_s", "median_samples", "total_s_channel",
                                                    "share_channels"]].mean().reset_index()
    real = m[m.source == "real"].set_index("type")
    m["median_s_ratio"] = m.median_s / m.type.map(real.median_s)
    m["total_s_ratio"] = m.total_s_channel / m.type.map(real.total_s_channel)
    w = r.pivot_table(index=["seed", "type"], columns="source", values="median_s").reset_index()
    for name in PLANS:
        w[name + " ratio"] = w[name] / w["real"]
    m.to_csv(os.path.join(OUT, "duration_types_summary.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 220)
    log(m.round(3).to_string(index=False))
    log(w.round(2).to_string(index=False))
    logf.close()


if __name__ == "__main__":
    main()
