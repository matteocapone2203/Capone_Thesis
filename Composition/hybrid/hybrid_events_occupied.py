"""
Hybrid event layer with durations in samples and an occupancy rule on every
channel.

In the hybrid layer with durations in samples (hybrid_events_samples.py) the
incident onsets come from the fitted point process and the channel rows are
copied from real incidents, independently of what is already happening on the
receiving channel. A new interval can therefore start while the channel is
still inside an earlier one. On the held-out half of ESA Mission 1 this
happens after 5% to 6% of the intervals, against 1.5% in the real channels,
and the link between the duration of an interval and the quiet time that
follows it on the same channel is lost (per-channel Spearman correlation
about 0.04, real about 0.15).

This variant keeps the fitted process, the matched pairing and the random
draws of hybrid_events_samples.py unchanged (same generator seeds, same
onsets before the rule) and applies one rule per channel after placement:

  drop    an onset that falls inside an open interval of the same channel is
          removed
  merge   an onset that falls inside an open interval of the same channel
          extends that interval to the later of the two ends; the category
          and the source of the first interval are kept

Metrics: the timing metrics of timing_model/timing_metrics.py, plus
  duration-quiet   per channel, Spearman correlation between the log duration
                   of an interval and the log quiet time from its end (or the
                   latest end so far) to the next onset; W1 between the channel
                   values, divided by the distance between the real halves
  overlap share    share of intervals whose next onset falls before the latest
                   end so far
and the labeled-window share per held-out channel, as in
hybrid_events_samples.py.

Outputs (hybrid/results, new names; earlier outputs are kept):
  hybrid_occupied_event_seeds.csv    distances per seed, generator and metric
  hybrid_occupied_event_table.csv    mean distances and ratios
  hybrid_occupied_event_values.csv   summary values
  hybrid_occupied_label_share.csv    labeled-window share per held-out channel and seed
  hybrid_occupied_dq.csv             duration-quiet and overlap per seed, generator and draw
  hybrid_plan_occupied_<rule>_seed<s>.csv   first draw, held-out channels
  hybrid_occupied_run.log

Usage: python hybrid_events_occupied.py
"""
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance

import hybrid_events as HE
import hybrid_events_samples as HSS

EP, TM, HM = HE.EP, HE.TM, HE.HM
OUT = HE.OUT
VARIANT = HE.PLAN_VARIANT
BASE_NAME = HSS.NAME
RULES = ("drop", "merge")
NAMES = {r: f"incidents, full (matched pairing, durations in samples, occupied channel: {r})" for r in RULES}


def occupy(syn, src, rule):
    """Applies the occupancy rule to the intervals of every channel (sorted by onset)."""
    out_syn, out_src = {}, {}
    for c, (cat, u0, u1) in syn.items():
        kc, k0, k1, ks = [], [], [], []
        end = -np.inf
        for i in range(len(u0)):
            if u0[i] < end:
                if rule == "merge":
                    k1[-1] = max(k1[-1], u1[i])
                    end = k1[-1]
                continue
            kc.append(cat[i])
            k0.append(u0[i])
            k1.append(u1[i])
            ks.append(src[c][i])
            end = u1[i]
        out_syn[c] = (np.array(kc, int), np.array(k0, float), np.array(k1, float))
        out_src[c] = ks
    return out_syn, out_src


def duration_quiet(seq):
    """Per-channel Spearman correlation of log duration and log following quiet; overlap share."""
    per, ov, n = [], 0, 0
    for c, (t0, t1, _) in seq.items():
        if len(t0) < 2:
            continue
        end = np.maximum.accumulate(t1)
        ov += int((t0[1:] < end[:-1]).sum())
        n += len(t0) - 1
        a = np.log10(1.0 + np.clip(t1[:-1] - t0[:-1], 0, None))
        b = np.log10(1.0 + np.clip(t0[1:] - end[:-1], 0, None))
        if len(a) >= TM.MIN_GAPS and a.std() > 0 and b.std() > 0:
            per.append(spearmanr(a, b)[0])
    return np.array(per), ov / max(n, 1)


def main():
    """Build the incident plans with durations in samples and the occupancy rule."""
    logf = open(os.path.join(OUT, "hybrid_occupied_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t_start = time.time()
    ch, starts, events = EP.load()
    K = TM.knots()
    spans = HE.window_spans()
    ev = pd.read_csv(os.path.join(EP.CACHE, "real_M1_events.csv"))
    ev["pos"] = HE.positions(ev)
    names = np.unique(ch.index.values)
    tspan = {c: K[c][1][-1] - K[c][1][0] for c in names}
    nwin = {c: len(starts[c]) for c in names}
    length = {c: float(starts[c][-1] + EP.WINDOW) for c in names}
    T0 = min(K[c][1][0] for c in names)
    T1 = max(K[c][1][-1] for c in names)
    tc = HM.load_mission(1)["tc"]
    vi = list(HE.VARIANTS).index(VARIANT)
    gens = [BASE_NAME] + [NAMES[r] for r in RULES]
    rows, vals, shares, dq = [], [], [], []
    for s in EP.SEEDS:
        rs = np.random.default_rng(s)
        half = set(rs.choice(names, len(names) // 2, replace=False))
        ref = [c for c in names if c in half]
        fit = [c for c in names if c not in half]
        seq_ref, seq_fit = TM.sequences(ref, events, K), TM.sequences(fit, events, K)
        real_ref, real_fit = TM.metrics(seq_ref, tspan), TM.metrics(seq_fit, tspan)
        dq_ref, ov_ref = duration_quiet(seq_ref)
        dq_fit, ov_fit = duration_quiet(seq_fit)
        for k, v in TM.dist(real_fit, real_ref).items():
            rows.append(dict(seed=s, generator="real (other half)", metric=k, W1=v))
        rows.append(dict(seed=s, generator="real (other half)", metric="duration-quiet",
                         W1=wasserstein_distance(dq_fit, dq_ref)))
        vals.append(dict(seed=s, generator="real (held-out half)", **TM.values(real_ref)))
        dq.append(dict(seed=s, generator="real (held-out half)", draw=-1, dq_median=np.median(dq_ref), overlap=ov_ref))
        dq.append(dict(seed=s, generator="real (other half)", draw=-1, dq_median=np.median(dq_fit), overlap=ov_fit))
        for c in ref:
            shares.append(dict(seed=s, channel=c, source="real (held-out half)",
                               share=HSS.label_share(starts[c], events[c]), windows=nwin[c]))
        inc = HE.incident_table(ev, fit, K)
        t0 = time.time()
        H = HE.Hybrid(inc, VARIANT, T0, T1, tc)
        # Same random streams as hybrid_events_samples.py: identical onsets and pairings before the rule.
        draws = [H.draw(rng) for rng in [np.random.default_rng([s, 77, vi])] for _ in range(EP.N_DRAWS)]
        rng = np.random.default_rng([s, 78, 1])
        acc = {g: [] for g in gens}
        for d, draw in enumerate(draws):
            syn0, src0, partner = HSS.place_samples(draw, ref, fit, K, spans, length, rng, (nwin, tspan), events)
            versions = {BASE_NAME: (syn0, src0)}
            for r in RULES:
                versions[NAMES[r]] = occupy(syn0, src0, r)
            for g, (syn, src) in versions.items():
                seq = TM.sequences(ref, syn, K)
                st = TM.metrics(seq, tspan)
                dqs, ov = duration_quiet(seq)
                dd = TM.dist(st, real_ref)
                dd["duration-quiet"] = wasserstein_distance(dqs, dq_ref) if len(dqs) else np.nan
                acc[g].append((dd, TM.values(st)))
                dq.append(dict(seed=s, generator=g, draw=d, dq_median=np.median(dqs) if len(dqs) else np.nan,
                               overlap=ov))
                if d == 0:
                    for c in ref:
                        shares.append(dict(seed=s, channel=c, source=g, share=HSS.label_share(starts[c], syn[c]),
                                           windows=nwin[c]))
                    if g != BASE_NAME:
                        rule = [r for r in RULES if NAMES[r] == g][0]
                        plan = [dict(channel=c, source=a, position=p, cat=EP.CATS[k], u0=u0, u1=u1)
                                for c in ref for (a, p), k, u0, u1 in zip(src[c], *syn[c])]
                        pd.DataFrame(plan, columns=["channel", "source", "position", "cat", "u0", "u1"]).to_csv(
                            os.path.join(OUT, f"hybrid_plan_occupied_{rule}_seed{s}.csv"), index=False)
        for g in gens:
            for k in acc[g][0][0]:
                rows.append(dict(seed=s, generator=g, metric=k, W1=np.nanmean([a[0][k] for a in acc[g]])))
            vals.append(dict(seed=s, generator=g, **{k: np.nanmean([a[1][k] for a in acc[g]]) for k in acc[g][0][1]}))
        log(f"seed {s}: {len(inc)} fitting incidents ({time.time() - t0:.0f} s)")
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "hybrid_occupied_event_seeds.csv"), index=False)
    m = r.groupby(["metric", "generator"]).W1.mean().reset_index()
    base = m[m.generator == "real (other half)"].set_index("metric").W1
    m["ratio"] = m.W1 / m.metric.map(base)
    m.to_csv(os.path.join(OUT, "hybrid_occupied_event_table.csv"), index=False)
    v = pd.DataFrame(vals).groupby("generator").mean(numeric_only=True).drop(columns="seed")
    v.to_csv(os.path.join(OUT, "hybrid_occupied_event_values.csv"))
    sh = pd.DataFrame(shares)
    sh.to_csv(os.path.join(OUT, "hybrid_occupied_label_share.csv"), index=False)
    q = pd.DataFrame(dq)
    q.to_csv(os.path.join(OUT, "hybrid_occupied_dq.csv"), index=False)
    pd.set_option("display.width", 250)
    log(m.pivot(index="metric", columns="generator", values="ratio").round(2).to_string())
    log(v.T.round(3).to_string())
    log(q.groupby("generator")[["dq_median", "overlap"]].mean().round(3).to_string())
    real = sh[sh.source == "real (held-out half)"].set_index(["seed", "channel"]).share
    for g in gens:
        x = sh[sh.source == g].set_index(["seed", "channel"]).share.reindex(real.index)
        log(f"{g}: mean labeled share {x.mean():.3f} (real {real.mean():.3f}), "
            f"mean absolute difference {(x - real).abs().mean():.3f}")
    log(f"done ({time.time() - t_start:.0f} s)")
    logf.close()


if __name__ == "__main__":
    main()
