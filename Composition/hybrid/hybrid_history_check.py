"""
Is the real held-out half a typical draw of the hybrid event layer?

The ratios of hybrid_events*.py divide the distance between the synthetic and
the real held-out half by the distance between the two real halves. The two
real halves share one mission history: the same incidents reach channels of
both halves at the same times, so their per-channel statistics move together.
A synthetic draw has a history of its own, so even a generator that matches
the real process exactly sits further from the real half than the other real
half does. This script measures that effect and tests the real half against
the spread of the generator itself.

For each split of event_process.py (six seeds), N_DRAWS independent plans of
the hybrid layer with durations in samples are drawn for the held-out
channels, without and with the occupied-channel rule (hybrid_events_occupied.py,
rule "drop"; the rule is applied to the same plans). For every metric of
timing_metrics.py and for the duration-quiet correlation:

  synthetic vs real         mean distance between a draw and the real half
  synthetic vs synthetic    mean distance between two draws
  history ratio             synthetic vs real divided by synthetic vs synthetic;
                            about 1 when the real half is as far from the
                            draws as the draws are from each other
  p-value                   the score of a set is its mean distance to the
                            draws (itself excluded); p = (1 + number of draws
                            with a score at least that of the real half) /
                            (N_DRAWS + 1); a small p means that the real half
                            lies outside the spread of the draws

Distances as in timing_metrics.dist (Wasserstein-1, absolute difference of the
means for co-occurrence).

Outputs (hybrid/results, new names):
  hybrid_history_seeds.csv   per seed, generator and metric
  hybrid_history_table.csv   means over the seeds, number of seeds with p below 0.05
  hybrid_history_run.log
Usage: python hybrid_history_check.py
"""
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

import hybrid_events as HE
import hybrid_events_samples as HSS
import hybrid_events_occupied as HO

EP, TM, HM = HE.EP, HE.TM, HE.HM
OUT = HE.OUT
N_DRAWS = 40
GENS = ("durations in samples", "durations in samples, occupied channel")


def stats(seq, tspan):
    """Timing metrics of a sequence plus the duration and quiet-time relation."""
    st = TM.metrics(seq, tspan)
    st["duration-quiet"] = HO.duration_quiet(seq)[0]
    return st


def distance(k, a, b):
    """Distance between two values of one metric: mean difference or Wasserstein distance."""
    if k.startswith("co-occurrence"):
        return abs(a.mean() - b.mean()) if len(a) and len(b) else np.nan
    return wasserstein_distance(a, b) if len(a) and len(b) else np.nan


def main():
    """Compare the real held-out half with many draws of the hybrid event layer."""
    logf = open(os.path.join(OUT, "hybrid_history_run.log"), "w", encoding="utf-8", newline="\n")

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
    rows = []
    for s in EP.SEEDS:
        t0 = time.time()
        rs = np.random.default_rng(s)
        half = set(rs.choice(names, len(names) // 2, replace=False))
        ref = [c for c in names if c in half]
        fit = [c for c in names if c not in half]
        real_ref = stats(TM.sequences(ref, events, K), tspan)
        real_fit = stats(TM.sequences(fit, events, K), tspan)
        H = HE.Hybrid(HE.incident_table(ev, fit, K), HE.PLAN_VARIANT, T0, T1, tc)
        rng0 = np.random.default_rng([s, 79, 1])
        rng = np.random.default_rng([s, 79, 2])
        sets = {g: [] for g in GENS}
        for _ in range(N_DRAWS):
            syn, src, _ = HSS.place_samples(H.draw(rng0), ref, fit, K, spans, length, rng, (nwin, tspan), events)
            sets[GENS[0]].append(stats(TM.sequences(ref, syn, K), tspan))
            occ, _ = HO.occupy(syn, src, "drop")
            sets[GENS[1]].append(stats(TM.sequences(ref, occ, K), tspan))
        for g in GENS:
            draws = sets[g]
            for k in real_ref:
                D = np.array([[distance(k, a[k], b[k]) for b in draws] for a in draws])
                to_real = np.array([distance(k, a[k], real_ref[k]) for a in draws])
                n = len(draws)
                score = (D.sum(1) - np.diag(D)) / (n - 1)
                sr, ss = np.nanmean(to_real), np.nanmean(D[~np.eye(n, dtype=bool)])
                p = (1 + np.sum(score >= np.nanmean(to_real))) / (n + 1)
                rows.append(dict(seed=s, generator=g, metric=k, real_halves=distance(k, real_fit[k], real_ref[k]),
                                 synthetic_vs_real=sr, synthetic_vs_synthetic=ss, history_ratio=sr / ss, p=p))
        log(f"seed {s}: {time.time() - t0:.0f} s")
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "hybrid_history_seeds.csv"), index=False)
    g = r.groupby(["generator", "metric"])
    m = g[["real_halves", "synthetic_vs_real", "synthetic_vs_synthetic"]].mean()
    m["ratio to real halves"] = m.synthetic_vs_real / m.real_halves
    m["history ratio"] = m.synthetic_vs_real / m.synthetic_vs_synthetic
    m["median p"] = g.p.median()
    m["seeds with p below 0.05"] = g.p.apply(lambda x: int((x < 0.05).sum()))
    m.to_csv(os.path.join(OUT, "hybrid_history_table.csv"))
    pd.set_option("display.width", 250)
    log(m.round(3).to_string())
    log(f"done ({time.time() - t_start:.0f} s)")
    logf.close()


if __name__ == "__main__":
    main()
