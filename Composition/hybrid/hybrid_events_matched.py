"""
Hybrid event layer with matched channel pairing.

hybrid_events.py maps the fitting channels to the held-out channels by a
random one-to-one assignment. Channels of Mission 1 differ widely in window
count and covered time, so a held-out channel with few windows can receive the
rows of a fitting channel with a long, dense record, and the share of labeled
windows per channel drifts away from the real one.

This variant keeps the fitted incident process of the full variant
(Weibull base, excitation between types, telecommand gain) and its random
draws, and changes only the pairing: fitting and held-out channels are both
sorted by window count and covered time and paired by rank (ties broken at
random). The timing metrics of hybrid_events.py are recomputed and the share
of labeled windows per held-out channel is compared with the real one.

Outputs (hybrid/results, new names; the outputs of hybrid_events.py are kept):
  hybrid_matched_event_seeds.csv     distances per seed and metric
  hybrid_matched_event_table.csv     mean distances and ratios, with the random pairing
  hybrid_matched_event_values.csv    summary values
  hybrid_matched_label_share.csv     labeled-window share per held-out channel and seed
  hybrid_plan_matched_seed<s>.csv    first draw, held-out channels
  hybrid_mapping_matched_seed<s>.csv held-out channel and its fitting partner
  hybrid_matched_run.log

Usage: python hybrid_events_matched.py
"""
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import hybrid_events as HE

EP, TM, HM = HE.EP, HE.TM, HE.HM
OUT = HE.OUT
VARIANT = HE.PLAN_VARIANT
NAMES = {"random": "incidents, full (random pairing)", "matched": "incidents, full (matched pairing)"}


def label_share(starts, syn):
    """Share of labeled windows in a set of synthetic intervals."""
    lab = EP.window_view(starts, *syn)[0]
    return float((lab < EP.NOMINAL).mean())


def main():
    """Build the incident plans with matched channel pairing and write the tables."""
    logf = open(os.path.join(OUT, "hybrid_matched_run.log"), "w", encoding="utf-8", newline="\n")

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
    rows, vals, shares = [], [], []
    for s in EP.SEEDS:
        rs = np.random.default_rng(s)
        half = set(rs.choice(names, len(names) // 2, replace=False))
        ref = [c for c in names if c in half]
        fit = [c for c in names if c not in half]
        real_ref = TM.metrics(TM.sequences(ref, events, K), tspan)
        real_fit = TM.metrics(TM.sequences(fit, events, K), tspan)
        for k, v in TM.dist(real_fit, real_ref).items():
            rows.append(dict(seed=s, generator="real (other half)", metric=k, W1=v))
        vals.append(dict(seed=s, generator="real (held-out half)", **TM.values(real_ref)))
        for c in ref:
            shares.append(dict(seed=s, channel=c, source="real (held-out half)",
                               share=label_share(starts[c], events[c]), windows=nwin[c]))
        inc = HE.incident_table(ev, fit, K)
        t0 = time.time()
        H = HE.Hybrid(inc, VARIANT, T0, T1, tc)
        draws = [H.draw(rng) for rng in [np.random.default_rng([s, 77, vi])] for _ in range(EP.N_DRAWS)]
        for mode, gname in NAMES.items():
            rng = np.random.default_rng([s, 78, 0 if mode == "random" else 1])
            match = None if mode == "random" else (nwin, tspan)
            acc = []
            for d, draw in enumerate(draws):
                syn, src, partner = HE.place(draw, ref, fit, K, spans, length, rng, match)
                st = TM.metrics(TM.sequences(ref, syn, K), tspan)
                acc.append((TM.dist(st, real_ref), TM.values(st)))
                if d == 0:
                    for c in ref:
                        shares.append(dict(seed=s, channel=c, source=gname, share=label_share(starts[c], syn[c]),
                                           windows=nwin[c], partner=partner[c], partner_windows=nwin[partner[c]]))
                if d == 0 and mode == "matched":
                    plan = [dict(channel=c, source=a, position=p, cat=EP.CATS[k], u0=u0, u1=u1)
                            for c in ref for (a, p), k, u0, u1 in zip(src[c], *syn[c])]
                    pd.DataFrame(plan, columns=["channel", "source", "position", "cat", "u0", "u1"]).to_csv(
                        os.path.join(OUT, f"hybrid_plan_matched_seed{s}.csv"), index=False)
                    pd.DataFrame(sorted(partner.items()), columns=["channel", "source"]).to_csv(
                        os.path.join(OUT, f"hybrid_mapping_matched_seed{s}.csv"), index=False)
            for k in acc[0][0]:
                rows.append(dict(seed=s, generator=gname, metric=k, W1=np.nanmean([a[0][k] for a in acc])))
            vals.append(dict(seed=s, generator=gname, **{k: np.nanmean([a[1][k] for a in acc]) for k in acc[0][1]}))
        log(f"seed {s}: {len(inc)} fitting incidents, {np.mean([len(d) for d in draws]):.0f} simulated per draw "
            f"({time.time() - t0:.0f} s)")
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "hybrid_matched_event_seeds.csv"), index=False)
    m = r.groupby(["metric", "generator"]).W1.mean().reset_index()
    base = m[m.generator == "real (other half)"].set_index("metric").W1
    m["ratio"] = m.W1 / m.metric.map(base)
    m.to_csv(os.path.join(OUT, "hybrid_matched_event_table.csv"), index=False)
    v = pd.DataFrame(vals).groupby("generator").mean(numeric_only=True).drop(columns="seed")
    v.to_csv(os.path.join(OUT, "hybrid_matched_event_values.csv"))
    sh = pd.DataFrame(shares)
    sh.to_csv(os.path.join(OUT, "hybrid_matched_label_share.csv"), index=False)
    pd.set_option("display.width", 250)
    log(m.pivot(index="metric", columns="generator", values="ratio").round(2).to_string())
    log(v.T.round(3).to_string())
    real = sh[sh.source == "real (held-out half)"].set_index(["seed", "channel"]).share
    for g in NAMES.values():
        x = sh[sh.source == g].set_index(["seed", "channel"]).share.reindex(real.index)
        rho = np.mean([spearmanr(real.loc[s], x.loc[s])[0] for s in EP.SEEDS])
        log(f"{g}: mean labeled share {x.mean():.3f} (real {real.mean():.3f}), "
            f"mean absolute difference {(x - real).abs().mean():.3f}, Spearman with real {rho:.3f}")
    log(f"done ({time.time() - t_start:.0f} s)")
    logf.close()


if __name__ == "__main__":
    main()
