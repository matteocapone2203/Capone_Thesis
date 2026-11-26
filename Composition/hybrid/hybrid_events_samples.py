"""
Hybrid event layer with matched channel pairing and interval durations kept in
samples.

hybrid_events.place converts every copied interval from seconds to samples
through the time-to-sample knots of the receiving channel. Where the receiving
channel is sampled more densely than the source channel around the onset, the
interval is stretched; the stretch has a heavy tail (up to three times the
source length in one split in ten intervals), so the mean interval length and
the share of windows fully covered by an interval exceed the real ones.

This variant keeps the matched pairing, the fitted incident process and the
random draws of hybrid_events_matched.py unchanged (same generator seeds, so
the onsets are identical) and changes only the interval end: the end is the
onset plus the length in samples of the source interval, capped at the end of
the receiving channel.

Outputs (hybrid/results, new names; earlier outputs are kept):
  hybrid_samples_event_seeds.csv     distances per seed and metric
  hybrid_samples_event_table.csv     mean distances and ratios
  hybrid_samples_event_values.csv    summary values
  hybrid_samples_label_share.csv     labeled-window share per held-out channel and seed
  hybrid_samples_cover.csv           mean interval length and fully covered labeled windows per seed
  hybrid_plan_samples_seed<s>.csv    first draw, held-out channels
  hybrid_mapping_samples_seed<s>.csv held-out channel and its fitting partner
  hybrid_samples_run.log

Usage: python hybrid_events_samples.py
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
NAME = "incidents, full (matched pairing, durations in samples)"


def place_samples(draw, ref, fit, K, spans, length, rng, match, events):
    """As hybrid_events.place with matched pairing, with the interval length taken in samples from the source."""
    a_, b_ = HE.matched_order(list(fit), *match, rng), HE.matched_order(list(ref), *match, rng)
    partner = {a_[i]: b_[i] for i in range(min(len(a_), len(b_)))}
    acc = {c: [] for c in ref}
    for on, rows in draw:
        for ch, lag, dur, cat, pos in rows:
            c = partner.get(ch)
            if c is None:
                continue
            a = on + float(lag)
            if not HE.inside(spans[c], np.array([a]))[0]:
                continue
            ku, kt = K[c]
            u0 = float(np.interp(a, kt, ku))
            n = float(events[ch][2][int(pos)] - events[ch][1][int(pos)])
            u1 = min(u0 + n, length[c] - 1)
            acc[c].append((int(cat), u0, max(u1, u0), ch, int(pos)))
    syn, src = {}, {}
    for c in ref:
        r = sorted(acc[c], key=lambda x: x[1])
        syn[c] = (np.array([x[0] for x in r], int), np.array([x[1] for x in r]), np.array([x[2] for x in r]))
        src[c] = [(x[3], x[4]) for x in r]
    return syn, src, {v: k for k, v in partner.items()}


def label_share(starts, syn):
    """Share of labeled windows in a set of synthetic intervals."""
    lab = EP.window_view(starts, *syn)[0]
    return float((lab < EP.NOMINAL).mean())


def cover(starts, syn):
    """Mean interval length in windows, labeled windows, and labeled windows fully covered by an interval."""
    lab, lc = EP.window_view(starts, *syn)[:2]
    k = lab < EP.NOMINAL
    length = (syn[2] - syn[1]) / EP.WINDOW
    return list(length), int(k.sum()), int((lc[k] >= 0.99).sum())


def main():
    """Build the incident plans with matched pairing and durations in samples."""
    logf = open(os.path.join(OUT, "hybrid_samples_run.log"), "w", encoding="utf-8", newline="\n")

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
    rows, vals, shares, covers = [], [], [], []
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
        for name, chans in (("real (held-out half)", ref), ("real (fitting half)", fit)):
            ln, nl, nf = [], 0, 0
            for c in chans:
                a, b, f = cover(starts[c], events[c])
                ln += a
                nl += b
                nf += f
            covers.append(dict(seed=s, source=name, mean_length_windows=np.mean(ln),
                               share_length_ge_1=np.mean(np.array(ln) >= 1), labeled=nl, fully_covered_share=nf / nl))
        for c in ref:
            shares.append(dict(seed=s, channel=c, source="real (held-out half)",
                               share=label_share(starts[c], events[c]), windows=nwin[c]))
        inc = HE.incident_table(ev, fit, K)
        t0 = time.time()
        H = HE.Hybrid(inc, VARIANT, T0, T1, tc)
        draws = [H.draw(rng) for rng in [np.random.default_rng([s, 77, vi])] for _ in range(EP.N_DRAWS)]
        rng = np.random.default_rng([s, 78, 1])
        acc = []
        for d, draw in enumerate(draws):
            syn, src, partner = place_samples(draw, ref, fit, K, spans, length, rng, (nwin, tspan), events)
            st = TM.metrics(TM.sequences(ref, syn, K), tspan)
            acc.append((TM.dist(st, real_ref), TM.values(st)))
            if d == 0:
                ln, nl, nf = [], 0, 0
                for c in ref:
                    shares.append(dict(seed=s, channel=c, source=NAME, share=label_share(starts[c], syn[c]),
                                       windows=nwin[c], partner=partner[c], partner_windows=nwin[partner[c]]))
                    a, b, f = cover(starts[c], syn[c])
                    ln += a
                    nl += b
                    nf += f
                covers.append(dict(seed=s, source=NAME, mean_length_windows=np.mean(ln),
                                   share_length_ge_1=np.mean(np.array(ln) >= 1), labeled=nl,
                                   fully_covered_share=nf / max(nl, 1)))
                plan = [dict(channel=c, source=a, position=p, cat=EP.CATS[k], u0=u0, u1=u1)
                        for c in ref for (a, p), k, u0, u1 in zip(src[c], *syn[c])]
                pd.DataFrame(plan, columns=["channel", "source", "position", "cat", "u0", "u1"]).to_csv(
                    os.path.join(OUT, f"hybrid_plan_samples_seed{s}.csv"), index=False)
                pd.DataFrame(sorted(partner.items()), columns=["channel", "source"]).to_csv(
                    os.path.join(OUT, f"hybrid_mapping_samples_seed{s}.csv"), index=False)
        for k in acc[0][0]:
            rows.append(dict(seed=s, generator=NAME, metric=k, W1=np.nanmean([a[0][k] for a in acc])))
        vals.append(dict(seed=s, generator=NAME, **{k: np.nanmean([a[1][k] for a in acc]) for k in acc[0][1]}))
        log(f"seed {s}: {len(inc)} fitting incidents, {np.mean([len(d) for d in draws]):.0f} simulated per draw "
            f"({time.time() - t0:.0f} s)")
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "hybrid_samples_event_seeds.csv"), index=False)
    m = r.groupby(["metric", "generator"]).W1.mean().reset_index()
    base = m[m.generator == "real (other half)"].set_index("metric").W1
    m["ratio"] = m.W1 / m.metric.map(base)
    m.to_csv(os.path.join(OUT, "hybrid_samples_event_table.csv"), index=False)
    v = pd.DataFrame(vals).groupby("generator").mean(numeric_only=True).drop(columns="seed")
    v.to_csv(os.path.join(OUT, "hybrid_samples_event_values.csv"))
    sh = pd.DataFrame(shares)
    sh.to_csv(os.path.join(OUT, "hybrid_samples_label_share.csv"), index=False)
    cv = pd.DataFrame(covers)
    cv.to_csv(os.path.join(OUT, "hybrid_samples_cover.csv"), index=False)
    pd.set_option("display.width", 250)
    log(m.pivot(index="metric", columns="generator", values="ratio").round(2).to_string())
    log(v.T.round(3).to_string())
    log(cv.groupby("source").mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    real = sh[sh.source == "real (held-out half)"].set_index(["seed", "channel"]).share
    x = sh[sh.source == NAME].set_index(["seed", "channel"]).share.reindex(real.index)
    rho = np.mean([spearmanr(real.loc[s], x.loc[s])[0] for s in EP.SEEDS])
    log(f"{NAME}: mean labeled share {x.mean():.3f} (real {real.mean():.3f}), "
        f"mean absolute difference {(x - real).abs().mean():.3f}, Spearman with real {rho:.3f}")
    log(f"done ({time.time() - t_start:.0f} s)")
    logf.close()


if __name__ == "__main__":
    main()
