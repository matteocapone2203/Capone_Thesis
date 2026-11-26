"""
Fitting-half check of the speed-aware channel choice (generated_plan_speed.py).

The generated incidents are placed back on the fitting channels themselves
(identity pairing), so the held-out half is not read. Variants compared:
  beta durations      BetaTied, lengths from the time knots of the source channel
  samples             BetaTied, lengths as quantiles of the real lengths in samples (variant in use)
  speed               SpeedTied, lengths from the time knots
  speed and samples   SpeedTied, lengths as quantiles of the real lengths in samples
  channel ranks       BetaTied, lengths in samples ranked within the type and the source channel
  speed and channel ranks   SpeedTied, lengths in samples ranked within the type and the source channel
  "..., channel repeats"    the same with a repeat probability per channel (fit_repeats_by_channel)

Per split and incident type:
  ks, w1, median      distance between real and placed interval durations in seconds (log10)
  rho                 Spearman coefficient between log incident duration and median log step of the
                      lit channels (model draws; real value from the fitting incidents)
Per split:
  share               labeled share of the samples of the fitting channels (union of the intervals)
  longest             longest placed interval in samples, and the 99th percentile

Outputs (results/): speed_check<tag>_rows.csv, speed_check<tag>_summary.csv, speed_check<tag>_run.log,
with <tag> from the environment variable SPEED_CHECK_TAG (empty by default).
Usage: python speed_check.py [--draws 5] [--workers 3]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generated_plan as GP  # noqa: E402
import generated_plan_samples as GS  # noqa: E402
import generated_plan_speed as SP  # noqa: E402

HE, EP, TM, mm = GP.HE, GP.EP, GP.TM, GP.mm
OUT = GP.OUT
BASE_TIED = GP.BetaTied
BASE_PLACE = GP.place_generated
BASE_GENERATE = GP.generate
VARIANTS = {"beta durations": (BASE_TIED, BASE_PLACE, False), "samples": (BASE_TIED, GS.place_generated, False),
            "speed": (SP.SpeedTied, BASE_PLACE, False),
            "speed and samples": (SP.SpeedTied, GS.place_generated, False),
            "channel ranks": (BASE_TIED, SP.place_channel_ranks, False),
            "speed and channel ranks": (SP.SpeedTied, SP.place_channel_ranks, False),
            "samples, channel repeats": (BASE_TIED, GS.place_generated, True),
            "speed and samples, channel repeats": (SP.SpeedTied, GS.place_generated, True),
            "speed and channel ranks, channel repeats": (SP.SpeedTied, SP.place_channel_ranks, True)}
TAG = os.environ.get("SPEED_CHECK_TAG", "")


def identity_order(chans, *args, **kwargs):
    """Pairing that maps every fitting channel onto itself."""
    return sorted(chans)


def union_len(u0, u1):
    """Total length of the union of the intervals [u0, u1)."""
    if len(u0) == 0:
        return 0.0
    o = np.argsort(u0)
    a, b = np.asarray(u0, float)[o], np.asarray(u1, float)[o]
    tot, s, e = 0.0, a[0], b[0]
    for x, y in zip(a[1:], b[1:]):
        if x > e:
            tot += e - s
            s, e = x, y
        else:
            e = max(e, y)
    return tot + e - s


def rho_records(recs):
    """Rank correlation between log duration and channel speed of a set of records."""
    x = [(np.log(r["D"]), SP.speed(r)) for r in recs if np.isfinite(r["D"]) and r["D"] > 0 and len(r["lags"])]
    x = np.array([v for v in x if np.isfinite(v[1])])
    return float(stats.spearmanr(x[:, 0], x[:, 1])[0])


def run_seed(s, draws):
    """Run the speed-aware plans of one seed and measure the duration and speed relation."""
    HE.matched_order = identity_order
    ch, starts, events = EP.load()
    K = TM.knots()
    spans = HE.window_spans()
    ev = pd.read_csv(os.path.join(EP.CACHE, "real_M1_events.csv"))
    ev["pos"] = HE.positions(ev)
    step = SP.steps()
    names = np.unique(ch.index.values)
    nwin = {c: len(starts[c]) for c in names}
    tspan = {c: K[c][1][-1] - K[c][1][0] for c in names}
    length = {c: float(starts[c][-1] + EP.WINDOW) for c in names}
    T0 = min(K[c][1][0] for c in names)
    T1 = max(K[c][1][-1] for c in names)
    tc = GP.HM.load_mission(1)["tc"]
    vi = list(HE.VARIANTS).index(HE.PLAN_VARIANT)
    rs = np.random.default_rng(s)
    half = set(rs.choice(names, len(names) // 2, replace=False))
    fit = [c for c in names if c not in half]
    rows = []
    seq = TM.sequences(fit, events, K)
    real = {t: np.concatenate([(v[1] - v[0])[v[2] == k] for v in seq.values()]) for k, t in enumerate(EP.CATS)}
    real["all"] = np.concatenate([v[1] - v[0] for v in seq.values()])
    tot = sum(length[c] for c in fit)
    share_real = sum(union_len(events[c][1], events[c][2]) for c in fit if c in events) / tot
    n_real = np.concatenate([events[c][2] - events[c][1] for c in fit if c in events])
    ctab = pd.read_csv(os.path.join(mm.MACRO, "channel_table.csv"))
    ctab = ctab[(ctab["Dataset"] == "ESA mission 1") & (ctab["Kind"] == "event") & ctab["Channel"].isin(fit)]
    recs = mm.build_records(ctab, np.random.default_rng(7))
    GP.L3.add_names(recs, ctab)
    for t, name in GP.TYPE_NAME.items():
        rows.append(dict(seed=s, variant="real", type=t, rho=rho_records([r for r in recs if r["Type"] == name])))
    rows.append(dict(seed=s, variant="real", type="all", share=share_real, longest=float(n_real.max()),
                     p99=float(np.quantile(n_real, 0.99))))
    inc = HE.incident_table(ev, fit, K)
    H = HE.Hybrid(inc, HE.PLAN_VARIANT, T0, T1, tc)
    plan = [H.draw(rng) for rng in [np.random.default_rng([s, 77, vi])] for _ in range(draws)]
    system = GP.fit_system(inc, fit)
    rep_pooled, _ = SP.BASE_FIT_REPEATS(ev, fit)
    rep_channel, _ = SP.fit_repeats_by_channel(ev, fit)
    fitted = {}
    for v, (tied_cls, place, by_channel) in VARIANTS.items():
        repeats = rep_channel if by_channel else rep_pooled
        generate = SP.generate_by_channel if by_channel else BASE_GENERATE
        GP.BetaTied = tied_cls
        key = tied_cls.__name__
        if key not in fitted:
            fitted[key] = GP.fit_marks(1, fit, "betad", s)[0]
        models = fitted[key]
        rng_pair = np.random.default_rng([s, 78, 1])
        count = {"rows": 0, "dropped, source without intervals": 0, "amplitude from another category": 0,
                 "length from the receiving channel": 0, "repeated intervals": 0}
        placed, shares, lens = {}, [], []
        for d, draw in enumerate(plan):
            gen = generate(draw, models, system, np.random.default_rng([s, 79, d]), repeats, "cut")
            syn, _, _ = place(gen, fit, fit, K, spans, length, rng_pair, (nwin, tspan), events, step,
                              np.random.default_rng([s, 80, d]), count, repeats)
            sq = TM.sequences(fit, syn, K)
            for k, t in enumerate(EP.CATS):
                placed.setdefault(t, []).extend(np.concatenate([(x[1] - x[0])[x[2] == k] for x in sq.values()]))
            placed.setdefault("all", []).extend(np.concatenate([x[1] - x[0] for x in sq.values()]))
            shares.append(sum(union_len(syn[c][1], syn[c][2]) for c in fit) / tot)
            lens.append(np.concatenate([syn[c][2] - syn[c][1] for c in fit]))
        for t in list(EP.CATS) + ["all"]:
            r, g = real[t], np.asarray(placed.get(t, []), float)
            r, g = r[r > 0], g[g > 0]
            row = dict(seed=s, variant=v, type=t, real=len(r), generated=len(g))
            if len(r) and len(g):
                lr, lg = np.log10(r), np.log10(g)
                row.update(ks=float(stats.ks_2samp(lr, lg).statistic), w1=float(stats.wasserstein_distance(lr, lg)),
                           median=float(np.median(g) / np.median(r)))
            if t in GP.TYPE_NAME:
                rr = np.random.default_rng([s, 82])
                row["rho"] = rho_records([models[t].sample(rr) for _ in range(2000)])
            if t == "all":
                n = np.concatenate(lens)
                row.update(share=float(np.mean(shares)), longest=float(n.max()), p99=float(np.quantile(n, 0.99)))
            rows.append(row)
    GP.BetaTied = BASE_TIED
    return rows


def main():
    """Run the fitting-half check of the speed-aware channel choice over the seeds."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    logf = open(os.path.join(OUT, f"speed_check{TAG}_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run_seed, s, args.draws): s for s in EP.SEEDS}
        for f, s in futs.items():
            rows += f.result()
            log(f"split {s}: done ({time.time() - t0:.0f} s)")
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, f"speed_check{TAG}_rows.csv"), index=False, encoding="utf-8", lineterminator="\n")
    cols = ["ks", "w1", "median", "rho", "share", "longest", "p99"]
    m = r.groupby(["type", "variant"], sort=False)[[c for c in cols if c in r]].mean().reset_index()
    m.to_csv(os.path.join(OUT, f"speed_check{TAG}_summary.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 220)
    log(m.round(3).to_string(index=False))
    log(f"done ({time.time() - t0:.0f} s)")
    logf.close()


if __name__ == "__main__":
    main()
