"""
Diagnosis of the interval durations of the generated marks on the fitting half.

The generated incidents are placed back on the fitting channels themselves
(identity pairing in place of the matched pairing), so that every comparison
uses only the channels the marks were fitted on. The held-out half is not read.

Stages compared, per incident type, as medians in seconds:
  real interval          one labeled interval of a fitting channel (timing metric unit)
  real channel span      first onset to last end of one channel inside one incident
  real incident D        incident duration of the fitting records
  model D                incident duration drawn by the level 3 model (tied draw)
  model channel span     frac * (D - lag) of the drawn rows
  model piece            the pieces after the shared repeats are cut (synced)
  placed interval        the interval after conversion to samples and back to seconds

Outputs (generated_stream/results):
  duration_check_stages.csv    medians and quartiles per seed, type and stage
  duration_check_summary.csv   means over the seeds
  duration_check_run.log
  duration_check_intervals.npz  real and placed intervals in seconds, keys "<seed>__<type>__real|placed"

Outputs of the beta copula variant carry the suffix "_beta".

Usage: python duration_check.py [--draws 5] [--variant synced|beta]
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import generated_plan as GP

HE, EP, TM, mm = GP.HE, GP.EP, GP.TM, GP.mm
OUT = GP.OUT


def identity_order(chans, *args, **kwargs):
    """Pairing that maps every fitting channel onto itself."""
    return sorted(chans)


def q(x):
    """Quantiles of the finite values, or missing values when none exists."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0, median=np.nan, q25=np.nan, q75=np.nan)
    return dict(n=len(x), median=float(np.median(x)), q25=float(np.quantile(x, 0.25)),
                q75=float(np.quantile(x, 0.75)))


def main():
    """Compare real and placed interval durations of one variant on the fitting half."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--variant", choices=["synced", "beta", "betad"], default="synced")
    args = ap.parse_args()
    tied = args.variant if args.variant in ("beta", "betad") else True
    tag = "" if args.variant == "synced" else "_" + args.variant
    HE.matched_order = identity_order
    logf = open(os.path.join(OUT, f"duration_check{tag}_run.log"), "w", encoding="utf-8", newline="\n")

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
    step = pd.read_csv(os.path.join(EP.CACHE, "real_M1_channels.csv")).set_index("channel").step_s.to_dict()
    names = np.unique(ch.index.values)
    nwin = {c: len(starts[c]) for c in names}
    tspan = {c: K[c][1][-1] - K[c][1][0] for c in names}
    length = {c: float(starts[c][-1] + EP.WINDOW) for c in names}
    T0 = min(K[c][1][0] for c in names)
    T1 = max(K[c][1][-1] for c in names)
    tc = GP.HM.load_mission(1)["tc"]
    vi = list(HE.VARIANTS).index(HE.PLAN_VARIANT)
    ctab = pd.read_csv(os.path.join(mm.MACRO, "channel_table.csv"))
    ctab = ctab[(ctab["Dataset"] == "ESA mission 1") & (ctab["Kind"] == "event")]
    rows = []
    raw = {}

    def add(seed, typ, stage, x):
        """Append the quantiles of one stage."""
        rows.append(dict(seed=seed, type=typ, stage=stage, **q(x)))
        if stage in ("real interval", "placed interval"):
            raw[f"{seed}__{typ}__{stage.split()[0]}"] = np.asarray(x, float)

    for s in EP.SEEDS:
        t0 = time.time()
        rs = np.random.default_rng(s)
        half = set(rs.choice(names, len(names) // 2, replace=False))
        fit = [c for c in names if c not in half]
        seq = TM.sequences(fit, events, K)
        for k, t in enumerate(EP.CATS):
            add(s, t, "real interval", np.concatenate([(v[1] - v[0])[v[2] == k] for v in seq.values()]))
        add(s, "all", "real interval", np.concatenate([v[1] - v[0] for v in seq.values()]))
        cf = ctab[ctab["Channel"].isin(fit)]
        for t, name in GP.TYPE_NAME.items():
            g = cf[cf["Type"] == name]
            add(s, t, "real channel span", g["Channel duration (s)"].values)
            add(s, t, "real incident D", g.groupby("Incident")["Incident duration (s)"].first().values)
        inc = HE.incident_table(ev, fit, K)
        H = HE.Hybrid(inc, HE.PLAN_VARIANT, T0, T1, tc)
        draws = [H.draw(rng) for rng in [np.random.default_rng([s, 77, vi])] for _ in range(args.draws)]
        models, _ = GP.fit_marks(1, fit, tied, s)
        system = GP.fit_system(inc, fit)
        repeats, _ = GP.fit_repeats(ev, fit)
        rng_pair = np.random.default_rng([s, 78, 1])
        count = {"rows": 0, "dropped, source without intervals": 0, "amplitude from another category": 0,
                 "length from the receiving channel": 0, "repeated intervals": 0}
        spans_m, pieces, placed = {}, {}, {}
        for d, draw in enumerate(draws):
            gen = GP.generate(draw, models, system, np.random.default_rng([s, 79, d]), repeats, "cut")
            for on, k, lags in gen:
                t = EP.CATS[k]
                for _, lag, dur, nk in lags:
                    spans_m.setdefault(t, []).append(dur)
                    pieces.setdefault(t, []).extend([x[1] for x in nk] if isinstance(nk, list) else [dur])
            syn, _, _ = GP.place_generated(gen, fit, fit, K, spans, length, rng_pair, (nwin, tspan), events, step,
                                           np.random.default_rng([s, 80, d]), count, repeats)
            sq = TM.sequences(fit, syn, K)
            for k, t in enumerate(EP.CATS):
                placed.setdefault(t, []).extend(np.concatenate([(v[1] - v[0])[v[2] == k] for v in sq.values()]))
            placed.setdefault("all", []).extend(np.concatenate([v[1] - v[0] for v in sq.values()]))
        for t in EP.CATS:
            if t in GP.TYPE_NAME:
                r_d = np.random.default_rng([s, 82])
                d_model = [models[t].sample(r_d)["D"] for _ in range(2000)]
                add(s, t, "model D", d_model)
            add(s, t, "model channel span", spans_m.get(t, []))
            add(s, t, "model piece", pieces.get(t, []))
            add(s, t, "placed interval", placed.get(t, []))
        add(s, "all", "placed interval", placed["all"])
        log(f"seed {s}: done ({time.time() - t0:.0f} s), fallbacks {count}")
    np.savez_compressed(os.path.join(OUT, f"duration_check{tag}_intervals.npz"), **raw)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, f"duration_check{tag}_stages.csv"), index=False, encoding="utf-8", lineterminator="\n")
    m = r.groupby(["type", "stage"], sort=False)[["n", "median", "q25", "q75"]].mean().round(0).reset_index()
    m.to_csv(os.path.join(OUT, f"duration_check{tag}_summary.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 200)
    log(m.to_string(index=False))
    log(f"done ({time.time() - t_start:.0f} s)")
    logf.close()


if __name__ == "__main__":
    main()
