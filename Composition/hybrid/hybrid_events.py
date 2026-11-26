"""
Hybrid event layer for ESA Mission 1: incident times from a fitted point
process, channel marks from real incidents, checked with the timing metrics
of timing_model/timing_metrics.py.

The current event layer (longrun/event_process.py, channel renewal) draws the
intervals of every channel independently, so it has no co-occurrence between
channels. The hybrid layer draws incidents on the mission time axis and
assigns to every incident the channel rows of a real incident of the same
type:

  1. With the channel-half split of event_process.py (six seeds), the real
     intervals of the fitting half are grouped by event identifier into
     incidents. The incident onset is the earliest onset over its fitting
     channels; every channel row keeps its lag from that onset, its duration
     and its category.
  2. A point process of the incident onsets, in days from the first sample of
     the mission, is fitted on the fitting incidents with
     timing_model/hawkes_model.py. Types are the categories with at least
     MIN_TYPE incidents; the others form one more type. Variants:
       incidents, Poisson               constant rate per type
       incidents, Weibull + Hawkes      Weibull base rate per type and
                                        exponential excitation between types
       incidents, full                  as above, with the base rate raised
                                        during rare telecommand activity (the
                                        real telecommand plan of the mission)
  3. Onsets are simulated over the whole mission (Ogata thinning). Each
     simulated incident takes the rows of a random fitting incident of its
     type.
  4. The fitting channels are mapped to the held-out channels by a random
     one-to-one assignment, drawn once per draw; rows of fitting channels
     without a partner are dropped. A row is kept when its onset falls inside
     a window of the held-out channel, and onset and end are converted to the
     window-sample coordinate of that channel with its window knots.

The held-out half receives the same incident plan on all its channels, so
co-occurrence and channels per burst come from the plan rather than from
chance. The comparison uses the metrics, distances and real-half ratios of
timing_metrics.py; the generators of event_process.py are recomputed with the
same random streams for reference.

Outputs (hybrid/results):
  hybrid_event_seeds.csv     distances per seed, generator and metric
  hybrid_event_table.csv     mean distances and ratios to the real halves
  hybrid_event_values.csv    summary values per generator
  hybrid_fits.csv            fitted parameters per seed and variant
  hybrid_plan_seed<s>.csv    first draw of the full variant, held-out channels
                             (channel, source channel, interval position in
                             the source channel, category, u0, u1)
  hybrid_mapping_seed<s>.csv held-out channel and its fitting partner
  hybrid_events_run.log
Figure: hybrid/figures/fig_hybrid_timing.png

Usage: python hybrid_events.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "longrun"))
sys.path.insert(0, os.path.join(BS, "timing_model"))
import event_process as EP  # noqa: E402
import timing_metrics as TM  # noqa: E402
import hawkes_model as HM  # noqa: E402

OUT = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
DAY = 86400.0
MIN_TYPE = 10
VARIANTS = {"incidents, Poisson": "Poisson",
            "incidents, Weibull + Hawkes": "Weibull + Hawkes",
            "incidents, full": "Full"}
PLAN_VARIANT = "incidents, full"
BASE = ["channel renewal", "block renewal", "pooled Poisson"]


def window_spans():
    """Start and end time (s) of every window of every Mission 1 channel."""
    m = pd.read_csv(EP.META, usecols=["Channel", "StartTime", "EndTime"])
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    sec = lambda s: (pd.to_datetime(s, utc=True, format="ISO8601") - epoch).dt.total_seconds().to_numpy()
    m["ts"], m["te"] = sec(m.StartTime), sec(m.EndTime)
    return {c: (np.sort(d.ts.values), np.sort(d.te.values)) for c, d in m.groupby("Channel")}


def inside(spans, t):
    """True for the times that fall inside one of the given intervals."""
    ts, te = spans
    i = np.searchsorted(ts, t, "right") - 1
    return (i >= 0) & (t <= te[np.clip(i, 0, None)])


def positions(ev):
    """Position of every interval in the onset order of event_process.load, per channel."""
    pos = pd.Series(0, index=ev.index)
    for c in ev.channel.unique():
        idx = ev[ev.channel == c].sort_values("u0").index
        pos.loc[idx] = np.arange(len(idx))
    return pos


def incident_table(ev, chans, K):
    """Incidents of the channels chans: onset (s), category, and rows (channel, lag, duration, category, position)."""
    d = ev[ev.channel.isin(chans)].copy()
    d["t0"] = [TM.to_time(K, c, u) for c, u in zip(d.channel, d.u0)]
    d["t1"] = [TM.to_time(K, c, u) for c, u in zip(d.channel, d.u1)]
    rows = []
    for i, g in d.groupby("id"):
        on = g.t0.min()
        mk = np.empty((len(g), 5), dtype=object)
        mk[:, 0] = g.channel.values
        mk[:, 1] = g.t0.values - on
        mk[:, 2] = g.t1.values - g.t0.values
        mk[:, 3] = g.cat.map(EP.CATS.index).values
        mk[:, 4] = g.pos.values
        rows.append(dict(id=i, t=on, cat=g.cat.iloc[0], marks=mk))
    return pd.DataFrame(rows).sort_values("t").reset_index(drop=True)


class Hybrid:
    """Incident process fitted on the fitting half, and its marks."""

    def __init__(self, inc, variant, T0, T1, tc):
        """Fit the incident point process of each type with the telecommand input."""
        self.T0, self.T1d = T0, (T1 - T0) / DAY + 1.0
        cnt = inc.cat.value_counts()
        self.types = [c for c in cnt.index if cnt[c] >= MIN_TYPE]
        if (~inc.cat.isin(self.types)).any():
            self.types.append("Other")
        k = inc.cat.where(inc.cat.isin(self.types), "Other").map(self.types.index).values.astype(int)
        t = (inc.t.values - T0) / DAY + 1.0
        self.tcd = None if tc is None or len(tc) == 0 else (tc - T0) / DAY + 1.0
        flags = HM.MODELS[VARIANTS[variant]]
        self.mdl = HM.Model(len(self.types), flags, self.tcd is not None)
        z = HM.z_at(self.tcd, t) if self.mdl.has_tc else np.zeros(len(t), int)
        res = HM.fit(self.mdl, t, k, z, 1.0, self.T1d, self.tcd if self.mdl.has_tc else None)
        self.params = self.mdl.unpack(res.x)
        self.ll = -res.fun
        self.pools = [list(inc.marks.values[k == j]) for j in range(len(self.types))]

    def summary(self):
        """Fitted parameters and log likelihood of the incident process."""
        A, k, g, a, beta = self.params
        out = {"incidents fitted": sum(len(p) for p in self.pools), "log-likelihood": self.ll}
        for j, name in enumerate(self.types):
            out[f"{name}: incidents"] = len(self.pools[j])
            out[f"{name}: Weibull shape"] = k[j]
            out[f"{name}: telecommand log-gain"] = g[j]
            out[f"{name}: excitation received"] = a[j].sum()
        if self.mdl.f["hawkes"]:
            out["branching ratio (largest eigenvalue)"] = float(np.max(np.abs(np.linalg.eigvals(a))))
            out["decay time (days)"] = 1.0 / beta
        return out

    def draw(self, rng):
        """Simulated incidents: list of (onset in s, rows)."""
        ts, ks = HM.simulate(self.params, self.mdl, [], [], 1.0, self.T1d,
                             self.tcd if self.mdl.has_tc else None, rng)
        out = []
        for t, k in zip(ts, ks):
            p = self.pools[k]
            if p:
                out.append((self.T0 + (t - 1.0) * DAY, p[rng.integers(len(p))]))
        return out


def matched_order(chans, nwin, tspan, rng):
    """Channels sorted by number of windows and covered time, ties broken at random."""
    c = [chans[i] for i in rng.permutation(len(chans))]
    return sorted(c, key=lambda x: (nwin[x], tspan[x]))


def place(draw, ref, fit, K, spans, length, rng, match=None):
    """Intervals of the held-out channels for one simulated plan, with the source of every interval.

    match=None pairs the channels by a random one-to-one assignment; match=(nwin, tspan) pairs them by
    rank of window count and covered time, so every held-out channel receives the rows of a fitting
    channel with a similar acquisition.
    """
    if match is None:
        perm = rng.permutation(len(fit))
        partner = {fit[perm[i]]: ref[i] for i in range(min(len(ref), len(fit)))}
    else:
        a, b = matched_order(list(fit), *match, rng), matched_order(list(ref), *match, rng)
        partner = {a[i]: b[i] for i in range(min(len(a), len(b)))}
    acc = {c: [] for c in ref}
    for on, rows in draw:
        for ch, lag, dur, cat, pos in rows:
            c = partner.get(ch)
            if c is None:
                continue
            a = on + float(lag)
            if not inside(spans[c], np.array([a]))[0]:
                continue
            ku, kt = K[c]
            u0 = float(np.interp(a, kt, ku))
            u1 = min(float(np.interp(a + float(dur), kt, ku)), length[c] - 1)
            acc[c].append((int(cat), u0, max(u1, u0), ch, int(pos)))
    syn, src = {}, {}
    for c in ref:
        r = sorted(acc[c], key=lambda x: x[1])
        syn[c] = (np.array([x[0] for x in r], int), np.array([x[1] for x in r]), np.array([x[2] for x in r]))
        src[c] = [(x[3], x[4]) for x in r]
    return syn, src, {v: k for k, v in partner.items()}


def main():
    """Fit the hybrid event layer, build the incident plans and write the tables."""
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    logf = open(os.path.join(OUT, "hybrid_events_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t_start = time.time()
    ch, starts, events = EP.load()
    K = TM.knots()
    spans = window_spans()
    ev = pd.read_csv(os.path.join(EP.CACHE, "real_M1_events.csv"))
    ev["pos"] = positions(ev)
    names = np.unique(ch.index.values)
    tspan = {c: K[c][1][-1] - K[c][1][0] for c in names}
    length = {c: float(starts[c][-1] + EP.WINDOW) for c in names}
    T0 = min(K[c][1][0] for c in names)
    T1 = max(K[c][1][-1] for c in names)
    tc = HM.load_mission(1)["tc"]
    log(f"Mission 1: {len(names)} channels, {ev.id.nunique()} events, span {(T1 - T0) / DAY:.0f} days, "
        f"{0 if tc is None else len(tc)} rare telecommand intervals")
    rows, vals, fits = [], [], []
    for s in EP.SEEDS:
        rs = np.random.default_rng(s)
        half = set(rs.choice(names, len(names) // 2, replace=False))
        ref = [c for c in names if c in half]
        fit = [c for c in names if c not in half]
        real_ref = TM.metrics(TM.sequences(ref, events, K), tspan)
        real_fit = TM.metrics(TM.sequences(fit, events, K), tspan)
        vals.append(dict(seed=s, generator="real (held-out half)", **TM.values(real_ref)))
        vals.append(dict(seed=s, generator="real (other half)", **TM.values(real_fit)))
        for k, v in TM.dist(real_fit, real_ref).items():
            rows.append(dict(seed=s, generator="real (other half)", metric=k, W1=v))
        gen = EP.Generators(fit, ch, events)
        for model in BASE:
            rng = np.random.default_rng(1000 * s + EP.MODELS.index(model))
            acc = []
            for _ in range(EP.N_DRAWS):
                syn = {c: gen.draw(model, rng, starts[c][-1] + EP.WINDOW) for c in ref}
                st = TM.metrics(TM.sequences(ref, syn, K), tspan)
                acc.append((TM.dist(st, real_ref), TM.values(st)))
            for k in acc[0][0]:
                rows.append(dict(seed=s, generator=model, metric=k, W1=np.nanmean([a[0][k] for a in acc])))
            vals.append(dict(seed=s, generator=model, **{k: np.nanmean([a[1][k] for a in acc]) for k in acc[0][1]}))
        inc = incident_table(ev, fit, K)
        for vi, variant in enumerate(VARIANTS):
            t0 = time.time()
            H = Hybrid(inc, variant, T0, T1, tc)
            fits.append(dict(seed=s, variant=variant, **H.summary()))
            rng = np.random.default_rng([s, 77, vi])
            acc, n_inc = [], []
            for d in range(EP.N_DRAWS):
                draw = H.draw(rng)
                n_inc.append(len(draw))
                syn, src, partner = place(draw, ref, fit, K, spans, length, rng)
                st = TM.metrics(TM.sequences(ref, syn, K), tspan)
                acc.append((TM.dist(st, real_ref), TM.values(st)))
                if d == 0 and variant == PLAN_VARIANT:
                    plan = [dict(channel=c, source=a, position=p, cat=EP.CATS[k], u0=u0, u1=u1)
                            for c in ref for (a, p), k, u0, u1 in zip(src[c], *syn[c])]
                    pd.DataFrame(plan, columns=["channel", "source", "position", "cat", "u0", "u1"]).to_csv(
                        os.path.join(OUT, f"hybrid_plan_seed{s}.csv"), index=False)
                    pd.DataFrame(sorted(partner.items()), columns=["channel", "source"]).to_csv(
                        os.path.join(OUT, f"hybrid_mapping_seed{s}.csv"), index=False)
            for k in acc[0][0]:
                rows.append(dict(seed=s, generator=variant, metric=k, W1=np.nanmean([a[0][k] for a in acc])))
            vals.append(dict(seed=s, generator=variant, **{k: np.nanmean([a[1][k] for a in acc]) for k in acc[0][1]}))
            log(f"seed {s} {variant}: {len(inc)} fitting incidents, {np.mean(n_inc):.0f} simulated per draw "
                f"({time.time() - t0:.0f} s)")
        log(f"seed {s} done ({time.time() - t_start:.0f} s)")
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "hybrid_event_seeds.csv"), index=False)
    m = r.groupby(["metric", "generator"]).W1.mean().reset_index()
    base = m[m.generator == "real (other half)"].set_index("metric").W1
    m["ratio"] = m.W1 / m.metric.map(base)
    m.to_csv(os.path.join(OUT, "hybrid_event_table.csv"), index=False)
    v = pd.DataFrame(vals).groupby("generator").mean(numeric_only=True).drop(columns="seed")
    v.to_csv(os.path.join(OUT, "hybrid_event_values.csv"))
    f = pd.DataFrame(fits)
    f.to_csv(os.path.join(OUT, "hybrid_fits.csv"), index=False)
    pd.set_option("display.width", 250)
    log(m.pivot(index="metric", columns="generator", values="ratio").round(2).to_string())
    log(v.T.round(3).to_string())
    log(f.groupby("variant").mean(numeric_only=True).drop(columns="seed").T.round(3).to_string())
    figure(m)
    log(f"done ({time.time() - t_start:.0f} s)")
    logf.close()


def figure(m):
    """Figure of the fitted incident rate against the real incidents."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ["inter-event time", "duration", "rate", "dispersion", "burstiness", "memory",
             "co-occurrence 600 s", "co-occurrence 3600 s", "channels per burst 600 s", "channels per burst 3600 s"]
    gens = [("channel renewal", "Current layer (channel renewal)", "#7f7f7f", "o"),
            ("incidents, Poisson", "Incident plan, Poisson", "#56B4E9", "s"),
            ("incidents, Weibull + Hawkes", "Incident plan, Weibull + Hawkes", "#E69F00", "D"),
            ("incidents, full", "Incident plan, Weibull + Hawkes + telecommands", "#009E73", "^")]
    piv = m.pivot(index="metric", columns="generator", values="ratio")
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    y = np.arange(len(order))
    for i, (g, lab, col, mk) in enumerate(gens):
        if g in piv:
            ax.scatter(piv.loc[order, g].values, y + (i - 1.5) * 0.17, color=col, marker=mk, s=36, label=lab,
                       edgecolor="white", linewidth=0.6, zorder=3)
    ax.axvline(1.0, color="black", lw=1, ls="--", zorder=1)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlabel("Distance to held-out real channels / distance between real halves")
    ax.grid(axis="x", color="#dddddd", lw=0.6, zorder=0)
    ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9, edgecolor="#cccccc")
    ax.set_title("Event timing of the held-out channels, ESA mission 1", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_hybrid_timing.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["figure"]:
        figure(pd.read_csv(os.path.join(OUT, "hybrid_event_table.csv")))
    else:
        main()
