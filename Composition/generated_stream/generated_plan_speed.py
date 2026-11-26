"""Generated incident plans in which the channel choice follows the incident duration.

In the fitting incidents of mission 1 the incident duration and the sampling
step of the lit channels are rank-correlated (Spearman coefficient between the
log duration and the median log step of the lit channels from +0.23 to +0.64
over types and splits): long incidents touch slowly sampled channels. The
level 3 model chooses the channels without looking at the duration, and the
empirical beta copula of generated_plan.BetaTied joins only duration, number
of lit channels and fractions, so the generated coefficient is lower (from
-0.17 to +0.44). Long durations then land on densely sampled channels and,
after conversion through the time knots, become intervals far longer in
samples than any real interval.

This variant adds a third copula coordinate to BetaTied: the channel speed of
the incident, defined as the median log sampling step of its lit channels.
The fitting incident j gives a beta-smoothed rank for duration, size and
speed, and the pool draw closest in the three normal scores is taken. The pool
holds POOL_SPEED draws so that the three-dimensional match stays close.
Durations, fractions, lags and the knot conversion of place_generated are
those of the variant with the empirical beta distribution of the durations;
no quantile remapping of the lengths in samples is applied.

The option --lengths selects the conversion of the durations to samples:
  knots     time knots of the source channel (prefix generated_speed)
  samples   quantile of the real lengths of the source channel, rank within the type,
            as in generated_plan_samples.py (prefix generated_speed_samples)
  channel   as samples, with the rank taken within the type and the source channel
            (prefix generated_speed_chanranks)

The option --repeats channel replaces the pooled repeat probability of the
shared repeats with a probability per channel (fit_repeats_by_channel) and
appends _chanrep to the prefix.

Outputs never overwrite the outputs of the other variants.

Usage: python generated_plan_speed.py [--lengths knots|samples|channel] [--repeats pooled|channel]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generated_plan as GP  # noqa: E402

EP = GP.EP
PREFIX = "generated_speed"
NAME = ("generated marks, empirical beta distribution of the durations, shared repeats "
        "and channel speed tied to the duration")
POOL_SPEED = 8000

_STEP = None


def steps():
    """Median sampling step in seconds of every mission 1 channel of the stream cache."""
    global _STEP
    if _STEP is None:
        _STEP = pd.read_csv(os.path.join(EP.CACHE, "real_M1_channels.csv")).set_index("channel").step_s.to_dict()
    return _STEP


def speed(rec):
    """Median log sampling step of the lit channels of one incident record."""
    st = steps()
    v = [np.log(st[c]) for c, _ in rec["lags"] if c in st and st[c] > 0]
    return float(np.median(v)) if v else np.nan


class SpeedTied(GP.BetaTied):
    """BetaTied with the channel speed of the incident as third copula coordinate."""

    def __init__(self, model, recs, rng, empirical_d=False):
        """Store the mark model with a larger pool, used to choose channels by incident duration."""
        pool_size = GP.POOL
        GP.POOL = POOL_SPEED
        try:
            super().__init__(model, recs, rng, empirical_d)
        finally:
            GP.POOL = pool_size
        sp = np.array([speed(p) for p in self.pool])
        sp = np.where(np.isfinite(sp), sp, np.nanmedian(sp))
        self.zs = GP.normal_scores(sp + rng.random(len(sp)) * 1e-6)
        ok = [r for r in recs if np.isfinite(r["D"]) and r["D"] > 0 and len(r["frac"])]
        sr = np.array([speed(r) for r in ok])
        sr = np.where(np.isfinite(sr), sr, np.nanmedian(sr))
        self.rs = stats.rankdata(sr + rng.random(len(sr)) * 1e-6, method="ordinal")

    def sample(self, rng):
        """Draw one mark whose channels follow the incident duration."""
        j = int(rng.integers(self.N))
        ud = rng.beta(self.rd[j], self.N + 1 - self.rd[j])
        un = rng.beta(self.rn[j], self.N + 1 - self.rn[j])
        us = rng.beta(self.rs[j], self.N + 1 - self.rs[j])
        i = int(np.argmin((self.zd - stats.norm.ppf(ud)) ** 2 + (self.zn - stats.norm.ppf(un)) ** 2
                          + (self.zs - stats.norm.ppf(us)) ** 2))
        s = dict(self.pool[i])
        if self.logd is not None:
            s["D"] = float(np.exp(np.quantile(self.logd, ud)))
        rows = self.rf[j][rng.integers(len(self.rf[j]), size=len(s["lags"]))]
        u = rng.beta(rows, self.M + 1 - rows)
        pf = self.m.p_full
        a, b = self.m.beta_ab
        s["frac"] = [1.0 if x >= 1.0 - pf else float(0.95 * stats.beta.ppf(x / (1.0 - pf), a, b)) for x in u]
        return s


def install():
    """Replaces the beta copula of generated_plan with the speed-aware copula."""
    GP.BetaTied = SpeedTied


def ranks_by_channel(gen):
    """Rank in (0, 1) of every generated interval duration within its type and source channel.

    Groups with fewer than GS.MIN_RANKED intervals take the rank within the type, as in
    generated_plan_samples.ranks. Ranking inside the source channel makes the lengths in samples
    of each channel follow the real lengths of that channel, while the order of the generated
    durations is kept.
    """
    out = GS_ranks(gen)
    vals = {}
    for i, (on, k, lags0) in enumerate(gen):
        for j, (chf, lag, dur, nk) in enumerate(lags0):
            pieces = [(x, d) for x, d in nk] if isinstance(nk, list) else [(lag, dur)]
            for p, (x, d) in enumerate(pieces):
                vals.setdefault((k, chf), []).append(((i, j, p), d))
    for (k, chf), v in vals.items():
        if len(v) < GS.MIN_RANKED:
            continue
        d = np.array([x[1] for x in v]) + np.random.default_rng(len(v)).random(len(v)) * 1e-6
        r = (np.argsort(np.argsort(d)) + 0.5) / len(d)
        for (key, _), u in zip(v, r):
            out[key] = float(u)
    return out


def place_channel_ranks(*args, **kwargs):
    """generated_plan_samples.place_generated with the ranks taken inside the source channel."""
    GS.ranks = ranks_by_channel
    try:
        return GS.place_generated(*args, **kwargs)
    finally:
        GS.ranks = GS_ranks


REPEAT_PRIOR = 5.0
BASE_FIT_REPEATS = GP.fit_repeats


def fit_repeats_by_channel(ev, fit):
    """Repeated intervals as in generated_plan.fit_repeats, with a repeat probability per channel.

    Inside the fitting incidents that contain repeats, the share of incidents in which a channel
    repeats is shrunk towards the pooled share q with REPEAT_PRIOR pseudo-incidents. In the real
    incidents the repeats concentrate on a few channels (short pulses on densely sampled channels),
    while the pooled share spreads them over all lit channels.
    """
    out, info = BASE_FIT_REPEATS(ev, fit)
    e = ev[ev.channel.isin(fit)]
    for t, rep in out.items():
        g = e[e.cat == t].groupby(["id", "channel"]).size().reset_index(name="k")
        ids = set(g.loc[g.k > 1, "id"])
        g = g[g.id.isin(ids)]
        by = g.groupby("channel").k.agg(n="size", r=lambda x: int((x > 1).sum()))
        rep["q_c"] = {c: float((v.r + REPEAT_PRIOR * rep["q"]) / (v.n + REPEAT_PRIOR)) for c, v in by.iterrows()}
    return out, info


def generate_by_channel(draw, models, system, rng, repeats=None, synced=False):
    """generated_plan.generate with the repeat probability of each channel (shared repeats only)."""
    out = []
    for on, rows in draw:
        typ = EP.CATS[int(rows[0][3])]
        if typ in models:
            s = models[typ].sample(rng)
            D = s["D"]
            lags = [(c, float(lag), float(f) * max(D - float(lag), 0.0), 1) for (c, lag), f in zip(s["lags"], s["frac"])]
            rep = (repeats or {}).get(typ)
            if rep is not None and rng.random() < rep["p_inc"]:
                qc = rep.get("q_c", {})
                k_inc = 1 + int(max(1, round(np.exp(rep["mu_i"] + rep["sd_i"] * rng.standard_normal()))))
                pulses = GP.split(0.0, D, k_inc, rep, rng)
                lags = [(c, lag, dur, GP.shared_pieces(pulses, lag, dur, synced == "follow")
                         if rng.random() < qc.get(c, rep["q"]) else 1) for c, lag, dur, _ in lags]
        else:
            D = float(np.exp(system["mu"] + system["sigma"] * rng.standard_normal()))
            lags = [(c, float(rng.uniform(0.0, system["lmax"])), D, 1)
                    for c, p in system["touch"].items() if rng.random() < p]
        out.append((on, EP.CATS.index(typ), lags))
    return out


def install_repeats():
    """Replaces the repeat fit and the generation of generated_plan with the per-channel versions."""
    GP.fit_repeats = fit_repeats_by_channel
    GP.generate = generate_by_channel


import generated_plan_samples as GS  # noqa: E402

GS_ranks = GS.ranks
LENGTHS = {"knots": ("generated_speed", None),
           "samples": ("generated_speed_samples", GS.place_generated),
           "channel": ("generated_speed_chanranks", place_channel_ranks)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", choices=list(LENGTHS), default="knots")
    ap.add_argument("--repeats", choices=["pooled", "channel"], default="pooled")
    a = ap.parse_args()
    install()
    prefix, place = LENGTHS[a.lengths]
    if place is not None:
        GP.place_generated = place
    if a.repeats == "channel":
        install_repeats()
        prefix += "_chanrep"
    GP.VARIANT_NAMES["betad"] = (prefix, NAME + ", lengths: " + a.lengths + ", repeats: " + a.repeats)
    sys.argv = [sys.argv[0], "--variant", "betad"]
    GP.main()
