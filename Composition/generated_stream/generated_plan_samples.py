"""Generated incident plans with channel durations expressed in samples of the source channel.

The generated marks give every channel interval a duration in seconds, which
place_generated in generated_plan.py converts to stream samples through the
time knots of the source channel. The level 3 model draws the channels
independently of the incident duration, so long durations also land on
densely sampled channels: a few intervals of an incident lasting several days
then cover hundreds of thousands of samples, far beyond any real interval of
the fitting channels (largest real interval about 1.2e5 samples), and a
single draw can double the labeled-window share.

This variant keeps onsets, lags, channels and shared pulses of the variant
with the empirical beta distribution of the durations and changes only the
length of each interval. Within one draw and one incident type, every
generated interval receives the rank of its duration in seconds among all
generated intervals of that type; the length in samples is the same quantile
(interpolated in log scale) of the real interval lengths of the source
channel and type, taken from the fitting channels only. When the source
channel has fewer than MIN_PIECES real intervals of the type, its intervals
of all types are used; when it has fewer than MIN_PIECES in total, the knot
conversion is kept and capped at the largest real interval of the type on
the fitting channels.

Outputs carry the prefix generated_samples in results\\ and never overwrite
the outputs of the other variants.

Usage: python generated_plan_samples.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generated_plan as GP  # noqa: E402

HE, EP = GP.HE, GP.EP
PREFIX = "generated_samples"
NAME = "generated marks, empirical beta distribution of the durations, shared repeats and durations in samples"
MIN_PIECES = 5
MIN_RANKED = 10

_EV = None
_TABLES = {}


def real_pieces():
    """Real intervals of the stream cache with their length in samples."""
    global _EV
    if _EV is None:
        ev = pd.read_csv(os.path.join(EP.CACHE, "real_M1_events.csv"))
        ev["n"] = ev.u1 - ev.u0
        _EV = ev[ev.n > 0].copy()
    return _EV


def length_tables(fit):
    """Sorted log lengths per (channel, type), per channel and the largest length per type, fitting channels only."""
    key = tuple(sorted(fit))
    if key not in _TABLES:
        e = real_pieces()
        e = e[e.channel.isin(fit)]
        by_type = {(c, t): np.sort(np.log(g.n.values)) for (c, t), g in e.groupby(["channel", "cat"])}
        by_chan = {c: np.sort(np.log(g.n.values)) for c, g in e.groupby("channel")}
        cap = e.groupby("cat").n.max().to_dict()
        _TABLES[key] = (by_type, by_chan, cap)
    return _TABLES[key]


def ranks(gen):
    """Rank in (0, 1) of every generated interval duration within its type, keyed by (incident, row, piece)."""
    vals = {}
    for i, (on, k, lags0) in enumerate(gen):
        for j, (chf, lag, dur, nk) in enumerate(lags0):
            pieces = [(x, d) for x, d in nk] if isinstance(nk, list) else [(lag, dur)]
            for p, (x, d) in enumerate(pieces):
                vals.setdefault(k, []).append(((i, j, p), d))
    out = {}
    for k, v in vals.items():
        if len(v) < MIN_RANKED:
            continue
        d = np.array([x[1] for x in v]) + np.random.default_rng(len(v)).random(len(v)) * 1e-6
        r = (np.argsort(np.argsort(d)) + 0.5) / len(d)
        for (key, _), u in zip(v, r):
            out[key] = float(u)
    return out


def place_generated(gen, ref, fit, K, spans, length, rng_pair, match, events, step, rng, count, repeats=None):
    """Intervals of the held-out channels, as in generated_plan.place_generated, with lengths in samples."""
    by_type, by_chan, cap = length_tables(fit)
    rk = ranks(gen)
    a_, b_ = HE.matched_order(list(fit), *match, rng_pair), HE.matched_order(list(ref), *match, rng_pair)
    partner = {a_[i]: b_[i] for i in range(min(len(a_), len(b_)))}
    acc = {c: [] for c in ref}

    def bump(name):
        """Increase the counter of one name."""
        count[name] = count.get(name, 0) + 1

    for i, (on, k, lags0) in enumerate(gen):
        typ = EP.CATS[k]
        lags = []
        for j, (chf, lag, dur, nk) in enumerate(lags0):
            if isinstance(nk, list):
                lags += [(chf, x, d, -1 if p else 1, (i, j, p)) for p, (x, d) in enumerate(nk)]
            else:
                lags.append((chf, lag, dur, nk, (i, j, 0)))
        for chf, lag, dur, nk, key in lags:
            c = partner.get(chf)
            if c is None:
                continue
            a = on + lag
            if not HE.inside(spans[c], np.array([a]))[0]:
                continue
            count["rows"] += 1
            cats = events[chf][0] if chf in events else np.zeros(0, int)
            if len(cats) == 0:
                count["dropped, source without intervals"] += 1
                continue
            pos = np.flatnonzero(cats == k)
            if len(pos) == 0:
                count["amplitude from another category"] += 1
                pos = np.arange(len(cats))
            p = int(pos[rng.integers(len(pos))])
            ku, kt = K[c]
            u0 = float(np.interp(a, kt, ku))
            table = by_type.get((chf, typ))
            if table is None or len(table) < MIN_PIECES:
                table = by_chan.get(chf)
                if table is not None and len(table) >= MIN_PIECES:
                    bump("length from all types of the source channel")
            if key in rk and table is not None and len(table) >= MIN_PIECES:
                n = float(np.exp(np.quantile(table, rk[key])))
                bump("length in samples from the source channel")
            else:
                su, st = K[chf]
                n = float(np.interp(a + dur, st, su) - np.interp(a, st, su))
                if n < 1.0:
                    count["length from the receiving channel"] += 1
                    n = float(np.interp(a + dur, kt, ku) - u0) * step[c] / step[chf]
                n = min(n, float(cap.get(typ, n)))
                bump("length from the knots, capped")
            u1 = max(min(u0 + max(n, 1.0), length[c] - 1), u0)
            if nk == -1:
                count["repeated intervals"] += 1
                nk = 1
            if nk == 1:
                acc[c].append((k, u0, u1, chf, p))
                continue
            for q, (x0, x1) in enumerate(GP.split(u0, u1, nk, repeats[typ], rng)):
                if q > 0:
                    count["repeated intervals"] += 1
                    p = int(pos[rng.integers(len(pos))])
                acc[c].append((k, x0, x1, chf, p))
    syn, src = {}, {}
    for c in ref:
        r = sorted(acc[c], key=lambda x: x[1])
        syn[c] = (np.array([x[0] for x in r], int), np.array([x[1] for x in r]), np.array([x[2] for x in r]))
        src[c] = [(x[3], x[4]) for x in r]
    return syn, src, {v: k for k, v in partner.items()}


if __name__ == "__main__":
    GP.VARIANT_NAMES["betad"] = (PREFIX, NAME)
    GP.place_generated = place_generated
    sys.argv = [sys.argv[0], "--variant", "betad"]
    GP.main()
