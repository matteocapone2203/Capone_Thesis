"""
Background outside the interval in the NASA interval composition.

The adopted composition (nasa_eval.method_n3) holds the end values of the
stretched segment outside the interval, so the background is flat, while in
the real windows about half of the native samples outside the interval move.
Variants, none of which copies a real window:

  N3    adopted composition (reference)
  N3m   the stretched segment is mirrored outward from each junction (repeated
        reflections when the side is longer than the interval)
  N3w   held mean-reverting walk started from the end value: at native
        resolution each sample is held with the class hold share, otherwise it
        moves by an increment drawn from the pooled increments of the class
        backgrounds (relative to the window range, random sign), with a pull
        towards the end value calibrated on the class background spread; the
        native side is upsampled linearly as the real windows are
  N3p   background paired with one real window of the class (allowed set): the
        native increments outside its interval, relative to its range, are
        resampled in contiguous blocks of BLOCK samples (block bootstrap) and
        accumulated from the end value, with one random sign per window, so
        that each synthetic window inherits the activity of a single real
        background (fully flat ones included) and the clustering of its held
        stretches, without reproducing its sequence

Class statistics are computed on the pairing windows (allowed) only. Every
variant is evaluated with the standard metrics (nasa_eval.run, protocol from
NT_SPLIT) and, unless "nocnn" is given, with the raw-window CNN of
exp5_xai.py (seeds 0-2, default protocol only).

Usage: python exp7_nasa_outside.py [classes] [methods] [nocnn]
"""
import json
import os
import sys
import time

import numpy as np

import bs_common as B
import ConditionalDiffusionUNet_Unified as U
import exp5_xai as X
import nasa_eval as NE

UP = NE.UP
BLOCK = 25
KAPPAS = np.array([0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])


def class_intervals(cname):
    """Fault intervals of the windows of one class."""
    _, meta = B.pool()
    return np.load(os.path.join(B.HERE, "cache", "intervals.npy"))[np.flatnonzero(meta.cls.values == cname)]


def side_parts(x, lo, hi):
    """Native outside parts of a full-length window, each ordered outward from the junction."""
    xn = x[::UP].astype(np.float64)
    lo_n, hi_n = lo // UP, hi // UP
    return [p for p in (xn[:lo_n][::-1], xn[hi_n + 1:]) if len(p) >= 5]


def walk(m, p_hold, inc, kappa, rng):
    """Deviation from the end value along m native samples outward: held mean-reverting walk."""
    e = np.zeros(m)
    moves = rng.random(m) >= p_hold
    steps = rng.choice(inc, m) * rng.choice((-1.0, 1.0), m)
    for k in range(1, m):
        # Held samples repeat the previous value exactly; the pull acts only when the sample moves.
        e[k] = (1 - kappa) * e[k - 1] + steps[k] if moves[k] else e[k - 1]
    return e


class Stats:
    """Background statistics of the class on the allowed windows, relative to the window range."""

    def __init__(self, ctx, allowed, iv_class):
        """Collect the background pieces outside the fault interval and their amplitude scales."""
        parts, rms = [], []
        for x, (lo, hi) in zip(ctx.real[allowed], iv_class[allowed]):
            r = max(float(np.ptp(x)), 1e-9)
            for p in side_parts(x, lo, hi):
                parts.append(np.diff(p) / r)
                rms.append(np.sqrt(np.mean((p - p[0]) ** 2)) / r)
        d = np.concatenate(parts) if parts else np.zeros(1)
        self.p_hold = float((np.abs(d) < 1e-9).mean())
        self.inc = np.abs(d[np.abs(d) >= 1e-9]) if (np.abs(d) >= 1e-9).any() else np.zeros(1)
        self.target = float(np.mean(rms)) if rms else 0.0
        lens = [len(p) for x, (lo, hi) in zip(ctx.real[allowed], iv_class[allowed]) for p in side_parts(x, lo, hi)]
        # Pull towards the end value: the one whose mean RMS deviation over the class side lengths matches the real one.
        g = np.random.default_rng(0)
        sim = [np.mean([np.sqrt(np.mean(walk(m, self.p_hold, self.inc, k, g) ** 2)) for m in lens[:200]]) for k in KAPPAS]
        self.kappa = float(KAPPAS[int(np.argmin(np.abs(np.array(sim) - self.target)))])


def outward(m_full, base, st, rng, span):
    """Full-resolution outside part of m_full samples, outward from the junction value base."""
    m_n = m_full // UP + 2
    e = walk(m_n, st.p_hold, st.inc, st.kappa, rng) * span
    t = np.arange(1, m_full + 1) / UP
    return base + np.interp(t, np.arange(m_n), e)


def window_increments(ctx, iv_class, allowed):
    """Native outside increments of each allowed window relative to its range, both sides concatenated outward."""
    out = []
    for x, (lo, hi) in zip(ctx.real[allowed], iv_class[allowed]):
        r = max(float(np.ptp(x)), 1e-9)
        parts = [np.diff(p) / r for p in side_parts(x, lo, hi)]
        out.append(np.concatenate(parts) if parts else np.zeros(0))
    return out


def block_side(m_full, base, d, sign, rng, span):
    """Full-resolution outside part outward from base, by block bootstrap of the native increments d."""
    m_n = m_full // UP + 2
    if len(d) == 0:
        return np.full(m_full, base)
    blk = min(BLOCK, len(d))
    steps = []
    while sum(len(s) for s in steps) < m_n:
        k = rng.integers(len(d) - blk + 1)
        steps.append(d[k:k + blk])
    e = np.concatenate([[0.0], np.cumsum(np.concatenate(steps)[:m_n - 1])]) * sign * span
    t = np.arange(1, m_full + 1) / UP
    return base + np.interp(t, np.arange(m_n), e)


def mirror(seg_st, m):
    """m samples continuing outward from index 0 of seg_st by repeated reflection."""
    n = len(seg_st)
    if n < 2:
        return np.full(m, seg_st[0])
    period = 2 * (n - 1)
    k = np.arange(1, m + 1) % period
    return seg_st[np.where(k < n, k, period - k)]


def method(ctx, seed, n, allowed, mode, return_iv=False):
    """Compose n NASA windows with a chosen background outside the fault interval."""
    segs = NE.gen_pool(ctx.cname, seed)[:n]
    iv_class = class_intervals(ctx.cname)
    iv = iv_class[allowed]
    rng = np.random.default_rng(seed)
    st = Stats(ctx, allowed, iv_class) if mode == "walk" else None
    incs = window_increments(ctx, iv_class, allowed) if mode == "paired" else None
    # Pairing only with windows that have a background long enough to be resampled.
    has_bg = np.flatnonzero([len(d) >= BLOCK for d in incs]) if mode == "paired" else None
    wrng = np.random.default_rng(seed + 211)
    out = np.empty((n, B.L), dtype=np.float32)
    used = np.empty((n, 2), dtype=int)
    for i, s in enumerate(segs):
        lo, hi = iv[rng.integers(len(iv))]
        dur = int(hi - lo + 1)
        y = U.stretch_segment(s, dur, nearest=False).astype(np.float64)
        out[i, lo:lo + dur] = y
        right = B.L - lo - dur
        if mode == "mirror":
            if lo > 0:
                out[i, :lo] = mirror(y, lo)[::-1]
            if right > 0:
                out[i, lo + dur:] = mirror(y[::-1], right)
        elif mode == "walk":
            span = max(float(np.ptp(y)), 1e-9)
            if lo > 0:
                out[i, :lo] = np.clip(outward(lo, s[0], st, wrng, span), 0.0, 1.0)[::-1]
            if right > 0:
                out[i, lo + dur:] = np.clip(outward(right, s[-1], st, wrng, span), 0.0, 1.0)
        elif mode == "paired":
            span = max(float(np.ptp(y)), 1e-9)
            d = incs[wrng.choice(has_bg)]
            sign = wrng.choice((-1.0, 1.0))
            if lo > 0:
                out[i, :lo] = np.clip(block_side(lo, s[0], d, -sign, wrng, span), 0.0, 1.0)[::-1]
            if right > 0:
                out[i, lo + dur:] = np.clip(block_side(right, s[-1], d, sign, wrng, span), 0.0, 1.0)
        else:
            out[i, :lo] = s[0]
            out[i, lo + dur:] = s[-1]
        used[i] = lo, hi
    return (out, used) if return_iv else out


MODES = {"N3": None, "N3m": "mirror", "N3w": "walk", "N3p": "paired"}
for _m, _mode in MODES.items():
    NE.METHODS[_m] = (lambda md: lambda ctx, s, n, a: method(ctx, s, n, a, md))(_mode)


def cnn_eval(classes, methods):
    """CNN discriminator evaluation of the listed classes and methods, cached in a JSON file."""
    path = os.path.join(B.HERE, "results", "exp7_nasa_outside_cnn.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    X.OUT = os.path.join(B.HERE, "exp7_nasa_outside")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in classes:
        ctx = NE.NCtx(cname)
        iv_class = class_intervals(cname)
        for mname in methods:
            key = f"{cname}|{mname}"
            if key in res:
                continue
            t0 = time.time()
            X.CUR = f"{cname}_{mname}"
            rows = []
            for s in X.CNN_SEEDS:
                pick, allowed = NE.split_sets(ctx, s)
                synth, iv_s = method(ctx, s, len(pick), allowed, MODES[mname], return_iv=True)
                r = X.cnn_explain(ctx.real[pick], iv_class[pick], synth, iv_s, s)
                r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
                rows.append(r)
            res[key] = rows
            json.dump(res, open(path, "w"), indent=1)
            ms = np.mean([r["mass_synth"] for r in rows], axis=0) / np.maximum(np.mean([r["len_synth"] for r in rows], axis=0), 1e-9)
            print(f"[CNN] {cname:17s} {mname:4s} cnn {np.mean([r['disc'] for r in rows]):.3f}+-{np.std([r['disc'] for r in rows]):.3f} "
                  f"rf {np.mean([r['rf']['disc'] for r in rows]):.3f} enrich out/border/in {np.round(ms, 2)} ({time.time() - t0:.0f}s)",
                  flush=True)


if __name__ == "__main__":
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Bias", "Drifting", "Erratic_Behavior", "Spikes"]
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else list(MODES)
    tag = "exp7_nasa_outside_heldout" if NE.SPLIT == "channel" else "exp7_nasa_outside_default"
    NE.run(classes, methods, tag)
    if "nocnn" not in sys.argv and NE.SPLIT != "channel":
        cnn_eval(classes, methods)
