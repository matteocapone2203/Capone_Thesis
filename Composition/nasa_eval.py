"""
Acquisition-chain composition of the NASA classes at native resolution.

NASA windows are 250 samples long and upsampled 40x to the common length, so
the chain is applied at native resolution and the composite is upsampled with
the same linear resampling used when the windows are loaded. Generated segments
are the cached pools of the official model (only read).

Methods:
  N3    replica of the earlier interval composition (segment stretched on the
        interval of a random real window, end values outside), at full length
  NT    native composition: the segment is stretched on the native interval of
        a paired real window, mapped to the value range of that window, passed
        through the hold and quantizer stages of that window, then upsampled
  NTr   as NT with random pairing
Variants of NT are selected with the environment variable NT_STAGES (letters:
R range mapping, H hold, Q quantizer).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import bs_common as B
import common_utils_V3 as cu3
import ConditionalDiffusionUNet_Unified as U
import tc_core as T

MB_POOLS = os.path.join(B.TESI, "MatchedBackgroundEvaluation", "pools")
NATIVE = 250
UP = B.L // NATIVE
STAGES = os.environ.get("NT_STAGES", "RHQ")
K_FRAC = float(os.environ.get("TC_KFRAC", "0.1"))
SPLIT = os.environ.get("NT_SPLIT", "")
# Guidance scale of the segment pool: empty for the official pools, otherwise the pools sampled by gen_guidance.py.
GS = os.environ.get("NT_GS", "")
# Evaluation seeds (comma-separated), default the six seeds of the protocol.
SEEDS = [int(v) for v in os.environ["NT_SEEDS"].split(",")] if os.environ.get("NT_SEEDS") else B.SEEDS


def gen_pool(cname, seed):
    """Generated segment pool of one class and seed, optionally at a fixed guidance scale."""
    if GS:
        return np.load(os.path.join(B.HERE, "cache", "gpools", f"pool_{cname}_g{float(GS):g}_{seed}.npy"))
    return np.load(os.path.join(MB_POOLS, f"pool_{cname}_{seed}.npy"))


def upsample(w):
    """Linear resampling of a window to the common length."""
    return np.interp(np.linspace(0, 1, B.L), np.linspace(0, 1, len(w)), w).astype(np.float32)


def hold_share(x, tol=1e-9):
    """Share of samples whose value does not change from the previous sample."""
    return float((np.abs(np.diff(x)) <= tol).mean())


class NCtx:
    """Real windows, intervals and chain parameters of one NASA class, shared by the compositions."""
    def __init__(self, cname):
        """Load the real windows, intervals and chain parameters of one NASA class."""
        self.cname = cname
        self.real, self.meta = B.real_class(cname)
        data, meta = B.pool()
        idx = np.flatnonzero(meta.cls.values == cname)
        iv = np.load(os.path.join(B.HERE, "cache", "intervals.npy"))[idx]
        self.seg = np.load(os.path.join(B.HERE, "cache", "segments.npy"))[idx]
        self.native = [np.load(p).squeeze().astype(np.float64) for p in self.meta.path]
        rows = []
        for k, x in enumerate(self.native):
            n = len(x)
            lo = int(round(iv[k, 0] * (n - 1) / (B.L - 1)))
            hi = int(round(iv[k, 1] * (n - 1) / (B.L - 1)))
            lo = min(lo, n - 2)
            rows.append(dict(lo=lo, hi=min(max(hi, lo + 1), n - 1), n=n, mn=x.min(), ptp=np.ptp(x), q=T.quant_step(x),
                             h=hold_share(x)))
        self.bank = pd.DataFrame(rows)
        self.tb = pd.read_csv(os.path.join(B.HERE, "cache", f"bank_{cname}{T.BANK_TAG}.csv"))
        f = T.seg_features(self.seg)
        self.f_mu, self.f_sd = f.mean(axis=0), f.std(axis=0) + 1e-9
        self.fz = (f - self.f_mu) / self.f_sd


def compose_native(seg, b, rng, stages=STAGES):
    """Compose one window at native resolution: background, stretched segment and chain stages."""
    n, lo, hi = int(b.n), int(b.lo), int(b.hi)
    dur = hi - lo + 1
    y = np.empty(n)
    y[:lo] = seg[0]
    y[lo:hi + 1] = U.stretch_segment(seg, dur, nearest=False)
    y[hi + 1:] = seg[-1]
    span = np.ptp(y)
    if "R" in stages and span > 1e-6:
        y = (y - y.min()) / span * b.ptp + b.mn
    if "H" in stages and b.h > 0:
        # Sample and hold triggered by a Bernoulli sequence: each sample keeps the previous value with probability h.
        keep = rng.random(n) < b.h
        keep[0] = False
        idx = np.where(keep, 0, np.arange(n))
        idx = np.maximum.accumulate(idx)
        y = y[idx]
    if "Q" in stages and b.q > 0:
        off = rng.uniform(0, b.q)
        y = np.round((y - off) / b.q) * b.q + off
        y = np.clip(y, b.mn, b.mn + b.ptp)
    return upsample(y)


def method_nt(ctx, seed, n, allowed, random_pairing=False):
    """Composition with a real window of the same class as background."""
    rng = np.random.default_rng(seed)
    segs = gen_pool(ctx.cname, seed)[:n]
    cand = np.flatnonzero(allowed)
    fz = (T.seg_features(segs) - ctx.f_mu) / ctx.f_sd
    k = max(1, int(round(K_FRAC * len(cand))))
    out = np.empty((n, B.L), dtype=np.float32)
    for i in range(n):
        if random_pairing:
            j = rng.choice(cand)
        else:
            d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
            j = cand[rng.choice(np.argsort(d)[:k])]
        out[i] = compose_native(segs[i], ctx.bank.iloc[j], rng)
    return out


def method_n3(ctx, seed, n, allowed):
    """Composition with the full acquisition chain fitted on the paired real window."""
    segs = gen_pool(ctx.cname, seed)[:n]
    data, meta = B.pool()
    idx = np.flatnonzero(meta.cls.values == ctx.cname)
    iv = np.load(os.path.join(B.HERE, "cache", "intervals.npy"))[idx][allowed]
    rng = np.random.default_rng(seed)
    out = np.empty((n, B.L), dtype=np.float32)
    for i, s in enumerate(segs):
        lo, hi = iv[rng.integers(len(iv))]
        dur = int(hi - lo + 1)
        out[i, :lo] = s[0]
        out[i, lo:lo + dur] = U.stretch_segment(s, dur, nearest=False)
        out[i, lo + dur:] = s[-1]
    return out


def method_real_seg(ctx, seed, n, allowed):
    """Diagnostic: NT on real segments of bank windows."""
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(allowed)
    js = rng.choice(cand, n)
    return np.stack([compose_native(ctx.seg[j], ctx.bank.iloc[rng.choice(cand)], rng) for j in js])


NAT_KERNEL = max(3, int(round(T.SLOW_KERNEL * NATIVE / B.L)) | 1)
NC_SIDES = os.environ.get("NC_SIDES", "ends")
NC_RAW = os.environ.get("NC_RAW", "0") == "1"
NC_RANGE = os.environ.get("NC_RANGE", "1") == "1"


def nc_window(ctx, seg, j, rng):
    """Native acquisition chain: smoothed segment on the paired interval, texture of the paired window, its value range, upsampling."""
    b, bb = ctx.tb.iloc[j], ctx.bank.iloc[j]
    lo, hi, n = int(bb.lo), int(bb.hi), int(bb.n)
    sides = (b.l_level, b.l_slope, b.r_level, b.r_slope) if NC_SIDES == "fit" else (np.nan, 0.0, np.nan, 0.0)
    if NC_RAW:
        # The generated segment is kept with its own small-scale content; only the placement and the range follow the paired window.
        y = np.empty(n)
        y[lo:hi + 1] = U.stretch_segment(seg, hi - lo + 1, nearest=False)
        y[:lo] = (sides[0] + sides[1] * np.arange(lo)) if np.isfinite(sides[0]) else y[lo]
        y[hi + 1:] = (sides[2] + sides[3] * np.arange(n - hi - 1)) if np.isfinite(sides[2]) else y[hi]
    else:
        y = T.compose_slow(seg, lo, hi, sides, n, NAT_KERNEL)
        tex = {k: float(b[k]) for k in T.TEX_KEYS + T.IMP_KEYS}
        y = T.apply_texture(y, tex, rng)
    span = np.ptp(y)
    if NC_RANGE and span > 1e-9:
        y = (y - y.min()) / span * bb.ptp + bb.mn
    return upsample(y)


def method_nc(ctx, seed, n, allowed, real_segments=False):
    """Composition at native resolution with paired chain parameters, optionally with real segments."""
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(allowed)
    segs = ctx.seg[rng.choice(cand, n)] if real_segments else gen_pool(ctx.cname, seed)[:n]
    fz = (T.seg_features(segs) - ctx.f_mu) / ctx.f_sd
    k = max(1, int(round(K_FRAC * len(cand))))
    out = np.empty((n, B.L), dtype=np.float32)
    for i in range(n):
        d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
        out[i] = nc_window(ctx, segs[i], cand[rng.choice(np.argsort(d)[:k])], rng)
    return out


def method_n4(ctx, seed, n, allowed):
    """N3 with real segments of the bank windows (diagnostic)."""
    rng = np.random.default_rng(seed)
    segs = ctx.seg[rng.choice(np.flatnonzero(allowed), n)]
    data, meta = B.pool()
    iv = np.load(os.path.join(B.HERE, "cache", "intervals.npy"))[np.flatnonzero(meta.cls.values == ctx.cname)][allowed]
    out = np.empty((n, B.L), dtype=np.float32)
    for i, s in enumerate(segs):
        lo, hi = iv[rng.integers(len(iv))]
        dur = int(hi - lo + 1)
        out[i, :lo] = s[0]
        out[i, lo:lo + dur] = U.stretch_segment(s, dur, nearest=False)
        out[i, lo + dur:] = s[-1]
    return out


NW_TAG = os.environ.get("NW_TAG", "all")
NW_GS = float(os.environ.get("NW_GS", "1"))


def method_nw(ctx, seed, n, allowed):
    """Whole native windows of the dedicated native model (nasa_native_train.py), upsampled to the common length."""
    p = os.path.join(B.HERE, "cache", "nasa_native", f"pool_{NW_TAG}_g{NW_GS:g}_{ctx.cname}_{seed}.npy")
    return np.stack([upsample(w) for w in np.load(p)[:n]])


METHODS = {"NW": method_nw, "N4": method_n4, "NC": method_nc, "NCs": lambda c, s, n, a: method_nc(c, s, n, a, real_segments=True),
           "N3": method_n3, "NT": method_nt, "NTr": lambda c, s, n, a: method_nt(c, s, n, a, random_pairing=True),
           "NTs": method_real_seg}


def split_sets(ctx, s):
    """
    Reference subset and pairing bank. By default the protocol of the earlier
    evaluation (reference drawn with the seed, bank = whole class, since most
    NASA classes have fewer than 400 windows). With NT_SPLIT=channel the
    channels are split in two halves by the seed: reference from one half,
    bank from the other.
    """
    N = len(ctx.real)
    if SPLIT == "channel":
        ch = np.unique(ctx.meta.channel.values)
        rng = np.random.default_rng(s)
        half = set(rng.choice(ch, len(ch) // 2, replace=False))
        in_ref = np.array([c in half for c in ctx.meta.channel.values])
        pick = np.flatnonzero(in_ref)
        if len(pick) > B.N_MAX:
            pick = np.sort(rng.choice(pick, B.N_MAX, replace=False))
        return pick, ~in_ref
    n = min(N, B.N_MAX)
    pick = np.sort(np.random.default_rng(s).choice(N, n, replace=False)) if N > n else np.arange(N)
    return pick, np.ones(N, dtype=bool)


def run(classes, methods, tag):
    """Evaluate the listed NASA classes and methods and store the scores in a JSON file."""
    res_path = os.path.join(B.HERE, "results", f"{tag}.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for cname in classes:
        ctx = NCtx(cname)
        for mname in methods:
            key = f"{cname}|{mname}"
            if key in res:
                continue
            t0, vals = time.time(), []
            for s in SEEDS:
                pick, allowed = split_sets(ctx, s)
                synth = METHODS[mname](ctx, s, len(pick), allowed)
                vals.append(B.metrics(ctx.real[pick], synth, s))
                if s == 0:
                    np.save(os.path.join(B.HERE, "examples", f"{tag}_{cname}_{mname}.npy"), synth[:36])
            v = np.array(vals, dtype=float)
            res[key] = dict(mean=np.nanmean(v, axis=0).tolist(), std=np.nanstd(v, axis=0).tolist())
            json.dump(res, open(res_path, "w"), indent=1)
            m = res[key]["mean"]
            print(f"{cname:17s} {mname:4s} Fr {m[0]:.4f} ACF {m[1]:.3f} Disc {m[2]:.3f} TSTR {m[3]:.4f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    run(sys.argv[1].split(","), sys.argv[2].split(","), sys.argv[3])
