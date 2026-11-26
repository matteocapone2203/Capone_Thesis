"""
Evaluation of the acquisition-chain composition on the ESA classes.

Generated segments are the cached outputs of the official model
(MatchedBackgroundEvaluation/pools), so no sampling is run. For every seed the
reference subset is drawn as in bs_common.evaluate and the bank entries used for
pairing are restricted to the windows outside that subset (held-out pairing).

Methods:
  V6h   replica of the held-out in-interval noise composition of the earlier study
  TC    segment slow part stretched on the interval of a paired bank window,
        background outside the interval from the linear side fits of that
        window, acquisition chain with the texture parameters of that window,
        normalization to the range of that window; pairing by k nearest
        neighbours on the segment descriptors
  TCr   as TC with the bank window drawn at random within the class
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
K_NN = int(os.environ.get("TC_K", "0"))
# Share of the held-out bank among which the paired window is drawn (soft nearest-neighbour pairing).
K_FRAC = float(os.environ.get("TC_KFRAC", "0.1"))


def k_pairing(n_cand):
    """Number of nearest neighbours used in the pairing for a given number of candidates."""
    return K_NN if K_NN > 0 else max(1, int(round(K_FRAC * n_cand)))


NORM_MODE = os.environ.get("TC_NORM", "range")
# Reference/bank split: by window (default) or by channel (TC_SPLIT=channel).
SPLIT = os.environ.get("TC_SPLIT", "")
FEAT_SET = os.environ.get("TC_FEAT", "base")
FEAT_COLS = [f"f{c}" for c in range(7)] + ([f"g{c}" for c in range(4)] if FEAT_SET == "ext" else [])


def pair_features(segs):
    """Feature vector of the segments used to pair them with real windows."""
    f = T.seg_features(segs)
    return np.hstack([f, T.seg_features_extra(segs)]) if FEAT_SET == "ext" else f


CI ={c: i for i, c in enumerate(B.CLASSES)}


class Ctx:
    """Per-class data shared by the methods."""

    def __init__(self, cname):
        """Load the real windows, the chain bank and the segments of one ESA class."""
        self.cname = cname
        self.real, self.meta = B.real_class(cname)
        self.bank = pd.read_csv(os.path.join(B.HERE, "cache", f"bank_{cname}{T.BANK_TAG}.csv"))
        allseg = np.load(os.path.join(B.HERE, "cache", "segments.npy"))
        self.real_seg = allseg[self.bank.pool_index.values]
        self.share = float((self.real_seg.std(axis=1) < U.CONSTANT_TOL).mean())
        f = self.bank[FEAT_COLS].values
        self.f_mu, self.f_sd = f.mean(axis=0), f.std(axis=0) + 1e-9
        self.fz = (f - self.f_mu) / self.f_sd
        self.buckets = U._mode_buckets(self.real_seg)


def texture_targets(bank):
    """Standardizable descriptors of the bank windows that the pairing should match: texture, range, interval."""
    return np.column_stack([
        np.log10(bank.sigma + 1e-12), bank.phi, (bank.q > 0) * 1.0, np.log10(bank.rho_up + bank.rho_dn + 1e-4),
        (bank.per_a > 0) * 1.0, np.log10(bank.ptp + 1e-12), ((bank.imp_n_up + bank.imp_n_dn) > 0) * 1.0,
        (bank.hi - bank.lo) / B.L, bank.lo / B.L])


def learned_pairing(ctx, allowed, segs, rng, k=None):
    """
    Bank entries for generated segments: a random forest trained on the
    held-out windows predicts the texture descriptors of a segment from its
    descriptors, and a window is drawn among the k bank windows closest to
    that prediction.
    """
    from sklearn.ensemble import RandomForestRegressor
    k = k or K_NN
    cand = np.flatnonzero(allowed)
    X = np.hstack([ctx.bank[[f"f{c}" for c in range(7)]].values, ctx.bank[[f"g{c}" for c in range(4)]].values])
    Y = texture_targets(ctx.bank)
    mu, sd = Y[cand].mean(axis=0), Y[cand].std(axis=0) + 1e-9
    Yz = (Y - mu) / sd
    rf = RandomForestRegressor(200, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(X[cand], Yz[cand])
    P = rf.predict(np.hstack([T.seg_features(segs), T.seg_features_extra(segs)]))
    out = np.empty(len(segs), dtype=int)
    for i, p in enumerate(P):
        d = ((Yz[cand] - p) ** 2).sum(axis=1)
        out[i] = cand[rng.choice(np.argsort(d)[:k])]
    return out


GS = os.environ.get("TC_GS", "")


def segments_for(ctx, seed, n, rng):
    # Empty TC_GS: official pools at the adopted guidance scale; otherwise the pools sampled by gen_guidance.py.
    """Generated segments of one class with the constant share of the real class."""
    pool = np.load(os.path.join(B.HERE, "cache", "gpools", f"pool_{ctx.cname}_g{float(GS):g}_{seed}.npy") if GS
                   else os.path.join(MB_POOLS, f"pool_{ctx.cname}_{seed}.npy"))
    return U.snap_constant_segments(U.match_constant_fraction(pool, n, ctx.share, rng))


def tc_window(ctx, seg, j, rng):
    """Acquisition-chain composite of one generated segment with bank entry j."""
    b = ctx.bank.iloc[j]
    lo, hi = int(b.lo), int(b.hi)
    y = T.compose_slow(seg, lo, hi, (b.l_level, b.l_slope, b.r_level, b.r_slope), B.L)
    tex = {k: float(b[k]) for k in T.TEX_KEYS + T.IMP_KEYS if k in b.index}
    y = T.apply_texture(y, tex, rng)
    return normalize(y, b)


def normalize(y, b):
    """
    Dataset normalization of ESA_Mission.m on the composite: the minimum is
    moved to zero, and the window is stretched to unit range only when the
    paired real window was (its range reached the preprocessing floor).
    """
    span = float(np.ptp(y))
    z = y - y.min()
    if NORM_MODE == "mwn":
        return y.astype(np.float32)
    if NORM_MODE == "range":
        # The window range is a property of the preprocessing floor of the paired channel, not of the event.
        return (z / span * b.ptp if span > 1e-12 else z).astype(np.float32)
    if (b.ptp > 0.98 or span > 1.0) and span > 1e-12:
        z = z / span
    return z.astype(np.float32)


def method_tc(ctx, seed, n, allowed, random_pairing=False, real_segments=False, learned=False):
    """Compose n windows through the acquisition chain, with configurable pairing and segment source."""
    rng = np.random.default_rng(seed)
    if real_segments:
        # Diagnostic: segments of held-out real windows in place of the generated ones.
        segs = ctx.real_seg[rng.choice(np.flatnonzero(allowed), n)]
    else:
        segs = segments_for(ctx, seed, n, rng)
    fz = (pair_features(segs) - ctx.f_mu) / ctx.f_sd
    cand = np.flatnonzero(allowed)
    out = np.empty((n, B.L), dtype=np.float32)
    paired = learned_pairing(ctx, allowed, segs, rng) if learned else None
    for i in range(n):
        if learned:
            j = paired[i]
        elif random_pairing:
            j = rng.choice(cand)
        else:
            d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
            j = cand[rng.choice(np.argsort(d)[:k_pairing(len(cand))])]
        out[i] = tc_window(ctx, segs[i], j, rng)
    if NORM_MODE == "mwn":
        return U.match_window_normalization(out, ctx.real, rng)
    return out


def method_v6h(ctx, seed, n, allowed, real_segments=False):
    """Replica of the V6h composition (see OracleSegmentEvaluation/eval_interval_noise_heldout.py)."""
    rng = np.random.default_rng(seed)
    if real_segments:
        segs = ctx.real_seg[rng.choice(np.flatnonzero(allowed), n)].astype(np.float32)
    else:
        segs = segments_for(ctx, seed, n, rng)
    modes, buckets = U.segment_modes(segs), U._mode_buckets(segs)
    nominal = cu3.generate_nominal_baseline(B.L, n, seed=seed + CI[ctx.cname], source="ESA")
    noise_rng, interval_rng = np.random.default_rng(seed + 7), np.random.default_rng(seed + 13)
    out = np.empty((n, B.L), dtype=np.float32)
    for i, segment in enumerate(segs):
        cand = np.flatnonzero((ctx.buckets == buckets[i]) & allowed)
        if len(cand) == 0:
            cand = np.flatnonzero(allowed)
        j = rng.choice(cand)
        w = ctx.real[j]
        lo, hi = int(ctx.bank.lo[j]), int(ctx.bank.hi[j])
        dur = hi - lo + 1
        parts = [p for p in (w[:lo], w[hi + 1:]) if len(p) > 2]
        outside = np.concatenate([w[:lo], w[hi + 1:]])
        if len(outside) > 100:
            level, amp = outside.mean(), outside.std()
            hf = np.concatenate([np.diff(p) for p in parts]).std() / np.sqrt(2.0)
            if amp < 1e-3:
                baseline = np.full(B.L, level, dtype=np.float32)
            else:
                bb = nominal[i]
                z = (bb - bb.mean()) / max(float(bb.std()), 1e-6)
                baseline = np.clip(level + amp * z + noise_rng.normal(0.0, hf, B.L), 0.0, 1.0).astype(np.float32)
        else:
            baseline = nominal[i] if modes[i] == U.MODE_OSCILLATING else np.zeros(B.L, dtype=np.float32)
        st = U.stretch_segment(segment, dur, nearest=modes[i] != U.MODE_OSCILLATING)
        if dur > 2:
            resid = np.diff(w[lo:hi + 1].astype(np.float64)).var() - np.diff(st.astype(np.float64)).var()
            st = np.clip(st + interval_rng.normal(0.0, np.sqrt(max(resid, 0.0) / 2.0), dur), 0.0, 1.0).astype(np.float32)
        out[i] = cu3.overlay_segment_on_baseline(baseline, st, lo, blend=6)
    return U.match_window_normalization(out, ctx.real, rng)


def method_rec(ctx, seed, n, allowed):
    """Diagnostic upper bound of the chain: every reference window rebuilt from its own real segment and its own parameters."""
    rng = np.random.default_rng(seed)
    ref = np.flatnonzero(~allowed)
    return np.stack([tc_window(ctx, ctx.real_seg[j], j, rng) for j in ref])


METHODS = {
    "REC": lambda ctx, s, n, a: method_rec(ctx, s, n, a),
    "V6h": lambda ctx, s, n, a: method_v6h(ctx, s, n, a),
    "TC": lambda ctx, s, n, a: method_tc(ctx, s, n, a),
    "TCr": lambda ctx, s, n, a: method_tc(ctx, s, n, a, random_pairing=True),
    "V6hs": lambda ctx, s, n, a: method_v6h(ctx, s, n, a, real_segments=True),
    "TCs": lambda ctx, s, n, a: method_tc(ctx, s, n, a, real_segments=True),
    "TCm": lambda ctx, s, n, a: method_tc(ctx, s, n, a, learned=True),
    "TCms": lambda ctx, s, n, a: method_tc(ctx, s, n, a, learned=True, real_segments=True),
}


def run(classes, methods, tag, seeds=B.SEEDS, save_examples=True):
    """Evaluate the listed ESA classes and methods and store the scores in a JSON file."""
    res_path = os.path.join(B.HERE, "results", f"{tag}.json")
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for cname in classes:
        ctx = Ctx(cname)
        N = len(ctx.real)
        for mname in methods:
            key = f"{cname}|{mname}"
            if key in res:
                continue
            t0 = time.time()
            vals = []
            for s in seeds:
                if SPLIT == "channel":
                    # Reference windows from one half of the channels, pairing bank from the other half.
                    ch = np.unique(ctx.meta.channel.values)
                    rs = np.random.default_rng(s)
                    half = set(rs.choice(ch, len(ch) // 2, replace=False))
                    in_ref = np.array([c in half for c in ctx.meta.channel.values])
                    pick = np.flatnonzero(in_ref)
                    if len(pick) > B.N_MAX:
                        pick = np.sort(rs.choice(pick, B.N_MAX, replace=False))
                    allowed = ~in_ref
                else:
                    n = min(N, B.N_MAX)
                    pick = np.sort(np.random.default_rng(s).choice(N, n, replace=False)) if N > n else np.arange(N)
                    allowed = np.ones(N, dtype=bool)
                    allowed[pick] = False
                n = len(pick)
                synth = METHODS[mname](ctx, s, n, allowed)
                vals.append(B.metrics(ctx.real[pick], synth, s))
                if s == 0 and save_examples:
                    os.makedirs(os.path.join(B.HERE, "examples"), exist_ok=True)
                    np.save(os.path.join(B.HERE, "examples", f"{tag}_{cname}_{mname}.npy"), synth[:36])
            v = np.array(vals, dtype=float)
            res[key] = dict(mean=np.nanmean(v, axis=0).tolist(), std=np.nanstd(v, axis=0).tolist())
            json.dump(res, open(res_path, "w"), indent=1)
            m = res[key]["mean"]
            print(f"{cname:12s} {mname:6s} Fr {m[0]:.4f} ACF {m[1]:.3f} Disc {m[2]:.3f} TSTR {m[3]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return res


if __name__ == "__main__":
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Anomalies", "Rare_Events", "Comm_Gaps"]
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else ["V6h", "TC", "TCr"]
    tag = sys.argv[3] if len(sys.argv) > 3 else "esa_v1"
    run(classes, methods, tag)
