"""
Held-out channel evaluation of the overlay and of the class-specific Comm Gaps
composition.

The compositions are those of MatchedBackgroundEvaluation/mb_eval.py: V0, the
overlay of the segment on the nominal baseline at a position drawn from the
class position statistics, and V1, the mode-aware composition of
ConditionalDiffusionUNet_Unified.mode_aware_composites. For every seed the
channels of the class are split in two halves as in tc_eval.py: the reference
windows come from one half, and every real window used by the composition
(interval positions and durations, mode buckets, constant share, range
distribution of the oscillating windows) comes from the other half. The
segments are the cached pools of the official model (only read).

Usage: python heldout_mb.py <classes> <variants> <tag>
"""
import json
import os
import sys
import time

import numpy as np
import torch

import bs_common as B
import common_utils_V3 as cu3
import ConditionalDiffusionUNet_Unified as U

MB_POOLS = os.path.join(B.REPO_ROOT, "MatchedBackgroundEvaluation", "pools")
args = U.build_arg_parser().parse_args([])
ck = torch.load(os.path.join(B.REPO_ROOT, "Scripts", "Diffusion", "ConditionalDiffusionUNet_Unified.pth"), map_location="cpu",
                weights_only=False)
POSITION = ck["position_stats"]
SEG_LEN = ck["seg_len"]


def channel_split(meta, seed):
    """Reference indices (at most N_MAX, from one half of the channels) and mask of the other half."""
    ch = np.unique(meta.channel.values)
    rs = np.random.default_rng(seed)
    half = set(rs.choice(ch, len(ch) // 2, replace=False))
    in_ref = np.array([c in half for c in meta.channel.values])
    pick = np.flatnonzero(in_ref)
    if len(pick) > B.N_MAX:
        pick = np.sort(rs.choice(pick, B.N_MAX, replace=False))
    return pick, ~in_ref


def overlay(segs, ci, cname, seed):
    """V0 of mb_eval.py: nominal baseline and start drawn from the class position statistics."""
    rng = np.random.default_rng(seed)
    stats = POSITION[cname]
    base = cu3.generate_nominal_baseline(B.L, len(segs), seed=seed + ci, source=B.SOURCE[cname])
    out = np.empty((len(segs), B.L), dtype=np.float32)
    for i in range(len(segs)):
        rs = float(np.clip(rng.normal(stats["rel_start_mean"], stats["rel_start_std"]), 0.0, 1.0 - SEG_LEN / B.L))
        out[i] = cu3.overlay_segment_on_baseline(base[i], segs[i], int(round(rs * B.L)), blend=args.overlay_blend)
    return out


def run(classes, variants, tag):
    res_path = os.path.join(B.HERE, "results", f"{tag}.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    allseg = np.load(os.path.join(B.HERE, "cache", "segments.npy"))
    data, meta_all = B.pool()
    for cname in classes:
        ci = B.CLASSES.index(cname)
        real, meta = B.real_class(cname)
        seg = allseg[np.flatnonzero(meta_all.cls.values == cname)]
        for v in variants:
            key = f"{cname}|{v}"
            if key in res:
                continue
            t0, vals, modes = time.time(), [], []
            for s in B.SEEDS:
                pick, allowed = channel_split(meta, s)
                n = len(pick)
                pool = np.load(os.path.join(MB_POOLS, f"pool_{cname}_{s}.npy"))
                if v == "V0":
                    synth = overlay(pool[:n], ci, cname, s)
                else:
                    # V1 of mb_eval.py, with the constant share and the real windows taken from the bank half only.
                    rng = np.random.default_rng(s)
                    share = float((seg[allowed].std(axis=1) < U.CONSTANT_TOL).mean())
                    segs = U.snap_constant_segments(U.match_constant_fraction(pool, n, share, rng))
                    synth = U.mode_aware_composites(segs, real[allowed], cname, B.SOURCE[cname], s + ci, rng,
                                                    args.overlay_blend)
                vals.append(B.metrics(real[pick], synth, s))
                modes.append((np.bincount(U.segment_modes(synth, plateau_tol=1e-3), minlength=3) / n).tolist())
                if s == 0:
                    np.save(os.path.join(B.HERE, "examples", f"{tag}_{cname}_{v}.npy"), synth[:36])
            a = np.array(vals, dtype=float)
            res[key] = dict(mean=np.nanmean(a, axis=0).tolist(), std=np.nanstd(a, axis=0).tolist(),
                            modes=np.mean(modes, axis=0).tolist(), n_ref=int(n))
            json.dump(res, open(res_path, "w"), indent=1)
            m = res[key]["mean"]
            print(f"{cname:17s} {v} Fr {m[0]:.4f} ACF {m[1]:.3f} Disc {m[2]:.3f} TSTR {m[3]:.4f}  ({time.time() - t0:.0f}s)",
                  flush=True)


if __name__ == "__main__":
    run(sys.argv[1].split(","), sys.argv[2].split(","), sys.argv[3])
