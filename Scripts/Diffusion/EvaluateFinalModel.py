"""
Multi-seed evaluation of the unified conditional diffusion model.

Three stages, each writing one JSON file to --out-dir:

  reference  TRTR errors and real-vs-real floors at composite level (the
             floor is computed only for classes with at least 250 real
             samples).
  guidance   Segment- and composite-level metrics of every class other than
             Comm_Gaps at the guidance scales 1.0, 1.5 and 2.0, with the
             segment-level real-vs-real floor.
  commgaps   Default sampling and composition versus the class-specific
             composition for Comm_Gaps, with the shares of window types.

For a class with N real samples, n = min(N, 400) synthetic samples are
compared with n real ones; the evaluation is repeated over --n-seeds seeds,
which change both the generation noise and the real subset. Each metric row
is [Frechet distance, ACF MAD, discriminative score, TSTR MAE]; the Frechet
distance is NaN when the covariance estimate is singular.

The options that shaped the training pool (--esa-max-per-class, --seed, ...)
must match those of the training command. The checkpoint is never modified.
"""
import contextlib
import io
import json
import os
import sys
import time

import numpy as np
import torch

_DIFF_DIR = os.path.dirname(os.path.abspath(__file__))
_UTILS_DIR = os.path.join(os.path.dirname(_DIFF_DIR), "Utils")
sys.path.insert(0, _DIFF_DIR)
sys.path.insert(0, _UTILS_DIR)

import common_utils as cu
import common_utils_V3 as cu3
import ConditionalDiffusionUNet_Unified as U
from ConditionalDiffusionUNet_ProofOfConcept import ConditionalUNet1D, sample_ddim

# Guidance scales compared in the guidance stage.
GUIDANCES = (1.0, 1.5, 2.0)
# Upper bound on the number of samples per comparison (real and synthetic sides alike).
N_MAX = 400


class Context:
    """Pool, checkpoint and sampling utilities shared by the three stages."""

    def __init__(self, args, device):
        self.args = args
        self.device = device
        # The pool is rebuilt with the training options (a cap of 0 means no cap),
        # so that the real windows coincide with those used at training time.
        self.data, self.labels, self.class_names, self.class_sources = U.load_unified_pool(
            args.common_length, args.seed, args.dataset_root,
            esa_max_windows=args.esa_max_per_class or None)
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        if ck["class_names"] != self.class_names:
            raise RuntimeError("Class order mismatch between checkpoint and freshly loaded data.")
        self.seg_len = ck["seg_len"]
        self.position_stats = ck["position_stats"]
        # Real segments extracted with the same detectors as in training.
        self.segments, self.seg_labels, _, _ = cu3.extract_anomaly_segments(
            self.data, self.labels, self.class_names, seg_len=self.seg_len)
        self.length = self.data.shape[1]
        self.model = ConditionalUNet1D(num_classes=len(self.class_names), base_ch=ck["base_ch"]).to(device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        # Noise schedule identical to the one used for training.
        beta = torch.linspace(0.0001, 0.02, args.timesteps, device=device)
        self.alpha_bar = torch.cumprod(1.0 - beta, dim=0)

    def generate(self, class_idx, n, seed, guidance):
        """Sample n segments of a class with a given guidance scale, rescaled to [0, 1]."""
        torch.manual_seed(seed)
        parts = []
        # Generation is split in chunks of at most N_MAX to bound memory use.
        for start in range(0, n, N_MAX):
            m = min(N_MAX, n - start)
            y = torch.full((m,), class_idx, dtype=torch.long, device=self.device)
            with torch.no_grad():
                x = sample_ddim(self.model, m, self.seg_len, y, self.alpha_bar, self.args.timesteps,
                                self.args.ddim_steps, self.model.null_class_idx, guidance, self.device)
            parts.append((((x.cpu().numpy() + 1.0) / 2.0).clip(0, 1))[:, 0, :])
        return np.concatenate(parts)

    def default_composites(self, synth, class_idx, seed):
        """Overlay each segment on a nominal baseline at a position drawn from the class statistics."""
        rng = np.random.default_rng(seed)
        stats = self.position_stats[self.class_names[class_idx]]
        base = cu3.generate_nominal_baseline(self.length, len(synth), seed=seed + class_idx,
                                             source=self.class_sources[class_idx])
        out = np.empty((len(synth), self.length), dtype=np.float32)
        for i in range(len(synth)):
            rel = float(np.clip(rng.normal(stats["rel_start_mean"], stats["rel_start_std"]),
                                0.0, 1.0 - self.seg_len / self.length))
            out[i] = cu3.overlay_segment_on_baseline(base[i], synth[i], int(round(rel * self.length)),
                                                     blend=self.args.overlay_blend)
        return out


def metrics(real, synth, seed):
    """Return [Frechet distance, ACF MAD, discriminative score, TSTR MAE] for one comparison, with console output suppressed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = cu.evaluate_synthetic_quality(real, synth, label="x", seed=seed)
    fd = r["frechet_distance"] if r["frechet_distance"] is not None else float("nan")
    return [fd, r["acf_mad"], r["discriminative_score"], r["tstr"]["tstr_mae"]]


def dump(path, obj):
    """Write `obj` to `path` as JSON."""
    with open(path, "w") as f:
        json.dump(obj, f)


def stage_reference(ctx, seeds, out_dir):
    """Store, per class, the TRTR errors on segments and composites and the composite-level real-vs-real floor."""
    res ={"seeds": list(seeds), "classes": {}}
    for ci, cname in enumerate(ctx.class_names):
        real_seg = ctx.segments[ctx.seg_labels == ci]
        real_full = ctx.data[ctx.labels == ci]
        n = min(len(real_seg), N_MAX)
        entry = {"n": int(n), "n_real": int(len(real_seg)), "trtr_seg": [], "trtr_comp": [], "floor_comp": []}
        for seed in seeds:
            # The real subset changes with the seed; segments and full windows are picked with the same indices.
            pick = np.random.default_rng(100 + seed).choice(len(real_seg), n, replace=False)
            sub_seg, sub_full = real_seg[pick], real_full[pick]
            entry["trtr_seg"].append(cu.tstr_score(sub_seg, sub_seg, seed)["trtr_mae"])
            entry["trtr_comp"].append(cu.tstr_score(sub_full, sub_full, seed)["trtr_mae"])
            # Real-vs-real floor: two disjoint halves of the real windows.
            if len(real_full) >= 250:
                half = min(N_MAX, len(real_full) // 2)
                perm = np.random.default_rng(300 + seed).permutation(len(real_full))
                entry["floor_comp"].append(metrics(real_full[perm[:half]], real_full[perm[half:2 * half]], seed))
        res["classes"][cname] = entry
        print(f"[reference] {cname} done", flush=True)
        dump(os.path.join(out_dir, "reference_results.json"), res)


def stage_guidance(ctx, seeds, out_dir):
    """Evaluate every class except Comm_Gaps at each guidance scale, at segment and composite level, with the segment-level floor."""
    res ={"guidances": list(GUIDANCES), "seeds": list(seeds), "classes": {}}
    for cname in [c for c in ctx.class_names if c != "Comm_Gaps"]:
        ci = ctx.class_names.index(cname)
        real_seg = ctx.segments[ctx.seg_labels == ci]
        real_full = ctx.data[ctx.labels == ci]
        n = min(len(real_seg), N_MAX)
        entry = {"n": int(n), "n_real": int(len(real_seg)), "seg": {}, "comp": {}, "floor_seg": []}
        print(f"[guidance] {cname}: {len(real_seg)} real segments, n={n}", flush=True)
        for seed in seeds:
            t0 = time.time()
            pick = np.random.default_rng(100 + seed).choice(len(real_seg), n, replace=False)
            sub_seg, sub_full = real_seg[pick], real_full[pick]
            if len(real_seg) >= 250:
                half = min(N_MAX, len(real_seg) // 2)
                perm = np.random.default_rng(200 + seed).permutation(len(real_seg))
                entry["floor_seg"].append(metrics(real_seg[perm[:half]], real_seg[perm[half:2 * half]], seed))
            for gs in GUIDANCES:
                synth = ctx.generate(ci, n, seed, gs)
                entry["seg"].setdefault(str(gs), []).append(metrics(sub_seg, synth, seed))
                comp = ctx.default_composites(synth, ci, seed)
                entry["comp"].setdefault(str(gs), []).append(metrics(sub_full, comp, seed))
            print(f"[guidance]   seed {seed} done in {time.time() - t0:.0f}s", flush=True)
        res["classes"][cname] = entry
        dump(os.path.join(out_dir, "guidance_results.json"), res)


def stage_commgaps(ctx, seeds, out_dir):
    """Compare default sampling and composition with the class-specific (mode-aware) procedure for Comm_Gaps, including the shares of window types."""
    cname = "Comm_Gaps"
    ci = ctx.class_names.index(cname)
    source = ctx.class_sources[ci]
    real_seg = ctx.segments[ctx.seg_labels == ci]
    real_full = ctx.data[ctx.labels == ci]
    n = N_MAX
    modes = (U.MODE_CONSTANT, U.MODE_STEPWISE, U.MODE_OSCILLATING)
    real_modes = U.segment_modes(real_full)
    res = {"seeds": list(seeds), "n": n, "n_real": int(len(real_seg)),
           "constant_share": float((real_seg.std(axis=1) < U.CONSTANT_TOL).mean()),
           "default_seg": [], "default_comp": [], "aware_seg": [], "aware_comp": [], "floor_seg": [],
           "modes_real": [float((real_modes == m).mean()) for m in modes],
           "modes_aware": [], "modes_default": [], "const_default": [], "const_aware": []}
    for seed in seeds:
        t0 = time.time()
        pick = np.random.default_rng(100 + seed).choice(len(real_seg), n, replace=False)
        sub_seg, sub_full = real_seg[pick], real_full[pick]
        perm = np.random.default_rng(200 + seed).permutation(len(real_seg))
        res["floor_seg"].append(metrics(real_seg[perm[:n]], real_seg[perm[n:2 * n]], seed))

        synth = ctx.generate(ci, n, seed, 2.0)
        res["const_default"].append(float((synth.std(axis=1) < U.CONSTANT_TOL).mean()))
        res["default_seg"].append(metrics(sub_seg, synth, seed))
        default_comp = ctx.default_composites(synth, ci, seed)
        res["default_comp"].append(metrics(sub_full, default_comp, seed))
        m = U.segment_modes(default_comp)
        res["modes_default"].append([float((m == k).mean()) for k in modes])

        # Class-specific procedure: oversample at guidance 1.0, resample so the
        # share of constant segments matches the real one, snap the constant
        # segments to exact constants, then compose each segment according to its mode.
        rng = np.random.default_rng(seed)
        drawn = ctx.generate(ci, 3 * n, seed, 1.0)
        aware = U.snap_constant_segments(U.match_constant_fraction(drawn, n, res["constant_share"], rng))
        res["const_aware"].append(float((aware.std(axis=1) < U.CONSTANT_TOL).mean()))
        comps = U.mode_aware_composites(aware, real_full, cname, source, seed + ci, rng,
                                        ctx.args.overlay_blend)
        res["aware_seg"].append(metrics(sub_seg, aware, seed))
        res["aware_comp"].append(metrics(sub_full, comps, seed))
        m = U.segment_modes(comps)
        res["modes_aware"].append([float((m == k).mean()) for k in modes])
        print(f"[commgaps] seed {seed} done in {time.time() - t0:.0f}s", flush=True)
        dump(os.path.join(out_dir, "commgaps_results.json"), res)


def main():
    """Parse the options (training options plus checkpoint, stage and number of seeds), build the context and run the requested stages."""
    parser = U.build_arg_parser()
    parser.add_argument("--ckpt", type=str, default=os.path.join(_DIFF_DIR, "ConditionalDiffusionUNet_Unified.pth"),
                        help="Checkpoint to evaluate.")
    parser.add_argument("--stage", choices=["reference", "guidance", "commgaps", "all"], default="all",
                        help="Evaluation stage to run.")
    parser.add_argument("--n-seeds", type=int, default=6, help="Number of seeds (0 .. n-1).")
    args = parser.parse_args()

    device = cu.get_device(args.cpu)
    out_dir = cu.resolve_out_dir(args, __file__)
    seeds = tuple(range(args.n_seeds))
    print(f"Using device: {device}")

    ctx = Context(args, device)
    stages = {"reference": stage_reference, "guidance": stage_guidance, "commgaps": stage_commgaps}
    for name in (stages if args.stage == "all" else [args.stage]):
        stages[name](ctx, seeds, out_dir)
    print("Finished. Checkpoint left untouched.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"\n[EvaluateFinalModel] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)
