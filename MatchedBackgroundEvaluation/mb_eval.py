"""
Six-seed evaluation of the matched-background composition against the
compositions of the final pipeline, at the adopted per-class guidance scales.

Variants (composite level, n = min(N, 400) synthetic against n real windows):
  V0  default composition (nominal baseline, position from the class statistics)
  V1  mode-aware composition (zero background for constant/stepwise segments)
  V2  matched background: each segment is paired with a real window of the same
      type and takes its interval and its outside-interval level and spread
  V5  V2 plus sample-level Gaussian noise at the spread of the real first differences
  V4  literal real background (diagnostic only: the real window itself is reused)

For each class and seed the script generates a pool of synthetic segments
(cached on disk), builds the five composites from the same segments, and
stores four composite-level metrics (Frechet distance, ACF MAD, discriminative
score, TSTR MAE), the composite mode shares and the mean window features in
matched_background_results.json. Classes already present in that file are
skipped, so an interrupted run resumes where it stopped. Statistics are
produced by mb_analyze.py and the comparison figure by mb_figure.py.

The checkpoint and the official outputs are never modified.
"""
import contextlib
import io
import json
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
DIFF = os.path.join(_ROOT, "Scripts", "Diffusion")
OUT = _HERE
sys.path.insert(0, DIFF)
sys.path.insert(0, os.path.join(_ROOT, "Scripts", "Utils"))
import common_utils as cu
import common_utils_V3 as cu3
import ConditionalDiffusionUNet_Unified as U
from ConditionalDiffusionUNet_ProofOfConcept import ConditionalUNet1D, sample_ddim

# Evaluation settings: six seeds, at most 400 composites per class and seed,
# and the per-class guidance scales adopted in the final pipeline.
SEEDS = tuple(range(6))
N_MAX = 400
GUIDANCE = {"Bias": 2.0, "Drifting": 1.0, "Erratic_Behavior": 1.5, "Spikes": 1.5,
            "Anomalies": 1.0, "Rare_Events": 2.0, "Comm_Gaps": 1.0}
VARIANTS = ("V0", "V1", "V2", "V5", "V4")

# Default options of the training script, so that the sampler settings and
# the noise schedule match those of the trained checkpoint.
args = U.build_arg_parser().parse_args([])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T = args.timesteps
beta = torch.linspace(0.0001, 0.02, T, device=device)
alpha_bar = torch.cumprod(1.0 - beta, dim=0)

# Unified real pool (ESA classes capped at 2500 windows, as at training time),
# checked against the class order stored in the checkpoint.
data, labels, class_names, class_sources = U.load_unified_pool(
    args.common_length, args.seed, args.dataset_root, esa_max_windows=2500)
ck = torch.load(os.path.join(DIFF, "ConditionalDiffusionUNet_Unified.pth"), map_location=device, weights_only=False)
if ck["class_names"] != class_names:
    raise RuntimeError("Class order mismatch between checkpoint and freshly loaded data.")
seg_len = ck["seg_len"]
position_stats = ck["position_stats"]
# Real segments extracted with the same detectors as in training; L is the window length.
segments, seg_labels, _, _ = cu3.extract_anomaly_segments(data, labels, class_names, seg_len=seg_len)
L = data.shape[1]
model = ConditionalUNet1D(num_classes=len(class_names), base_ch=ck["base_ch"]).to(device)
model.load_state_dict(ck["state_dict"])
model.eval()


def gen(ci, n, seed, gs):
    """Sample n synthetic segments of class index ci with classifier-free guidance scale gs, in chunks of N_MAX, rescaled to the [0, 1] data range."""
    torch.manual_seed(seed)
    parts = []
    for start in range(0, n, N_MAX):
        m = min(N_MAX, n - start)
        y = torch.full((m,), ci, dtype=torch.long, device=device)
        with torch.no_grad():
            x = sample_ddim(model, m, seg_len, y, alpha_bar, T, args.ddim_steps, model.null_class_idx, gs, device)
        parts.append((((x.cpu().numpy() + 1.0) / 2.0).clip(0, 1))[:, 0, :])
    return np.concatenate(parts)


def default_compose(synth, ci, cname, source, seed):
    """V0: overlay each synthetic segment on a nominal baseline at a start position drawn from the class position statistics."""
    rng = np.random.default_rng(seed)
    stats = position_stats[cname]
    base = cu3.generate_nominal_baseline(L, len(synth), seed=seed + ci, source=source)
    out = np.empty((len(synth), L), dtype=np.float32)
    for i in range(len(synth)):
        # The relative start is clipped so that the segment fits inside the window.
        rs = float(np.clip(rng.normal(stats["rel_start_mean"], stats["rel_start_std"]), 0.0, 1.0 - seg_len / L))
        out[i] = cu3.overlay_segment_on_baseline(base[i], synth[i], int(round(rs * L)), blend=args.overlay_blend)
    return out


def window_geometry(real_windows, class_name):
    """Per real window: anomaly interval, segment mode bucket, whether an outside-interval part exists, and the level, standard deviation and high-frequency spread (std of first differences / sqrt(2)) of that outside part."""
    intervals = np.array([cu3.detect_anomaly_segment(w, class_name) for w in real_windows]).astype(int)
    # Mode bucket of the segment extracted from each real window on its own.
    real_buckets = np.array([
        U._mode_buckets(cu3.extract_anomaly_segments(w[None, :], np.zeros(1, dtype=int), [class_name], seg_len=seg_len)[0])[0]
        for w in real_windows])
    has_out = np.zeros(len(real_windows), dtype=bool)
    level = np.zeros(len(real_windows))
    amp = np.zeros(len(real_windows))
    hf = np.zeros(len(real_windows))
    for j, w in enumerate(real_windows):
        lo, hi = intervals[j]
        # Differences are taken inside each outside part separately, so the jump across the interval does not contribute.
        parts = [p for p in (w[:lo], w[hi + 1:]) if len(p) > 2]
        outside = np.concatenate([w[:lo], w[hi + 1:]])
        if len(outside) > 100:
            has_out[j], level[j], amp[j] = True, outside.mean(), outside.std()
            hf[j] = np.concatenate([np.diff(p) for p in parts]).std() / np.sqrt(2.0)
    return intervals, real_buckets, has_out, level, amp, hf


def matched_compose(segments_in, real_windows, source, seed, rng, geometry, variant):
    """Compose windows for variants V2, V5 and V4: each synthetic segment is paired with a real window of the same mode bucket, stretched to that window's interval and placed there over a background built from the real window's statistics (V2), with added noise (V5) or the real window itself (V4); the result is normalized like the real windows."""
    intervals, real_buckets, has_out, level, amp, hf = geometry
    modes = U.segment_modes(segments_in)
    buckets = U._mode_buckets(segments_in)
    nominal = cu3.generate_nominal_baseline(L, len(segments_in), seed=seed, source=source)
    noise_rng = np.random.default_rng(seed + 7)
    out = np.empty((len(segments_in), L), dtype=np.float32)
    for i, segment in enumerate(segments_in):
        # Real window of the same type (any window if the bucket is empty) providing interval and background statistics.
        cand = np.where(real_buckets == buckets[i])[0]
        if len(cand) == 0:
            cand = np.arange(len(real_windows))
        j = rng.choice(cand)
        lo, hi = intervals[j]
        dur = int(hi - lo + 1)
        if variant == "V4":
            baseline = real_windows[j].astype(np.float32).copy() if has_out[j] else np.zeros(L, dtype=np.float32)
            segment = U.stretch_segment(segment, dur, nearest=modes[i] != U.MODE_OSCILLATING)
        else:
            if has_out[j]:
                if amp[j] < 1e-3:
                    # Practically constant outside part: flat background at the real level.
                    baseline = np.full(L, level[j], dtype=np.float32)
                else:
                    # Nominal baseline standardized, then rescaled to the real outside-interval level and spread.
                    b = nominal[i]
                    z = (b - b.mean()) / max(float(b.std()), 1e-6)
                    baseline = level[j] + amp[j] * z
                    if variant == "V5":
                        baseline = baseline + noise_rng.normal(0.0, hf[j], L)
                    baseline = np.clip(baseline, 0.0, 1.0).astype(np.float32)
            else:
                # No usable outside part (the interval covers the window): same background rule as the mode-aware composition.
                baseline = nominal[i] if modes[i] == U.MODE_OSCILLATING else np.zeros(L, dtype=np.float32)
            # Constant and stepwise segments are stretched by nearest-neighbor to keep their levels exact.
            if modes[i] != U.MODE_OSCILLATING:
                segment = U.stretch_segment(segment, dur, nearest=True)
        out[i] = cu3.overlay_segment_on_baseline(baseline, segment, int(lo), blend=args.overlay_blend)
    return U.match_window_normalization(out, real_windows, rng)


def metrics(real, synth, seed):
    """Return [Frechet distance, ACF MAD, discriminative score, TSTR MAE] for a synthetic set against a real set, silencing the console output of the evaluation routine."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = cu.evaluate_synthetic_quality(real, synth, label="x", seed=seed)
    fd = r["frechet_distance"] if r["frechet_distance"] is not None else float("nan")
    return [fd, r["acf_mad"], r["discriminative_score"], r["tstr"]["tstr_mae"]]


def shares(x):
    """Fractions of constant, stepwise and oscillating windows in x, in that order."""
    return (np.bincount(U.segment_modes(x, plateau_tol=1e-3), minlength=3) / len(x)).tolist()


def dump(path, obj):
    """Write obj to path as JSON."""
    with open(path, "w") as f:
        json.dump(obj, f)


os.makedirs(OUT, exist_ok=True)
pool_dir = os.path.join(OUT, "pools")
os.makedirs(pool_dir, exist_ok=True)
# Existing results are loaded so that completed classes can be skipped on a restart.
res_path = os.path.join(OUT, "matched_background_results.json")
res = json.load(open(res_path)) if os.path.exists(res_path) else {"seeds": list(SEEDS), "guidance": GUIDANCE, "classes": {}}

for cname in class_names:
    if cname in res["classes"]:
        print(f"== {cname}: already done, skipped", flush=True)
        continue
    ci = class_names.index(cname)
    source = class_sources[ci]
    gs = GUIDANCE[cname]
    real_seg = segments[seg_labels == ci]
    real_full = data[labels == ci]
    n = min(len(real_seg), N_MAX)
    # Share of constant real segments, used to resample the synthetic pool to the same proportion.
    share = float((real_seg.std(axis=1) < U.CONSTANT_TOL).mean())
    geometry = window_geometry(real_full, cname)
    entry = {"n": int(n), "n_real": int(len(real_seg)), "guidance": gs, "constant_share": share,
             "modes_real": shares(real_full), "rows": {v: [] for v in VARIANTS},
             "modes": {v: [] for v in VARIANTS}, "feats": {v: [] for v in VARIANTS}, "feats_real": []}
    print(f"== {cname} [{source}]: n={n} gs={gs} const share={share:.3f}", flush=True)
    for seed in SEEDS:
        t0 = time.time()
        # Pool of three times the needed segments, cached on disk, so that the
        # constant-share resampling has enough candidates.
        path = os.path.join(pool_dir, f"pool_{cname}_{seed}.npy")
        if os.path.exists(path):
            pool = np.load(path)
        else:
            pool = gen(ci, 3 * n, seed, gs)
            np.save(path, pool)
        # V0 uses plain segments; with fewer than N_MAX real segments a fresh batch is drawn.
        synth0 = pool[:n] if n == N_MAX else gen(ci, n, seed, gs)
        # Real reference subset of the same size, drawn without replacement.
        pick = np.random.default_rng(100 + seed).choice(len(real_seg), n, replace=False)
        sub_full = real_full[pick]
        entry["feats_real"].append(cu.extract_features(sub_full).mean(axis=0).tolist())
        comps = {"V0": default_compose(synth0, ci, cname, source, seed)}
        # V1, V2, V5 and V4 start from the same mode-matched, snapped segments;
        # each variant restarts the generator from the seed, so all draw the same segments.
        rng = np.random.default_rng(seed)
        seg_ma = U.snap_constant_segments(U.match_constant_fraction(pool, n, share, rng))
        comps["V1"] = U.mode_aware_composites(seg_ma, real_full, cname, source, seed + ci, rng, args.overlay_blend)
        for v in ("V2", "V5", "V4"):
            rng = np.random.default_rng(seed)
            seg_ma = U.snap_constant_segments(U.match_constant_fraction(pool, n, share, rng))
            comps[v] = matched_compose(seg_ma, real_full, source, seed + ci, rng, geometry, v)
        # Metrics, composite mode shares and mean features, per variant and seed.
        for v in VARIANTS:
            entry["rows"][v].append(metrics(sub_full, comps[v], seed))
            entry["modes"][v].append(shares(comps[v]))
            entry["feats"][v].append(cu.extract_features(comps[v]).mean(axis=0).tolist())
        print(f"   seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    # Results are written after every class, so progress survives an interruption.
    res["classes"][cname] = entry
    dump(res_path, res)

print("Finished. Checkpoint and official outputs left untouched.")
