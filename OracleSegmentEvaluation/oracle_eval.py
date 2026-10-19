"""
Oracle diagnostic for the fixed-length segment representation of the final
pipeline (CPU only, no generator involved).

The generator is replaced by the real segments themselves, i.e. the 250-sample
resamplings that the model is trained on. If a window composed from such a
"perfect generator" is still told apart from the real windows by the
discriminative score, the loss lies in the representation (one interval per
window, point-sampled to a fixed length, min-max scaled) and not in the quality
of the sampler; if the score falls close to the real-versus-real floor, the
remaining gap is attributable to the generator.

Variants (composite level, n = min(N, 400) composites against n real windows,
same metrics and protocol as the matched-background evaluation):
  REF  floor: two disjoint random subsets of the real windows of the class
  O1   self: each real window gets its own interval replaced by its own real
       segment stretched back to the interval length (pure representation
       loss, no window-level normalization)
  O2   literal real background: real segments from windows outside the
       reference subset, each paired with a real window of the same mode
       bucket (interval and background), stretched over the paired interval
       (nearest neighbour for constant and stepwise segments, linear for
       oscillating ones) and normalized at window level
  O3   matched background: as O2, background rebuilt from the level and the
       spread of the paired window outside its interval
  O5   as O3 plus sample-level noise at the spread of the real first differences

Results are written to oracle_results.json after every class; classes already
present are skipped, so an interrupted run resumes where it stopped. The
checkpoint and all official outputs are never read for anything but the
segment length and the class order, and never modified.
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

SEEDS = tuple(range(6))
N_MAX = 400
VARIANTS = ("REF", "O1", "O2", "O3", "O5")

# Default options of the training script, so that the overlay blend and the
# real pool match those of the trained checkpoint.
args = U.build_arg_parser().parse_args([])
data, labels, class_names, class_sources = U.load_unified_pool(
    args.common_length, args.seed, args.dataset_root, esa_max_windows=2500)
ck = torch.load(os.path.join(DIFF, "ConditionalDiffusionUNet_Unified.pth"), map_location="cpu", weights_only=False)
if ck["class_names"] != class_names:
    raise RuntimeError("Class order mismatch between checkpoint and freshly loaded data.")
seg_len = ck["seg_len"]
segments, seg_labels, _, _ = cu3.extract_anomaly_segments(data, labels, class_names, seg_len=seg_len)
L = data.shape[1]


def window_geometry(real_windows, real_seg, class_name):
    """Per real window: anomaly interval, mode bucket of its own segment, whether an outside-interval part exists, and the level, standard deviation and high-frequency spread (std of first differences / sqrt(2)) of that outside part."""
    intervals = np.array([cu3.detect_anomaly_segment(w, class_name) for w in real_windows]).astype(int)
    # The segments are already the resampled intervals, so their buckets are those of the windows.
    real_buckets = U._mode_buckets(real_seg)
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


def self_compose(real_windows, real_seg, intervals, idx):
    """O1: each selected real window with its interval replaced by its own segment, stretched back to the interval length."""
    out = np.empty((len(idx), L), dtype=np.float32)
    modes = U.segment_modes(real_seg[idx])
    for k, j in enumerate(idx):
        lo, hi = intervals[j]
        stretched = U.stretch_segment(real_seg[j], int(hi - lo + 1), nearest=modes[k] != U.MODE_OSCILLATING)
        out[k] = cu3.overlay_segment_on_baseline(real_windows[j].astype(np.float32), stretched, int(lo), blend=args.overlay_blend)
    return out


def matched_compose(segments_in, real_windows, source, seed, rng, geometry, variant):
    """Compose windows for O2, O3 and O5: each real segment is paired with a real window of the same mode bucket, stretched to that window's interval and placed there over the real window itself (O2), over a background rebuilt from its outside-interval statistics (O3) or the same background with added noise (O5); the result is normalized like the real windows."""
    intervals, real_buckets, has_out, level, amp, hf = geometry
    modes = U.segment_modes(segments_in)
    buckets = U._mode_buckets(segments_in)
    nominal = cu3.generate_nominal_baseline(L, len(segments_in), seed=seed, source=source)
    noise_rng = np.random.default_rng(seed + 7)
    out = np.empty((len(segments_in), L), dtype=np.float32)
    for i, segment in enumerate(segments_in):
        # Real window of the same type (any window if the bucket is empty) providing interval and background.
        cand = np.where(real_buckets == buckets[i])[0]
        if len(cand) == 0:
            cand = np.arange(len(real_windows))
        j = rng.choice(cand)
        lo, hi = intervals[j]
        dur = int(hi - lo + 1)
        if variant == "O2":
            baseline = real_windows[j].astype(np.float32).copy() if has_out[j] else np.zeros(L, dtype=np.float32)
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
                    if variant == "O5":
                        baseline = baseline + noise_rng.normal(0.0, hf[j], L)
                    baseline = np.clip(baseline, 0.0, 1.0).astype(np.float32)
            else:
                # No usable outside part (the interval covers the window): zero background unless the segment oscillates.
                baseline = nominal[i] if modes[i] == U.MODE_OSCILLATING else np.zeros(L, dtype=np.float32)
        # Constant and stepwise segments are stretched by nearest neighbor to keep their levels exact.
        segment = U.stretch_segment(segment, dur, nearest=modes[i] != U.MODE_OSCILLATING)
        out[i] = cu3.overlay_segment_on_baseline(baseline, segment, int(lo), blend=args.overlay_blend)
    return U.match_window_normalization(out, real_windows, rng)


def metrics(real, synth, seed):
    """Return [Frechet distance, ACF MAD, discriminative score, TSTR MAE] for a synthetic set against a real set, silencing the console output of the evaluation routine."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = cu.evaluate_synthetic_quality(real, synth, label="x", seed=seed)
    fd = r["frechet_distance"] if r["frechet_distance"] is not None else float("nan")
    return [fd, r["acf_mad"], r["discriminative_score"], r["tstr"]["tstr_mae"]]


def dump(path, obj):
    """Write obj to path as JSON."""
    with open(path, "w") as f:
        json.dump(obj, f)


os.makedirs(OUT, exist_ok=True)
res_path = os.path.join(OUT, "oracle_results.json")
res = json.load(open(res_path)) if os.path.exists(res_path) else {"seeds": list(SEEDS), "classes": {}}

for cname in class_names:
    if cname in res["classes"]:
        print(f"== {cname}: already done, skipped", flush=True)
        continue
    ci = class_names.index(cname)
    source = class_sources[ci]
    real_seg = segments[seg_labels == ci]
    real_full = data[labels == ci]
    n_real = len(real_seg)
    n = min(n_real, N_MAX)
    # Size of the two disjoint subsets of the floor variant.
    n_ref = min(n, n_real // 2)
    geometry = window_geometry(real_full, real_seg, cname)
    intervals = geometry[0]
    entry = {"n": int(n), "n_real": int(n_real), "n_ref": int(n_ref),
             "interval_frac_median": float(np.median((intervals[:, 1] - intervals[:, 0] + 1) / L)),
             "rows": {v: [] for v in VARIANTS}}
    print(f"== {cname} [{source}]: n={n} n_real={n_real} n_ref={n_ref}", flush=True)
    for seed in SEEDS:
        t0 = time.time()
        # Real reference subset, drawn as in the matched-background evaluation.
        pick = np.random.default_rng(100 + seed).choice(n_real, n, replace=False)
        sub_full = real_full[pick]
        rng = np.random.default_rng(seed)
        # Segment sources for O2, O3 and O5 are windows outside the reference subset
        # whenever the class is large enough; otherwise they are drawn from the whole class.
        rest = np.setdiff1d(np.arange(n_real), pick)
        src = rng.choice(rest, n, replace=False) if len(rest) >= n else rng.choice(n_real, n, replace=False)
        perm = np.random.default_rng(200 + seed).permutation(n_real)
        comps = {"O1": self_compose(real_full, real_seg, intervals, pick)}
        for v in ("O2", "O3", "O5"):
            rng = np.random.default_rng(seed)
            comps[v] = matched_compose(real_seg[src], real_full, source, seed + ci, rng, geometry, v)
        # Floor: real versus real on two disjoint subsets.
        entry["rows"]["REF"].append(metrics(real_full[perm[:n_ref]], real_full[perm[n_ref:2 * n_ref]], seed))
        for v in ("O1", "O2", "O3", "O5"):
            entry["rows"][v].append(metrics(sub_full, comps[v], seed))
        print(f"   seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    res["classes"][cname] = entry
    dump(res_path, res)
    for v in VARIANTS:
        m = np.array(entry["rows"][v], dtype=float)
        print(f"   {v}: Frechet {np.nanmean(m[:, 0]):.4g}  ACF {m[:, 1].mean():.4f}  Disc {m[:, 2].mean():.3f}  TSTR {m[:, 3].mean():.4f}", flush=True)

print("Finished. Checkpoint and official outputs left untouched.")
