"""
Held-out control of the in-interval noise evaluation (CPU only, no sampling).

eval_interval_noise.py pairs every generated segment with a real window drawn
from the whole class, so the paired window can also belong to the reference
subset the composites are compared with. The in-interval noise is calibrated on
the first differences of that paired window, which makes a small information
leak possible. This script repeats the same two variants with the pairing
restricted to the real windows outside the reference subset:
  V7h  stretched matched composition with background noise (control)
  V6h  V7h plus Gaussian noise inside the interval, whose spread is the part of
       the first-difference spread of the paired real interval that the
       stretched generated segment does not explain

V6h and V7h use the same segments, pairing and background draws, so they differ
only by the in-interval noise. Settings: n = min(N, 400) composites against n
real windows, six seeds, ESA classes. Results are written to
interval_noise_heldout_results.json after every class; classes already present
are skipped. The checkpoint and the cached pools are only read.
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
MB = os.path.join(_ROOT, "MatchedBackgroundEvaluation")
OUT = _HERE
sys.path.insert(0, DIFF)
sys.path.insert(0, os.path.join(_ROOT, "Scripts", "Utils"))
import common_utils as cu
import common_utils_V3 as cu3
import ConditionalDiffusionUNet_Unified as U

SEEDS = tuple(range(6))
N_MAX = 400
CLASSES = ("Anomalies", "Rare_Events", "Comm_Gaps")

args = U.build_arg_parser().parse_args([])
data, labels, class_names, class_sources = U.load_unified_pool(
    args.common_length, args.seed, args.dataset_root, esa_max_windows=2500)
ck = torch.load(os.path.join(DIFF, "ConditionalDiffusionUNet_Unified.pth"), map_location="cpu", weights_only=False)
if ck["class_names"] != class_names:
    raise RuntimeError("Class order mismatch between checkpoint and freshly loaded data.")
seg_len = ck["seg_len"]
segments, seg_labels, _, _ = cu3.extract_anomaly_segments(data, labels, class_names, seg_len=seg_len)
L = data.shape[1]


def window_geometry(real_windows, class_name):
    """Per real window: anomaly interval, segment mode bucket, whether an outside-interval part exists, and the level, standard deviation and high-frequency spread (std of first differences / sqrt(2)) of that outside part."""
    intervals = np.array([cu3.detect_anomaly_segment(w, class_name) for w in real_windows]).astype(int)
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


def compose(segments_in, real_windows, allowed, source, seed, rng, geometry, interval_noise):
    """Stretched matched composition with background noise, pairing restricted to the real windows flagged in `allowed`; with `interval_noise` Gaussian noise calibrated on the paired real interval and the stretched segment is added inside the interval."""
    intervals, real_buckets, has_out, level, amp, hf = geometry
    modes = U.segment_modes(segments_in)
    buckets = U._mode_buckets(segments_in)
    nominal = cu3.generate_nominal_baseline(L, len(segments_in), seed=seed, source=source)
    noise_rng = np.random.default_rng(seed + 7)
    interval_rng = np.random.default_rng(seed + 13)
    out = np.empty((len(segments_in), L), dtype=np.float32)
    for i, segment in enumerate(segments_in):
        # Real window of the same type among the allowed ones (any allowed window if the bucket is empty).
        cand = np.where((real_buckets == buckets[i]) & allowed)[0]
        if len(cand) == 0:
            cand = np.where(allowed)[0]
        j = rng.choice(cand)
        lo, hi = intervals[j]
        dur = int(hi - lo + 1)
        if has_out[j]:
            if amp[j] < 1e-3:
                # Practically constant outside part: flat background at the real level.
                baseline = np.full(L, level[j], dtype=np.float32)
            else:
                b = nominal[i]
                z = (b - b.mean()) / max(float(b.std()), 1e-6)
                baseline = level[j] + amp[j] * z + noise_rng.normal(0.0, hf[j], L)
                baseline = np.clip(baseline, 0.0, 1.0).astype(np.float32)
        else:
            # No usable outside part: zero background unless the segment oscillates.
            baseline = nominal[i] if modes[i] == U.MODE_OSCILLATING else np.zeros(L, dtype=np.float32)
        stretched = U.stretch_segment(segment, dur, nearest=modes[i] != U.MODE_OSCILLATING)
        if interval_noise and dur > 2:
            # Variance of the real first differences inside the paired interval not explained by the stretched segment, split over two samples.
            resid = np.diff(real_windows[j][lo:hi + 1].astype(np.float64)).var() - np.diff(stretched.astype(np.float64)).var()
            sigma = np.sqrt(max(resid, 0.0) / 2.0)
            stretched = np.clip(stretched + interval_rng.normal(0.0, sigma, dur), 0.0, 1.0).astype(np.float32)
        out[i] = cu3.overlay_segment_on_baseline(baseline, stretched, int(lo), blend=args.overlay_blend)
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
res_path = os.path.join(OUT, "interval_noise_heldout_results.json")
res = json.load(open(res_path)) if os.path.exists(res_path) else {"seeds": list(SEEDS), "classes": {}}

for cname in CLASSES:
    if cname in res["classes"]:
        print(f"== {cname}: already done, skipped", flush=True)
        continue
    ci = class_names.index(cname)
    source = class_sources[ci]
    real_seg = segments[seg_labels == ci]
    real_full = data[labels == ci]
    n = min(len(real_seg), N_MAX)
    share = float((real_seg.std(axis=1) < U.CONSTANT_TOL).mean())
    geometry = window_geometry(real_full, cname)
    entry = {"n": int(n), "rows": {"V7h": [], "V6h": []}}
    print(f"== {cname} [{source}]: n={n}", flush=True)
    for seed in SEEDS:
        t0 = time.time()
        pool = np.load(os.path.join(MB, "pools", f"pool_{cname}_{seed}.npy"))
        pick = np.random.default_rng(100 + seed).choice(len(real_seg), n, replace=False)
        sub_full = real_full[pick]
        # Pairing is restricted to windows outside the reference subset.
        allowed = np.ones(len(real_full), dtype=bool)
        allowed[pick] = False
        for v, noisy in (("V7h", False), ("V6h", True)):
            # Same segment draw and pairing for both variants.
            rng = np.random.default_rng(seed)
            seg_ma = U.snap_constant_segments(U.match_constant_fraction(pool, n, share, rng))
            comp = compose(seg_ma, real_full, allowed, source, seed + ci, rng, geometry, noisy)
            entry["rows"][v].append(metrics(sub_full, comp, seed))
        print(f"   seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    res["classes"][cname] = entry
    dump(res_path, res)
    for v in ("V7h", "V6h"):
        m = np.array(entry["rows"][v], dtype=float)
        print(f"   {v}: Frechet {np.nanmean(m[:, 0]):.4g}  ACF {m[:, 1].mean():.4f}  Disc {m[:, 2].mean():.3f}  TSTR {m[:, 3].mean():.4f}", flush=True)

print("Finished. Checkpoint, cached pools and official outputs left untouched.")
