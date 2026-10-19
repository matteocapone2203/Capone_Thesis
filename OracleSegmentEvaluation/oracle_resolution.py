"""
Resolution sweep of the segment-representation oracle (CPU only, no generator).

Each real window of an ESA class is rebuilt from its own anomalous interval,
resampled to a fixed length and stretched back to the interval length, over the
window's own real background, for several segment lengths. The composite is
compared with the real windows through the metrics of the main evaluation, so
the loss caused by the representation alone can be read as a function of the
segment length (the model is trained on 250 samples per segment).

Variants at every segment length (n = min(N, 400) composites against the same
n real windows, three seeds):
  P   point sampling of the interval, as in the training data
  PN  point sampling, plus Gaussian noise inside the interval whose spread is
      the part of the first-difference spread of the real interval that the
      stretched segment does not explain
  A   area averaging (mean of each bin) instead of point sampling

All composites go through the same window-level normalization as the final
pipeline. Results are written to oracle_resolution_results.json after every
class; classes already present are skipped. The checkpoint is read only for
the class order and is never modified.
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

SEEDS = (0, 1, 2)
N_MAX = 400
SEG_LENS = (250, 500, 1000, 2000, 5000)
CLASSES = ("Anomalies", "Rare_Events", "Comm_Gaps")
VARIANTS = ("P", "PN", "A")

args = U.build_arg_parser().parse_args([])
data, labels, class_names, class_sources = U.load_unified_pool(
    args.common_length, args.seed, args.dataset_root, esa_max_windows=2500)
ck = torch.load(os.path.join(DIFF, "ConditionalDiffusionUNet_Unified.pth"), map_location="cpu", weights_only=False)
if ck["class_names"] != class_names:
    raise RuntimeError("Class order mismatch between checkpoint and freshly loaded data.")
L = data.shape[1]


def resample_interval(window, lo, hi, length, area):
    """Resample window[lo:hi+1] to `length` samples by point sampling (linear interpolation on a uniform grid) or by averaging the samples of each of `length` consecutive bins."""
    seg = window[lo:hi + 1].astype(np.float64)
    if area and len(seg) > length:
        edges = np.linspace(0, len(seg), length + 1).astype(int)
        return (np.add.reduceat(seg, edges[:-1]) / np.diff(edges)).astype(np.float32)
    xp = np.linspace(0.0, 1.0, len(seg))
    xq = np.linspace(0.0, 1.0, length)
    return np.interp(xq, xp, seg).astype(np.float32)


def rebuild(window, lo, hi, length, area, noise, rng):
    """Rebuild one window from its own interval resampled to `length` samples, optionally adding in-interval Gaussian noise calibrated on the real first differences."""
    dur = int(hi - lo + 1)
    seg = resample_interval(window, lo, hi, length, area)
    mode = U.segment_modes(seg[None, :])[0]
    stretched = U.stretch_segment(seg, dur, nearest=mode != U.MODE_OSCILLATING)
    if noise and dur > 2:
        # Variance of the first differences not explained by the stretched segment, split over two samples.
        resid = np.diff(window[lo:hi + 1].astype(np.float64)).var() - np.diff(stretched.astype(np.float64)).var()
        sigma = np.sqrt(max(resid, 0.0) / 2.0)
        stretched = np.clip(stretched + rng.normal(0.0, sigma, dur), 0.0, 1.0).astype(np.float32)
    return cu3.overlay_segment_on_baseline(window.astype(np.float32), stretched, int(lo), blend=args.overlay_blend)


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
res_path = os.path.join(OUT, "oracle_resolution_results.json")
res = json.load(open(res_path)) if os.path.exists(res_path) else {"seeds": list(SEEDS), "seg_lens": list(SEG_LENS), "classes": {}}

for cname in CLASSES:
    if cname in res["classes"]:
        print(f"== {cname}: already done, skipped", flush=True)
        continue
    ci = class_names.index(cname)
    real_full = data[labels == ci]
    n_real = len(real_full)
    n = min(n_real, N_MAX)
    intervals = np.array([cu3.detect_anomaly_segment(w, cname) for w in real_full]).astype(int)
    entry = {"n": int(n), "n_real": int(n_real), "rows": {str(s): {v: [] for v in VARIANTS} for s in SEG_LENS}}
    print(f"== {cname}: n={n} n_real={n_real}", flush=True)
    for seed in SEEDS:
        t0 = time.time()
        pick = np.random.default_rng(100 + seed).choice(n_real, n, replace=False)
        sub = real_full[pick]
        for length in SEG_LENS:
            for v in VARIANTS:
                rng = np.random.default_rng(seed)
                comp = np.stack([rebuild(real_full[j], *intervals[j], length, v == "A", v == "PN", rng) for j in pick])
                comp = U.match_window_normalization(comp, real_full, np.random.default_rng(seed))
                entry["rows"][str(length)][v].append(metrics(sub, comp, seed))
        print(f"   seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    res["classes"][cname] = entry
    dump(res_path, res)
    for length in SEG_LENS:
        line = "  ".join(f"{v} Disc {np.mean([r[2] for r in entry['rows'][str(length)][v]]):.3f} Fr {np.nanmean([r[0] for r in entry['rows'][str(length)][v]]):.3g}" for v in VARIANTS)
        print(f"   seg_len {length:5d}: {line}", flush=True)

print("Finished. Checkpoint and official outputs left untouched.")
