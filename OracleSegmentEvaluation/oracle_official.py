"""
Oracle for the official composition of the final pipeline (CPU only, no generator).

The sampler is replaced by real segments, i.e. the 250-sample resamplings that
the model is trained on, and the segments are composed into 10,000-sample
windows exactly as the official pipeline composes generated ones: default
composition (overlay on a nominal baseline at a start position drawn from the
class statistics) for every class, mode-aware composition for Comm_Gaps. The
composites are compared with real windows through the metrics of the main
evaluation. A generator that matched the training distribution perfectly could
not do better than this oracle, so the gap between the oracle and the real
windows bounds what any improvement of the generator can achieve under the
current segment extraction and composition.

Settings follow the matched-background evaluation: n = min(N, 400) composites
against n real windows, six seeds, segments drawn from windows outside the
reference subset whenever the class is large enough. Results are written to
oracle_official_results.json after every class; classes already present are
skipped. The checkpoint is read only for the segment length, the class order
and the position statistics, and is never modified.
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
# Class composed with the mode-aware rule in the official pipeline.
MODE_AWARE = {"Comm_Gaps"}

args = U.build_arg_parser().parse_args([])
data, labels, class_names, class_sources = U.load_unified_pool(
    args.common_length, args.seed, args.dataset_root, esa_max_windows=2500)
ck = torch.load(os.path.join(DIFF, "ConditionalDiffusionUNet_Unified.pth"), map_location="cpu", weights_only=False)
if ck["class_names"] != class_names:
    raise RuntimeError("Class order mismatch between checkpoint and freshly loaded data.")
seg_len = ck["seg_len"]
position_stats = ck["position_stats"]
segments, seg_labels, _, _ = cu3.extract_anomaly_segments(data, labels, class_names, seg_len=seg_len)
L = data.shape[1]


def default_compose(synth, ci, cname, source, seed):
    """Default composition: overlay each segment on a nominal baseline at a start position drawn from the class position statistics."""
    rng = np.random.default_rng(seed)
    stats = position_stats[cname]
    base = cu3.generate_nominal_baseline(L, len(synth), seed=seed + ci, source=source)
    out = np.empty((len(synth), L), dtype=np.float32)
    for i in range(len(synth)):
        # The relative start is clipped so that the segment fits inside the window.
        rs = float(np.clip(rng.normal(stats["rel_start_mean"], stats["rel_start_std"]), 0.0, 1.0 - seg_len / L))
        out[i] = cu3.overlay_segment_on_baseline(base[i], synth[i], int(round(rs * L)), blend=args.overlay_blend)
    return out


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
res_path = os.path.join(OUT, "oracle_official_results.json")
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
    composition = "mode-aware" if cname in MODE_AWARE else "default"
    entry = {"n": int(n), "n_real": int(n_real), "composition": composition, "rows": []}
    print(f"== {cname} [{source}]: n={n} n_real={n_real} composition={composition}", flush=True)
    for seed in SEEDS:
        t0 = time.time()
        pick = np.random.default_rng(100 + seed).choice(n_real, n, replace=False)
        sub_full = real_full[pick]
        rng = np.random.default_rng(seed)
        # Segment sources: windows outside the reference subset whenever the class is large enough.
        rest = np.setdiff1d(np.arange(n_real), pick)
        src = rng.choice(rest, n, replace=False) if len(rest) >= n else rng.choice(n_real, n, replace=False)
        seg = real_seg[src]
        if cname in MODE_AWARE:
            comp = U.mode_aware_composites(U.snap_constant_segments(seg), real_full, cname, source, seed + ci, rng, args.overlay_blend)
        else:
            comp = default_compose(seg, ci, cname, source, seed)
        entry["rows"].append(metrics(sub_full, comp, seed))
        print(f"   seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    res["classes"][cname] = entry
    dump(res_path, res)
    m = np.array(entry["rows"], dtype=float)
    print(f"   oracle: Frechet {np.nanmean(m[:, 0]):.4g}  ACF {m[:, 1].mean():.4f}  Disc {m[:, 2].mean():.3f}  TSTR {m[:, 3].mean():.4f}", flush=True)

print("Finished. Checkpoint and official outputs left untouched.")
