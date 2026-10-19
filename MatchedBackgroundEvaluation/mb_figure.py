"""
Visual comparison of the composite constructions for the two ESA classes with a
large composite-level gap: real windows against the default composition (V0),
the mode-aware composition (V1), the matched background (V2) and the literal
real background (V4). Seed 0, the first five composites of the evaluated set
(no selection). Runs on the CPU from the cached segment pools; nothing official
is read for writing and nothing is modified.
"""
import json
import os
import sys

# The GPU is hidden before the evaluation module is imported, so the whole
# script runs on the CPU and does not compete with a training job.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Importing the module loads the real pool and the checkpoint; its per-class
# loop is skipped because every class is already present in the results file.
import mb_eval as M

OUT = M.OUT
SEED = 0
CLASSES = ("Anomalies", "Rare_Events")
ROWS = (("Real", "Real windows"),
        ("V0", "Default composition (V0)"),
        ("V1", "Mode-aware composition (V1)"),
        ("V2", "Matched background (V2)"),
        ("V4", "Literal real background (V4, diagnostic)"))
res = json.load(open(os.path.join(OUT, "matched_background_results.json")))

fig, axes = plt.subplots(len(ROWS), len(CLASSES), figsize=(16, 12), sharex=True, sharey=True)
for col, cname in enumerate(CLASSES):
    ci = M.class_names.index(cname)
    source = M.class_sources[ci]
    real_seg = M.segments[M.seg_labels == ci]
    real_full = M.data[M.labels == ci]
    n = min(len(real_seg), M.N_MAX)
    share = float((real_seg.std(axis=1) < M.U.CONSTANT_TOL).mean())
    geometry = M.window_geometry(real_full, cname)
    pool = np.load(os.path.join(OUT, "pools", f"pool_{cname}_{SEED}.npy"))
    pick = np.random.default_rng(100 + SEED).choice(len(real_seg), n, replace=False)
    sub_full = real_full[pick]
    # V0 reuses the first n cached segments; the evaluation drew a fresh batch for classes with n < 400.
    comps = {"Real": sub_full, "V0": M.default_compose(pool[:n], ci, cname, source, SEED)}
    # V1, V2 and V4 are rebuilt with the same sequence of random draws as in
    # the evaluation, so that they use the same mode-matched, snapped segments.
    rng = np.random.default_rng(SEED)
    seg_ma = M.U.snap_constant_segments(M.U.match_constant_fraction(pool, n, share, rng))
    comps["V1"] = M.U.mode_aware_composites(seg_ma, real_full, cname, source, SEED + ci, rng, M.args.overlay_blend)
    for v in ("V2", "V4"):
        rng = np.random.default_rng(SEED)
        seg_ma = M.U.snap_constant_segments(M.U.match_constant_fraction(pool, n, share, rng))
        comps[v] = M.matched_compose(seg_ma, real_full, source, SEED + ci, rng, geometry, v)
    # Consistency check: the metrics recomputed on the rebuilt V2 composites
    # must match the stored ones for the same seed.
    stored = np.array(res["classes"][cname]["rows"]["V2"][SEED])
    again = np.array(M.metrics(sub_full, comps["V2"], SEED))
    print(cname, "V2 seed 0 stored", np.round(stored, 5).tolist(), "recomputed", np.round(again, 5).tolist())
    # One panel per construction, with the first five composites overlaid (no selection).
    for row, (key, title) in enumerate(ROWS):
        ax = axes[row, col]
        for k in range(5):
            ax.plot(comps[key][k], lw=0.6)
        ax.set_title(f"{cname.replace('_', ' ')} - {title}", fontsize=10)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
fig.tight_layout()
path = os.path.join(OUT, "composites_real_V0_V1_V2_V4.png")
fig.savefig(path, dpi=110)
print("saved", path)
