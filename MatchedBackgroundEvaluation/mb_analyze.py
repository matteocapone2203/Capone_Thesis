"""
Summary statistics for the matched-background evaluation.

Reads matched_background_results.json (written by mb_eval.py) and prints, per
class: a consistency check of the reproduced official compositions against the
stored results of the final-model evaluation, the composite-level metrics
(mean and standard deviation over seeds) for every composition variant, paired
per-seed win/tie/loss counts of the matched background (V2) against the
official composition and against the mode-aware composition (V1), and the mean
window features of the real and synthetic sets. Read-only: no file is written.
"""
import json
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
OUT = _HERE
FINAL = os.path.join(_ROOT, "FinalModelEvaluation")
res = json.load(open(os.path.join(OUT, "matched_background_results.json")))
# Stored results of the final-model evaluation: guidance sweep, Comm_Gaps
# variants and real-vs-real reference floors.
guid = json.load(open(os.path.join(FINAL, "guidance_results.json")))
cg = json.load(open(os.path.join(FINAL, "commgaps_results.json")))
ref = json.load(open(os.path.join(FINAL, "reference_results.json")))
# Order of the columns in every metric row.
metric = ["Frechet", "ACF MAD", "Disc", "TSTR MAE"]


def arr(x):
    """Convert a nested list of metric rows to a float array (undefined values stored as NaN)."""
    return np.array(x, dtype=float)


def ms(a, k):
    """Format the mean and standard deviation of metric column k over the seeds where it is defined; the number of defined seeds is appended when some are missing."""
    v = a[:, k]
    ok = ~np.isnan(v)
    if not ok.any():
        return "   n.d.      "
    return f"{v[ok].mean():6.3f}±{v[ok].std():5.3f}" + ("" if ok.all() else f"({ok.sum()})")


print("Sanity check against the earlier six-seed evaluation (adopted guidance, composite level)")
for c, e in res["classes"].items():
    # The official composition (V1 for Comm_Gaps, V0 for the other classes)
    # must reproduce the stored metrics of the final-model evaluation.
    if c == "Comm_Gaps":
        old = arr(cg["aware_comp"])
        mine = arr(e["rows"]["V1"])
        tag = "V1 vs aware_comp"
    else:
        old = arr(guid["classes"][c]["comp"][str(e["guidance"])])
        mine = arr(e["rows"]["V0"])
        tag = "V0 vs comp@gs"
    # Largest absolute deviation per metric; entries undefined in both sets count as zero.
    d = np.abs(old - mine)
    d = np.where(np.isnan(d), 0, d)
    nanmatch = bool((np.isnan(old) == np.isnan(mine)).all())
    print(f"  {c:18s} {tag:18s} max|d| per metric {np.round(d.max(0), 5).tolist()}  NaN pattern equal: {nanmatch}")

print()
print("Composite level, mean±sd over 6 seeds (in brackets: seeds with Frechet defined)")
for c, e in res["classes"].items():
    print(f"== {c} (n={e['n']}, N={e['n_real']}, gs={e['guidance']}, real window shares c/s/o={np.round(e['modes_real'], 3).tolist()})")
    # Real-vs-real floor (two disjoint real subsets), when it was computed for the class.
    fl = arr(ref["classes"][c]["floor_comp"]) if ref["classes"][c]["floor_comp"] else None
    if fl is not None:
        print(f"   {'REAL vs REAL':8s} " + "  ".join(ms(fl, k) for k in range(4)))
    for v in ("V0", "V1", "V2", "V5", "V4"):
        a = arr(e["rows"][v])
        sh = np.round(np.mean(e["modes"][v], axis=0), 3).tolist()
        print(f"   {v:8s} " + "  ".join(ms(a, k) for k in range(4)) + f"   shares {sh}")

print()
print("Paired per-seed comparison, V2 against the official composition of the class (V1 for Comm_Gaps, V0 otherwise)")
print("wins/ties/losses of V2 (lower is better), mean paired difference (V2 - official) over defined seeds")
for c, e in res["classes"].items():
    base = "V1" if c == "Comm_Gaps" else "V0"
    a, b = arr(e["rows"]["V2"]), arr(e["rows"][base])
    line = []
    for k in range(4):
        # Seeds where both variants are defined; differences within the
        # tolerance count as ties (a much tighter one for the discriminative
        # score, whose values are discrete accuracy deviations).
        ok = ~np.isnan(a[:, k]) & ~np.isnan(b[:, k])
        d = a[ok, k] - b[ok, k]
        tol = 1e-4 if k != 2 else 1e-9
        w, t, l = int((d < -tol).sum()), int((np.abs(d) <= tol).sum()), int((d > tol).sum())
        line.append(f"{metric[k]}: {w}/{t}/{l} d={d.mean():+.4f}" if ok.any() else f"{metric[k]}: n.d.")
    print(f"  {c:18s} (vs {base}) " + " | ".join(line))

print()
print("Paired per-seed comparison, V2 against V1 for every class")
for c, e in res["classes"].items():
    a, b = arr(e["rows"]["V2"]), arr(e["rows"]["V1"])
    line = []
    for k in range(4):
        ok = ~np.isnan(a[:, k]) & ~np.isnan(b[:, k])
        d = a[ok, k] - b[ok, k]
        tol = 1e-4 if k != 2 else 1e-9
        w, t, l = int((d < -tol).sum()), int((np.abs(d) <= tol).sum()), int((d > tol).sum())
        line.append(f"{metric[k]}: {w}/{t}/{l} d={d.mean():+.4f}" if ok.any() else f"{metric[k]}: n.d.")
    print(f"  {c:18s} " + " | ".join(line))

print()
print("Feature means (mean, std, lag1) averaged over seeds: real / V0 / V1 / V2")
for c, e in res["classes"].items():
    # Feature indices 0, 1 and 5 of the window feature vector: mean, standard deviation and lag-1 autocorrelation.
    rf = np.mean(e["feats_real"], axis=0)
    parts = [f"real {[round(float(rf[k]), 3) for k in (0, 1, 5)]}"]
    for v in ("V0", "V1", "V2"):
        f = np.mean(e["feats"][v], axis=0)
        parts.append(f"{v} {[round(float(f[k]), 3) for k in (0, 1, 5)]}")
    print(f"  {c:18s} " + "  ".join(parts))
