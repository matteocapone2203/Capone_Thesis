"""
Which part of the acquisition chain gives the generated nominal windows more
quantization levels and isolated extremes than the real ones.

Every fitting channel of split 0 is composed from its own parameters (source = the
channel itself) at the positions of its real fitting nominal windows, with the
composition of background_chain/background_variants.compose (Python emulation of the
chain, nothing in Simulink changes). The reference are the real fitting nominal
windows of the same channels, so the comparison measures the chain alone and the
held-out half is not used.

Variants (switches of background_variants plus two new ones):
  in use               down toggles downward, channel grid, shaping filter (long streams)
  no impulses          impulse counts set to zero
  grid always          the channel grid is applied also to the windows whose fitted
                       step is zero (the grid of the channel exists, the window was
                       judged not quantized)
  no impulses, grid always
  residual noise       the whole residual of the source window replaces calm noise,
                       toggles and impulses (noise = "full only")
  no acquisition chain slow part only (no noise, toggles, impulses or grid)

Per window, after the two normalizations of the real windows: the six forest
features, number of distinct values, samples at the maximum and at the minimum,
single-sample extreme. Per variant: medians and the forest score against the real
windows (|accuracy - 0.5|, 5 repeats).

Outputs (results/): chain_ablation_day<d>.csv (per window), chain_ablation_day<d>_summary.csv,
chain_ablation_day<d>_run.log
Usage: python chain_ablation.py [day]   (day 1, 2 or 3; default 1)
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import background_variants as BV  # noqa: E402

SC = BV.SC
OUT = os.path.join(HERE, "results")
WORKERS = 3
BASE = dict(crossfade=True, texture="owned", impulses=1.0, down_sign=-1.0, grid=True, shaping=True)
VARIANTS = {
    "in use": dict(BASE),
    "no impulses": dict(BASE, impulses=0.0),
    "grid always": dict(BASE, grid_always=True),
    "no impulses, grid always": dict(BASE, impulses=0.0, grid_always=True),
    "residual noise": dict(BASE, noise="full only"),
    "no acquisition chain": dict(BASE, texture="none"),
}
COLS = ["mean", "std", "min", "max", "range", "lag1", "levels", "at_max", "at_min", "single_extreme"]


def texture(z, src, j, rng, share, opt):
    """background_variants.texture with the channel grid also on windows with zero fitted step."""
    if opt.get("grid_always") and src.get("qraw", 0.0) > 0:
        tex = src["tex"][j]
        iq = SC.PARAMS.index("q")
        if float(tex[iq]) <= 0:
            tex = tex.copy()
            tex[iq] = src["qraw"] / src["scale"][j]
            src = {**src, "tex": {j: tex}}
    return _TEXTURE(z, src, j, rng, share, opt)


_TEXTURE = BV.texture


def measures(w):
    """Window in raw units -> the two normalizations of the real windows -> features and level measures."""
    z = ((w - w.min()) / max(float(np.ptp(w)), BV.FLOOR)).astype(np.float16).astype(np.float64)
    z = ((z - z.min()) / max(float(np.ptp(z)), BV.FLOOR)).astype(np.float16).astype(np.float64)
    return measures_norm(z)


def measures_norm(z):
    """Lag-1 autocorrelation and counts of samples at the extreme levels of a normalized window."""
    lag1 = np.corrcoef(z[:-1], z[1:])[0, 1] if z.std() > 1e-8 else 0.0
    at_max = int((z >= z.max() - 1e-3).sum())
    at_min = int((z <= z.min() + 1e-3).sum())
    return np.array([z.mean(), z.std(), z.min(), z.max(), np.ptp(z), np.nan_to_num(lag1),
                     len(np.unique(z)), at_max, at_min, float(at_max == 1 or at_min == 1)])


def init(run):
    """Initialize the composition with the texture and measures of this study."""
    BV.init(run)
    BV.texture = texture
    BV.features_raw = measures


def run_variant(args):
    """Compose the streams of one task with one chain variant."""
    task, opt = args
    return BV.compose(task, opt)


def forest(Fr, Fg, r):
    """Random forest accuracy on the first six window measures."""
    return BV.forest(Fr[:, :6], Fg[:, :6], r)


def main(day, name="chain_ablation"):
    """Compose every chain variant of one day, compare it with real nominal windows and write the tables."""
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, f"{name}_day{day}_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t0 = time.time()
    run = os.path.join(BS, "longrun", f"day_seed{day}.mat")
    ch, starts, events = BV.EP.load()
    allc = np.unique(ch.index.values)
    half = set(np.random.default_rng(BV.SPLIT).choice(allc, len(allc) // 2, replace=False))
    fit = [c for c in allc if c not in half]
    idx = pd.read_csv(os.path.join(BV.OUT, "eval", "window_eval_real_index.csv"))
    idx = idx[(idx.set == "fitting") & (idx.labeled == 0)]
    init(run)
    usable = [c for c in fit if c in SC._G["src"]]
    tasks = []
    for k, c in enumerate(fit):
        keep = idx[idx.channel == c].window.values
        if len(keep) and c in usable:
            tasks.append(dict(k=1000 + k, channel=c, source=c, starts=np.asarray(starts[c]), keep=np.sort(keep)))
    real_rows = []
    for t in tasks:
        for f in idx[idx.channel == t["channel"]].file:
            w = np.nan_to_num(np.load(f).astype(np.float64).ravel())
            real_rows.append([t["channel"], *measures(w)])
    real = pd.DataFrame(real_rows, columns=["channel"] + COLS).assign(variant="real fitting")
    log(f"{len(tasks)} fitting channels, {len(real)} real nominal windows ({time.time() - t0:.0f} s)")
    parts, rows = [real], []
    Fr = real[COLS].values
    with Pool(WORKERS, initializer=init, initargs=(run,)) as pool:
        for variant, opt in VARIANTS.items():
            out = pool.map(run_variant, [(t, opt) for t in tasks])
            g = pd.DataFrame([[c, *m] for c, M in out for m in M], columns=["channel"] + COLS).assign(variant=variant)
            parts.append(g)
            for r in range(BV.REPEATS):
                rows.append(dict(variant=variant, repeat=r, forest=forest(Fr, g[COLS].values, r)))
            log(f"{variant:28s} forest {np.mean([q['forest'] for q in rows[-BV.REPEATS:]]):.3f} "
                f"levels {g.levels.median():.0f} at_max {g.at_max.median():.0f} "
                f"single {g.single_extreme.mean():.2f} std {g['std'].median():.3f} ({time.time() - t0:.0f} s)")
    d = pd.concat(parts, ignore_index=True).assign(day=day)
    d.to_csv(os.path.join(OUT, f"{name}_day{day}.csv"), index=False, encoding="utf-8", lineterminator="\n")
    s = d.groupby("variant", sort=False)[COLS].median()
    s["single_extreme"] = d.groupby("variant", sort=False).single_extreme.mean()
    s = s.join(pd.DataFrame(rows).groupby("variant").forest.mean())
    s.to_csv(os.path.join(OUT, f"{name}_day{day}_summary.csv"), encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 220)
    log(s.round(3).to_string())
    log(f"done ({time.time() - t0:.0f} s)")
    logf.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
