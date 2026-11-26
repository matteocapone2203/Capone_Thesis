"""
Saturation of the whole acquired signal (background and fault shapes), selected on
the fitting half. Exploratory: the held-out half is not used.

Motivation (diag_clean_contrast.py): in the real fitting windows the labeled windows
have a wider inner spread than the nominal ones (5th to 95th percentile over the range
.536 against .375) and about the same share of the range outside the 1st to 99th
percentiles (.209 against .186). In the composed windows the labeled windows have
almost the same inner spread as the nominal ones and more isolated extremes; after the
background saturation of chain_range_clip.py the remaining isolated extremes of the
labeled windows come from the fault shapes, which are added without limits. A sensor
or converter range acts on the whole measured signal, faults included.

Here, after the chain of chain_range_clip.stream_clip (background saturated at the raw
range of the source bank window, margin 0), the whole textured signal is limited to
[-M * ptp, (1 + M) * ptp] of the same bank window, with M the total margin. Every
random draw is unchanged, so the variants differ only in the gain and the margin.

Measures, real reference and outputs as in chain_distance_gain.py (new names in
improve_data/results/totalclip).
Usage: python chain_total_clip.py <day> [variant,variant,...]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_distance_gain as CDG  # noqa: E402

FD, SB, SC, BV, HS, W, EP = CDG.FD, CDG.SB, CDG.SC, CDG.BV, CDG.HS, CDG.W, CDG.EP
OUT = os.path.join(HERE, "results", "totalclip")
# name: (gain near, gain far, decay scale, total margin as a share of the range)
VARIANTS = {
    "tot050_flat050": (0.5, 0.5, 3.0, 0.5),
    "tot100_flat050": (0.5, 0.5, 3.0, 1.0),
    "tot025_flat050": (0.5, 0.5, 3.0, 0.25),
    "tot050_n200f010s1": (2.0, 0.10, 1.0, 0.5),
    "tot100_n200f010s1": (2.0, 0.10, 1.0, 1.0),
}


def stream_total(task, rng):
    """chain_range_clip.stream_clip (margin 0) followed by a saturation of the whole signal."""
    st = task["starts"].astype(int)
    n, length = len(st), int(st[-1]) + SC.WINDOW
    src = SC._G["src"][task["source"]]
    nf = len(src["level"])
    j = np.concatenate([(rng.integers(nf) + np.arange(SC.BLOCK_W)) % nf
                        for _ in range(int(np.ceil(n / SC.BLOCK_W)))])[:n]
    sat = SC.satellite(length, rng).astype(np.float64)
    sat = BV.fftconvolve(sat, BV.shaping_fir(task["source"]), mode="same")
    g = CDG.gains(task)
    total = CDG._P["total"]
    t = np.arange(SC.WINDOW)
    y = np.zeros(length)
    wt = np.zeros(length, dtype=np.float32)
    for k in range(n):
        ov_prev = max(0, st[k - 1] + SC.WINDOW - st[k]) if k else 0
        ov_next = max(0, st[k] + SC.WINDOW - st[k + 1]) if k + 1 < n else 0
        ramp = np.ones(SC.WINDOW)
        if ov_prev:
            ramp[:ov_prev] = np.minimum(ramp[:ov_prev], (np.arange(ov_prev) + 0.5) / ov_prev)
        if ov_next:
            ramp[SC.WINDOW - ov_next:] = np.minimum(ramp[SC.WINDOW - ov_next:],
                                                    1.0 - (np.arange(ov_next) + 0.5) / ov_next)
        chunk = sat[st[k]:st[k] + SC.WINDOW]
        b = src["raw_min"][j[k]] + src["scale"][j[k]] * (src["level"][j[k]] + src["slope"][j[k]] * t
                                                         + g[k] * src["dev"][j[k]] * SC.unit(chunk))
        y[st[k]:st[k] + SC.WINDOW] += ramp * b
        wt[st[k]:st[k] + SC.WINDOW] += ramp
    del sat
    cov = wt > 0
    y[cov] /= wt[cov]
    if not cov.all():
        y[~cov] = np.interp(np.flatnonzero(~cov), np.flatnonzero(cov), y[cov])
    del wt
    yb = y.copy()
    _, sc, jl, jr = SC._G["marks"].get(task["source"], (None,) * 4)
    for e, (u0, u1, i) in enumerate(zip(task["u0"], task["u1"], task["src"])):
        a, _ = SC.span(u0, u1, length)
        SC.place(y, a, task["shapes"][e] * sc[i], jl[i], jr[i], True, True)
    lb = np.array([(st[k] + st[k - 1] + SC.WINDOW) // 2 if k and st[k] < st[k - 1] + SC.WINDOW else st[k]
                   for k in range(n)])
    rb = np.array([lb[k + 1] if k + 1 < n and st[k + 1] < st[k] + SC.WINDOW else st[k] + SC.WINDOW
                   for k in range(n)])
    for k in range(n):
        if rb[k] <= lb[k]:
            continue
        lo_raw, s = src["raw_min"][j[k]], src["scale"][j[k]]
        z = (y[lb[k]:rb[k]] - lo_raw) / s
        zb = (yb[lb[k]:rb[k]] - lo_raw) / s
        zt = BV.texture(z, src, j[k], rng, (rb[k] - lb[k]) / SC.WINDOW, SB.OPT)
        p = float(src["ptp"][j[k]])
        zt = z + np.clip(zb + (zt - z), 0.0, p) - zb
        zt = np.clip(zt, -total * p, (1.0 + total) * p)
        y[lb[k]:rb[k]] = lo_raw + s * zt
    return SC.windows_out(y, st)


def init_worker(run_path, params):
    """Initialize a worker with the saturation of the whole acquired signal."""
    SB.init(run_path)
    CDG._P["params"] = params[:3]
    CDG._P["total"] = params[3]
    SC.stream = stream_total


if __name__ == "__main__":
    args = sys.argv[1:]
    CDG.OUT = OUT
    CDG.VARIANTS = VARIANTS
    CDG.init_worker = init_worker
    names = args[1].split(",") if len(args) > 1 else list(VARIANTS)
    CDG.main(int(args[0]), names)
    # Rename the outputs so that they never collide with the distance-gain files.
    for f in os.listdir(OUT):
        if f.startswith("distgain_"):
            dst = os.path.join(OUT, "totalclip_" + f[len("distgain_"):])
            if os.path.exists(dst):
                stem, ext = os.path.splitext(dst)
                dst = stem + "_" + "_".join(names) + ext
            if not os.path.exists(dst):
                os.replace(os.path.join(OUT, f), dst)
    pd.set_option("display.width", 200)
