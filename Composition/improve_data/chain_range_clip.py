"""
Range saturation of the textured stream background, selected on the fitting half.

Motivation (diag_toggle_mode.py): in the chain in use the short excursions are added on
top of the periodic and slow parts, so the textured background of a window leaves the
raw range of its source window (1.4 to 2.0 times the real range on channels 16, 41
and 43) and the bulk of the normalized window is squeezed into the middle. On single
windows, a saturation of the chain output at the raw range of the source window
([0, ptp] in bank units) lowers the median std error from .025 to .008 and the
Wasserstein distance of the value distributions from .062 to .022.

Here the saturation acts on the background only: in each owned part the residual of
the acquisition chain r = texture(z) - z is limited so that background + r stays
inside [-m * ptp, (1 + m) * ptp], while the fault shapes placed in z are added
unchanged:
    out = z + clip(zb + r, lo, hi) - zb
with zb the background before the shapes and z the background with the shapes. In
Simulink this is a Saturation block with per-window limits on the textured nominal
signal before the fault injection. The slow-part gain is the one in use (flat 0.5) or
the distance gain of chain_distance_gain.py. Every random draw is unchanged.

Measures, real reference and outputs as in chain_distance_gain.py (new names in
improve_data/results/rangeclip). The held-out half is not used.
Usage: python chain_range_clip.py <day> [variant,variant,...]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_distance_gain as CDG  # noqa: E402

FD, SB, SC, BV, HS, W, EP = CDG.FD, CDG.SB, CDG.SC, CDG.BV, CDG.HS, CDG.W, CDG.EP
OUT = os.path.join(HERE, "results", "rangeclip")
# name: (gain near, gain far, decay scale, margin of the saturation as a share of the range)
VARIANTS = {
    "clip_flat050": (0.5, 0.5, 3.0, 0.0),
    "clip05_flat050": (0.5, 0.5, 3.0, 0.05),
    "clip_n100f025s3": (1.0, 0.25, 3.0, 0.0),
    "clip_n100f010s3": (1.0, 0.10, 3.0, 0.0),
    "clip_n050f010s3": (0.5, 0.10, 3.0, 0.0),
}


def stream_clip(task, rng):
    """chain_distance_gain.stream_dist with the textured background saturated at the source range."""
    st = task["starts"].astype(int)
    n, length = len(st), int(st[-1]) + SC.WINDOW
    src = SC._G["src"][task["source"]]
    nf = len(src["level"])
    j = np.concatenate([(rng.integers(nf) + np.arange(SC.BLOCK_W)) % nf
                        for _ in range(int(np.ceil(n / SC.BLOCK_W)))])[:n]
    sat = SC.satellite(length, rng).astype(np.float64)
    sat = BV.fftconvolve(sat, BV.shaping_fir(task["source"]), mode="same")
    g = CDG.gains(task)
    margin = CDG._P["margin"]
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
        zt = z + np.clip(zb + (zt - z), -margin * p, (1.0 + margin) * p) - zb
        y[lb[k]:rb[k]] = lo_raw + s * zt
    return SC.windows_out(y, st)


def init_worker(run_path, params):
    """Initialize a worker with the gain parameters and the saturation margin."""
    SB.init(run_path)
    CDG._P["params"] = params[:3]
    CDG._P["margin"] = params[3]
    SC.stream = stream_clip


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
            dst = os.path.join(OUT, "rangeclip_" + f[len("distgain_"):])
            if os.path.exists(dst):
                stem, ext = os.path.splitext(dst)
                dst = stem + "_" + "_".join(names) + ext
            if not os.path.exists(dst):
                os.replace(os.path.join(OUT, f), dst)
    pd.set_option("display.width", 200)
