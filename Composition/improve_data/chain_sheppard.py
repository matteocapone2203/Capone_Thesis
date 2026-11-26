"""
Quantization noise counted twice in the acquisition chain, selected on the fitting half.
Exploratory: the held-out half is not used.

Motivation (results/chain_ablation_day1.csv, real against composed nominal windows of
the fitting channels): in the quantized channels the real windows have about 7 distinct
values and the extreme values hold 150 to 300 samples, while the composed windows have
about 13 distinct values and the extreme values hold 15 to 50 samples. The calm noise of
stream_compose is the residual of a real, already quantized window, so it carries the
rounding error of the converter (variance q^2/12 for step q); the chain then rounds again
on the channel grid (background_variants.texture, option "grid"), so the rounding error
enters twice and the composed values spread over more levels.

Correction (Sheppard's correction for grouped data): when the grid is applied to window
j, the calm noise is scaled by sqrt(max(var - c * q^2 / 12, 0) / var), with q the grid
step in the normalized units of window j and var the variance of the bootstrapped noise.
The factor c sets how much of the rounding error is removed: c = 1 is the classical
correction, c = 2 also removes the rounding of the second pass. Windows without a grid,
the slow part, toggles, impulses and fault pieces are unchanged; every other draw
follows the same seeds as the composition in use (chain_distance_gain, slow-part gain
0.5).

Measures, real reference and outputs as in chain_distance_gain.py (new names in
improve_data/results/sheppard).
Usage: python chain_sheppard.py <day> [variant,variant,...]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_distance_gain as CDG  # noqa: E402

FD, SB, SC, BV, HS, W, EP = CDG.FD, CDG.SB, CDG.SC, CDG.BV, CDG.HS, CDG.W, CDG.EP
OUT = os.path.join(HERE, "results", "sheppard")
# name: (gain near, gain far, decay scale, share c of the rounding variance removed)
VARIANTS = {
    "shep100_flat050": (0.5, 0.5, 3.0, 1.0),
    "shep200_flat050": (0.5, 0.5, 3.0, 2.0),
}
_S = {}


def texture_sheppard(z, src, j, rng, share, opt):
    """background_variants.texture with the calm noise reduced by c times the rounding variance of the grid."""
    q = float(src["tex"][j][SC.PARAMS.index("q")])
    if not (opt.get("grid", False) and q > 0 and src.get("qraw", 0.0) > 0):
        return _S["texture"](z, src, j, rng, share, opt)
    qz = src["qraw"] / src["scale"][j]
    calm = SC.calm_noise

    def reduced(path, per_a, per_p, n, g):
        """Calm window with the second quantization noise reduced."""
        x = calm(path, per_a, per_p, n, g)
        if x is None:
            return None
        v = float(np.var(x))
        if v <= 1e-300:
            return x
        return x * np.sqrt(max(v - _S["c"] * qz * qz / 12.0, 0.0) / v)

    SC.calm_noise = reduced
    try:
        return _S["texture"](z, src, j, rng, share, opt)
    finally:
        SC.calm_noise = calm


def init_worker(run_path, params):
    """Initialize a worker with the factor of the second quantization noise."""
    SB.init(run_path)
    CDG._P["params"] = params[:3]
    _S["c"] = float(params[3])
    _S["texture"] = BV.texture
    BV.texture = texture_sheppard
    SC.stream = CDG.stream_dist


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
            dst = os.path.join(OUT, "sheppard_" + f[len("distgain_"):])
            if os.path.exists(dst):
                stem, ext = os.path.splitext(dst)
                dst = stem + "_" + "_".join(names) + ext
            if not os.path.exists(dst):
                os.replace(os.path.join(OUT, f), dst)
    pd.set_option("display.width", 200)
