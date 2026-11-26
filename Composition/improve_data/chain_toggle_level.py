"""
Toggles on a fixed level instead of on top of the noise, selected on the fitting half.
Exploratory: the held-out half is not used.

Motivation: in the quantized fitting channels a real window holds a dense cluster of 3
to 5 adjacent converter levels plus one or two isolated far levels with 100 to 300
samples each (for example 0:1774 1:7291 2:551 6:246 14:138 samples per level in a
channel_30 window): the toggled samples sit on one fixed level. In the chain
(tc_core.apply_texture) the toggle amplitude is added on top of the calm noise, so the
toggled samples spread over as many levels as the noise does. Stage by stage on 343
quantized source windows with one toggle side, the median number of distinct grid levels
is 3 for the slow part, 8 after the calm noise (real window 7) and 11 after the toggles.

Change: the toggled samples are set to the local level of the signal before the toggles
(centered moving mean over TOGGLE_SPAN samples, which follows the slow part and the fault
pieces but not the sample noise) plus the toggle amplitude; the untoggled samples are
unchanged. Every random draw follows the same seeds as the composition in use
(chain_distance_gain, slow-part gain 0.5), since the moving mean draws nothing.

Measures, real reference and outputs as in chain_distance_gain.py (new names in
improve_data/results/toggle_level).
Usage: python chain_toggle_level.py <day> [variant,variant,...]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_distance_gain as CDG  # noqa: E402

FD, SB, SC, BV, HS, W, EP = CDG.FD, CDG.SB, CDG.SC, CDG.BV, CDG.HS, CDG.W, CDG.EP
T = SC.T
OUT = os.path.join(HERE, "results", "toggle_level")
# name: (gain near, gain far, decay scale, moving-mean span in samples)
VARIANTS = {
    "toglvl201_flat050": (0.5, 0.5, 3.0, 201),
}
_S = {}


def apply_texture_level(slow, tex, rng):
    """tc_core.apply_texture with the toggled samples on the local level plus the toggle amplitude."""
    n = len(slow)
    y = np.asarray(slow, dtype=np.float64) + tex["sigma"] * T.ar1(n, tex["phi"], rng)
    if tex.get("per_a", 0.0) > 0 and tex.get("per_p", 0.0) > 0:
        y = y + tex["per_a"] * np.sin(2 * np.pi * np.arange(n) / tex["per_p"] + rng.uniform(0, 2 * np.pi))
    base = None
    for key in ("up", "dn"):
        if tex[f"rho_{key}"] > 0 and tex[f"amp_{key}"] != 0:
            t = T.toggles(n, tex[f"rho_{key}"], tex[f"lam_{key}"], rng)
            if tex.get(f"abs_{key}", 0.0) > 0:
                y = np.where(t > 0, tex[f"lvl_{key}"], y)
            else:
                if base is None:
                    base = uniform_filter1d(y, size=_S["span"], mode="nearest")
                y = np.where(t > 0, base + tex[f"amp_{key}"], y)
    if "imp_n_up" in tex:
        y = y + T.impulses(n, tex, rng)
    q = tex["q"]
    if q > 0:
        off = rng.random() * q
        y = q * np.round((y - off) / q) + off
    return y


def init_worker(run_path, params):
    """Initialize a worker with the span of the moving mean that sets the toggle level."""
    SB.init(run_path)
    CDG._P["params"] = params[:3]
    _S["span"] = int(params[3])
    T.apply_texture = apply_texture_level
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
            dst = os.path.join(OUT, "toglvl_" + f[len("distgain_"):])
            if os.path.exists(dst):
                stem, ext = os.path.splitext(dst)
                dst = stem + "_" + "_".join(names) + ext
            if not os.path.exists(dst):
                os.replace(os.path.join(OUT, f), dst)
    pd.set_option("display.width", 200)
