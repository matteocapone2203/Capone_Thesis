"""
Impulse counts of the acquisition chain, selected on the fitting half. Exploratory: the
held-out half is not used.

Motivation (fitting_clean_faultgain.py, contrast tables): in the nominal windows of the
fitting half the share of the normalized range that lies outside the 1st to 99th
percentiles is .186 in the real data and .308 in the composition in use, so the
composed background carries more isolated extremes than the real one, faults aside.
The texture of stream_compose adds impulses whose counts come from the source bank
window (imp_n_up, imp_n_dn); the option "impulses" of background_variants.texture
multiplies these counts.

Here the composition in use (chain_distance_gain, slow-part gain 0.5) is kept and only
the impulse counts are scaled by a factor. Every other draw follows the same seeds.

Measures, real reference and outputs as in chain_distance_gain.py (new names in
improve_data/results/impulses).
Usage: python chain_impulses.py <day> [variant,variant,...]
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_distance_gain as CDG  # noqa: E402

FD, SB, SC, BV, HS, W, EP = CDG.FD, CDG.SB, CDG.SC, CDG.BV, CDG.HS, CDG.W, CDG.EP
OUT = os.path.join(HERE, "results", "impulses")
# name: (gain near, gain far, decay scale, impulse count factor)
VARIANTS = {
    "imp000_flat050": (0.5, 0.5, 3.0, 0.0),
    "imp050_flat050": (0.5, 0.5, 3.0, 0.5),
}


def init_worker(run_path, params):
    """Initialize a worker with the impulse count of the variant."""
    SB.init(run_path)
    SB.OPT = dict(SB.OPT, impulses=float(params[3]))
    CDG._P["params"] = params[:3]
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
            dst = os.path.join(OUT, "impulses_" + f[len("distgain_"):])
            if os.path.exists(dst):
                stem, ext = os.path.splitext(dst)
                dst = stem + "_" + "_".join(names) + ext
            if not os.path.exists(dst):
                os.replace(os.path.join(OUT, f), dst)
    pd.set_option("display.width", 200)
