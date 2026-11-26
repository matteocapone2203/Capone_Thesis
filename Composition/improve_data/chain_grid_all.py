"""
Channel grid on every window of the source bank, selected on the fitting half.

Motivation: the real nominal windows are quantized (median 8 distinct values per
window, 27 to 48 on channels 71, 72, 73, 61 and 63), while the composed windows that
draw from those banks keep about 900 distinct values. In the texture of
background_variants.py the converter grid of the channel is applied only to windows
whose own step estimate q is positive; on channels 71, 72 and 73 the estimate is zero
in 1829, 1826 and 1691 of 1831 windows, although the channel step (median of q times
scale over the windows where it is found) is known. Here the channel grid is applied
to every window of a source with a known channel step: the step and the origin are
the same channel values as before, only the per-window condition is removed. In
tc_chain.slx this is the quantizer with tc_q and tc_qoff set for every window
(parameter change only).

The rest is the saturated chain of chain_range_clip.py. Measures, real reference and
outputs as in chain_distance_gain.py (new names in improve_data/results/gridall). The
held-out half is not used.
Usage: python chain_grid_all.py <day> [variant,variant,...]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_distance_gain as CDG  # noqa: E402
import chain_range_clip as CRC  # noqa: E402

SB, SC = CDG.SB, CDG.SC
OUT = os.path.join(HERE, "results", "gridall")
# name: (gain near, gain far, decay scale, saturation margin)
VARIANTS = {
    "gridall_clip_flat050": (0.5, 0.5, 3.0, 0.0),
    "gridall_clip_n100f010s3": (1.0, 0.10, 3.0, 0.0),
}
Q_FLAG = 1e-12


def grid_everywhere():
    """Mark every window of a source with a known channel step as quantized."""
    iq = SC.PARAMS.index("q")
    for src in SC._G["src"].values():
        if src.get("qraw", 0.0) > 0:
            tex = src["tex"]
            tex[:, iq] = np.where(tex[:, iq] > 0, tex[:, iq], Q_FLAG)


def init_worker(run_path, params):
    """Initialize a worker with the channel grid applied to every bank window."""
    SB.init(run_path)
    grid_everywhere()
    CDG._P["params"] = params[:3]
    CDG._P["margin"] = params[3]
    SC.stream = CRC.stream_clip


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
            dst = os.path.join(OUT, "gridall_" + f[len("distgain_"):])
            if os.path.exists(dst):
                stem, ext = os.path.splitext(dst)
                dst = stem + "_" + "_".join(names) + ext
            if not os.path.exists(dst):
                os.replace(os.path.join(OUT, f), dst)
    pd.set_option("display.width", 200)
