"""
Length of the bank blocks of the stream background, selected on the fitting half.

Motivation: the nominal windows of the real channels alternate between two regimes, a
slow periodic wave (lag-1 autocorrelation above .7) and a level with short excursions.
Inside each regime the composed windows match the real ones (pooled lag-1 quantiles
within .03), but the share of slow windows differs channel by channel (channel_30:
.60 composed against .43 real), because each stream draws its bank windows in blocks
of BLOCK_W = 100 consecutive windows, so that a stream of about 80 windows follows one
stretch of the bank history. Shorter blocks bring the regime share of the stream
closer to the share of the whole bank, at the price of more frequent changes of bank
window, which the crossfade of the overlapping parts already smooths.

The textured background is the saturated one of chain_range_clip.py; only the block
length changes. Measures, real reference and outputs as in chain_distance_gain.py
(new names in improve_data/results/bankblock). The held-out half is not used.
Usage: python chain_bank_block.py <day> [variant,variant,...]
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_distance_gain as CDG  # noqa: E402
import chain_range_clip as CRC  # noqa: E402

SB, SC = CDG.SB, CDG.SC
OUT = os.path.join(HERE, "results", "bankblock")
# name: (gain near, gain far, decay scale, saturation margin, block length in windows)
VARIANTS = {
    "clip_flat050_b20": (0.5, 0.5, 3.0, 0.0, 20),
    "clip_flat050_b5": (0.5, 0.5, 3.0, 0.0, 5),
    "clip_flat050_b1": (0.5, 0.5, 3.0, 0.0, 1),
    "clip_n100f010s3_b5": (1.0, 0.10, 3.0, 0.0, 5),
    "clip_n100f010s3_b1": (1.0, 0.10, 3.0, 0.0, 1),
    # Stronger slow part near the planned intervals, bounded by the saturation.
    "clip_n150f010s3_b100": (1.5, 0.10, 3.0, 0.0, 100),
    "clip_n200f010s3_b100": (2.0, 0.10, 3.0, 0.0, 100),
    # Faster decay of the near gain.
    "clip_n200f010s1_b100": (2.0, 0.10, 1.0, 0.0, 100),
    "clip_n300f010s1_b100": (3.0, 0.10, 1.0, 0.0, 100),
}


def init_worker(run_path, params):
    """Initialize a worker with the gain parameters and the block margin."""
    SB.init(run_path)
    CDG._P["params"] = params[:3]
    CDG._P["margin"] = params[3]
    SC.BLOCK_W = int(params[4])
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
            dst = os.path.join(OUT, "bankblock_" + f[len("distgain_"):])
            if os.path.exists(dst):
                stem, ext = os.path.splitext(dst)
                dst = stem + "_" + "_".join(names) + ext
            if not os.path.exists(dst):
                os.replace(os.path.join(OUT, f), dst)
    pd.set_option("display.width", 200)
