"""
Streams of the generated incident plans in use (frozen timing layer, durations in
samples) on the background with the distance gain and the range saturation selected
on the fitting half (chain_bank_block.py, three days).

With respect to stream_slowgain.py two stages change:
  slow-part gain   g(d) = G_FAR + (G_NEAR - G_FAR) * exp(-d / G_SCALE) instead of the
                   flat 0.5, with d the distance, in window lengths, of each composed
                   window from the nearest planned interval of the stream;
  saturation       in each owned part the textured background is limited to the raw
                   range of its source bank window (margin 0), while the fault shapes
                   are added unchanged (chain_range_clip.stream_clip).
Plans, pairing, shapes, seeds, bank blocks of 100 windows, chain and shaping filter
are unchanged. Python-Simulink check: simcheck_distgain.py.

STREAM_WORKERS sets the number of worker processes and STREAM_SEEDS the number of
channel splits composed (as stream_slowgain.py; the window evaluations read split 0).

Outputs (new names, improve_data/results/streams):
hybrid_stream_*_generated_marks_samples_distgain<day tag>.*

Usage: python stream_distgain.py [smoke] [run.mat]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import chain_distance_gain as CDG  # noqa: E402
import chain_range_clip as CRC  # noqa: E402
import stream_background as SB  # noqa: E402

SC = SB.SC
PREFIX = "generated_samples"
LAYER = "generated_marks_samples_distgain"
OUT = os.path.join(HERE, "results", "streams")
G_NEAR, G_FAR, G_SCALE = 2.0, 0.10, 1.0
MARGIN = 0.0
BLOCK_W = 100


def init(run_path):
    """Initialize the composition with the distance-gain parameters and margin."""
    SB.init(run_path)
    CDG._P["params"] = (G_NEAR, G_FAR, G_SCALE)
    CDG._P["margin"] = MARGIN
    SC.BLOCK_W = BLOCK_W
    SC.stream = CRC.stream_clip


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    SB.GS.PREFIX = PREFIX
    SB.HS.OUT = OUT
    SB.HS.hybrid_tasks = SB.GS.generated_tasks
    SB.HS.init = init
    SB.HS.WORKERS = int(os.environ.get("STREAM_WORKERS", SB.HS.WORKERS))
    SB.HS.SEEDS = range(int(os.environ.get("STREAM_SEEDS", len(SB.HS.SEEDS))))
    args = sys.argv[1:]
    smoke = bool(args) and args[0] == "smoke"
    args = args[1:] if smoke else args
    print("distance gain", (G_NEAR, G_FAR, G_SCALE), "range saturation margin", MARGIN, flush=True)
    SB.HS.main(LAYER, args[0] if args else SC.RUN, smoke)
