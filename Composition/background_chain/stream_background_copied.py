"""
Streams of the hybrid layer with copied marks (matched pairing, durations in
samples) with the corrected background of stream_background.py.

Same plans, mappings, shapes and seeds as hybrid/hybrid_streams_samples.py;
only the background composition changes (down toggles with negative sign,
channel grid, channel shaping filter), through stream_background.stream_bg.
Together with stream_background.py this gives both incident layers on the same
corrected background, so that the comparison between copied and generated
marks is not confounded by the background.

Outputs (new names, background_chain/results/streams):
hybrid_stream_*_hybrid_samples_bgfix<day tag>.*

Usage: python stream_background_copied.py [smoke] [run.mat]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "hybrid"))
import stream_background as SB  # noqa: E402
import hybrid_streams_samples as HSS  # noqa: E402

HS = SB.HS
HYBRID_OUT = os.path.join(BS, "hybrid", "results")
LAYER = "hybrid_samples_bgfix"


def copied_tasks(seed, ref, fit, starts):
    """Tasks of hybrid_streams_samples.py, read from the hybrid results folder."""
    out = HS.OUT
    HS.OUT = HYBRID_OUT
    try:
        return HSS.samples_tasks(seed, ref, fit, starts)
    finally:
        HS.OUT = out


if __name__ == "__main__":
    os.makedirs(SB.OUT, exist_ok=True)
    HS.OUT = SB.OUT
    HS.hybrid_tasks = copied_tasks
    HS.init = SB.init
    args = sys.argv[1:]
    smoke = bool(args) and args[0] == "smoke"
    args = args[1:] if smoke else args
    HS.main(LAYER, args[0] if args else SB.SC.RUN, smoke)
