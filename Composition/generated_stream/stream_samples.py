"""
Streams of the generated incident plans with durations in samples
(generated_plan_samples.py) on the corrected background in use for the long
streams (background_chain/stream_background.py: down toggles, channel grid,
shaping filter, partner source).

Only the plan files change (prefix generated_samples); seeds, pairing, shapes
and background are those of the stream with the beta-duration variant.

Outputs (new names, background_chain/results/streams):
hybrid_stream_*_generated_marks_samples_bgfix<day tag>.*

Usage: python stream_samples.py [smoke] [run.mat]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import stream_background as SB  # noqa: E402

PREFIX = "generated_samples"
LAYER = "generated_marks_samples_bgfix"

if __name__ == "__main__":
    os.makedirs(SB.OUT, exist_ok=True)
    SB.GS.PREFIX = PREFIX
    SB.HS.OUT = SB.OUT
    SB.HS.hybrid_tasks = SB.GS.generated_tasks
    SB.HS.init = SB.init
    args = sys.argv[1:]
    smoke = bool(args) and args[0] == "smoke"
    args = args[1:] if smoke else args
    SB.HS.main(LAYER, args[0] if args else SB.SC.RUN, smoke)
