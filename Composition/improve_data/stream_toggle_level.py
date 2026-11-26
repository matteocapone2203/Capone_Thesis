"""
Streams of the generated incident plans in use (stream_slowgain.py: frozen timing
layer, durations in samples, corrected background with the gain on the Simulink
slow part) with the toggles on a fixed level (chain_toggle_level.py).

The only change with respect to stream_slowgain.py is the toggle stage of the
owned-part texture (tc_core.apply_texture): the toggled samples are set to the
centered moving mean of the signal before the toggles (SPAN samples) plus the
toggle amplitude, instead of the amplitude being added on top of the calm noise.
Plans, pairing, shapes, seeds, chain and shaping filter are unchanged.
Python-Simulink check: simcheck_toggle_level.py.

Environment variables as stream_slowgain.py (SLOW_GAIN required, STREAM_WORKERS,
STREAM_SEEDS).

Outputs (new names, improve_data/results/streams):
hybrid_stream_*_generated_marks_samples_toglvl<day tag>.*

Usage: python stream_toggle_level.py [smoke] [run.mat]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stream_slowgain as SG  # noqa: E402
import chain_toggle_level as CTL  # noqa: E402

SB, SC = SG.SB, SG.SC
T = SC.T
SPAN = 201
LAYER = "generated_marks_samples_toglvl"


def apply_level():
    """Toggle stage of the texture on a fixed level, moving-mean span SPAN."""
    CTL._S["span"] = SPAN
    T.apply_texture = CTL.apply_texture_level


def init(run_path):
    """Initialize the composition with the slow-part gain and the toggles on a fixed level."""
    SG.init(run_path)
    apply_level()


if __name__ == "__main__":
    os.makedirs(SG.OUT, exist_ok=True)
    SB.GS.PREFIX = SG.PREFIX
    SB.HS.OUT = SG.OUT
    SB.HS.hybrid_tasks = SB.GS.generated_tasks
    SB.HS.init = init
    SB.HS.WORKERS = int(os.environ.get("STREAM_WORKERS", SB.HS.WORKERS))
    SB.HS.SEEDS = range(int(os.environ.get("STREAM_SEEDS", len(SB.HS.SEEDS))))
    args = sys.argv[1:]
    smoke = bool(args) and args[0] == "smoke"
    args = args[1:] if smoke else args
    print("slow-part gain", SG.GAIN, "toggle moving-mean span", SPAN, flush=True)
    SB.HS.main(LAYER, args[0] if args else SC.RUN, smoke)
