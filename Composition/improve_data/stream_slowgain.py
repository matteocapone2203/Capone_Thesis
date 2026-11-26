"""
Streams of the generated incident plans in use (frozen timing layer, durations
in samples, generated_stream/stream_samples.py) on the corrected background with
a gain on the Simulink slow part.

The only change with respect to stream_samples.py is the deviation term of the
per-window background (stream_compose.background), multiplied by the gain chosen
on the fitting half (chain_gain_choice.py); plans, pairing, shapes, seeds, chain
and shaping filter are unchanged. Python-Simulink check: simcheck_slowgain.py.

The environment variable SLOW_GAIN sets the gain (no default, the run stops
without it), STREAM_WORKERS the number of worker processes and STREAM_SEEDS the
number of channel splits composed (default 3, as hybrid_streams.py; the window
evaluations use split 0 only, the stream statistics table all composed splits).

Outputs (new names, improve_data/results/streams):
hybrid_stream_*_generated_marks_samples_slowgain<day tag>.*

Usage: python stream_slowgain.py [smoke] [run.mat]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import stream_background as SB  # noqa: E402

SC = SB.SC
PREFIX = "generated_samples"
LAYER = "generated_marks_samples_slowgain"
OUT = os.path.join(HERE, "results", "streams")
GAIN = float(os.environ["SLOW_GAIN"])


def background(src, j, chunk):
    """stream_compose.background with the gain on the deviation term."""
    t = np.arange(len(chunk))
    return src["raw_min"][j] + src["scale"][j] * (src["level"][j] + src["slope"][j] * t
                                                  + GAIN * src["dev"][j] * SC.unit(chunk))


def init(run_path):
    """Initialize the composition with the background of the slow-part gain."""
    SB.init(run_path)
    SC.background = background


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    SB.GS.PREFIX = PREFIX
    SB.HS.OUT = OUT
    SB.HS.hybrid_tasks = SB.GS.generated_tasks
    SB.HS.init = init
    SB.HS.WORKERS = int(os.environ.get("STREAM_WORKERS", SB.HS.WORKERS))
    # The window evaluations read only the windows of split 0; STREAM_SEEDS=1 composes split 0 only.
    SB.HS.SEEDS = range(int(os.environ.get("STREAM_SEEDS", len(SB.HS.SEEDS))))
    args = sys.argv[1:]
    smoke = bool(args) and args[0] == "smoke"
    args = args[1:] if smoke else args
    print("slow-part gain", GAIN, flush=True)
    SB.HS.main(LAYER, args[0] if args else SC.RUN, smoke)
