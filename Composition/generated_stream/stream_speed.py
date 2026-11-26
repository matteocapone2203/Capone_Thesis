"""
Streams of the generated incident plans in which the channel choice follows the
incident duration (generated_plan_speed.py --lengths samples --repeats channel)
on the corrected background in use for the long streams
(background_chain/stream_background.py).

Only the plan files change (prefix generated_speed_samples_chanrep); seeds,
pairing, shapes and background are those of stream_samples.py.

Outputs (new names, background_chain/results/streams):
hybrid_stream_*_generated_marks_speed_bgfix<day tag>.*

The environment variable STREAM_WORKERS sets the number of worker processes
(default that of hybrid_streams.py).

Usage: python stream_speed.py [smoke] [run.mat]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import stream_background as SB  # noqa: E402

PREFIX = "generated_speed_samples_chanrep"
LAYER = "generated_marks_speed_bgfix"

if __name__ == "__main__":
    os.makedirs(SB.OUT, exist_ok=True)
    SB.GS.PREFIX = PREFIX
    SB.HS.OUT = SB.OUT
    SB.HS.hybrid_tasks = SB.GS.generated_tasks
    SB.HS.init = SB.init
    SB.HS.WORKERS = int(os.environ.get("STREAM_WORKERS", SB.HS.WORKERS))
    args = sys.argv[1:]
    smoke = bool(args) and args[0] == "smoke"
    args = args[1:] if smoke else args
    SB.HS.main(LAYER, args[0] if args else SB.SC.RUN, smoke)
