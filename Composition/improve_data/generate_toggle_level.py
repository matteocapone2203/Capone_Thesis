"""
Mission 1 long streams of frozen_generator/generate_frozen.py with the gain on the
Simulink slow part (stream_slowgain.py) and the toggles on a fixed level
(stream_toggle_level.py).

Plans, draws, shapes, random streams, chain and shaping filter are those of
generate_slowgain.py; the only change is the toggle stage of the owned-part
texture. The worker initializer is replaced, so that every worker process
composes with the same background. Outputs go to a new folder of
improve_data/output; frozen_generator/output is never written.

Usage:
  SLOW_GAIN=0.5 python generate_toggle_level.py generate --out NAME [--splits 0] [--draws 3] [--days 1]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "frozen_generator"))
import stream_toggle_level as STL  # noqa: E402
import generate_frozen as GF  # noqa: E402

GF.OUTPUT = os.path.join(HERE, "output")
_FROZEN_INIT = GF.SB.init


def init(run_path):
    """Frozen worker initializer followed by the background with the gain and the toggle level."""
    _FROZEN_INIT(run_path)
    STL.SG.SC.background = STL.SG.background
    STL.apply_level()


GF.SB.init = init

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["generate"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", type=int, nargs="+", default=[0])
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--days", type=int, nargs="+", default=[1])
    ap.add_argument("--workers", type=int, default=GF.MAX_WORKERS)
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    a = ap.parse_args()
    os.makedirs(GF.OUTPUT, exist_ok=True)
    print("slow-part gain", STL.SG.GAIN, "toggle moving-mean span", STL.SPAN, flush=True)
    GF.generate(a)
