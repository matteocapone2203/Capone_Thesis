"""
Streams of the generated incident plans in use on the background in use (corrected
chain, slow-part gain 0.5 of adopted_slow_gain.py) with the residual limiter of
chain_limiter.py in the acquisition chain.

In every textured part the residual r = (chain output before the channel grid) - z,
where z is the part before the chain (slow part plus placed shapes), is limited to its
own LIMIT_Q and 1 - LIMIT_Q quantiles, then the channel grid is applied as before.
LIMIT_Q = 0.01 was chosen on the fitting half (chain_limiter.py on day 1,
chain_limiter_confirm.py on days 2 and 3). Plans, pairing, shapes, seeds, gain, chain
and shaping filter are otherwise unchanged. Python-Simulink check: simcheck_limiter.py.

STREAM_WORKERS sets the number of worker processes and STREAM_SEEDS the number of
channel splits composed (as stream_slowgain.py).

Outputs (new names, improve_data/results/streams):
hybrid_stream_*_generated_marks_samples_limiter<day tag>.*

Usage: python stream_limiter.py [smoke] [run.mat]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import adopted_slow_gain as ASG  # noqa: E402
import stream_background as SB  # noqa: E402

SC, BV = SB.SC, SB.BV
PREFIX = "generated_samples"
LAYER = "generated_marks_samples_limiter"
OUT = os.path.join(HERE, "results", "streams")
GAIN = ASG.GAIN
LIMIT_Q = 0.01
_BASE_TEXTURE = BV.texture


def background(src, j, chunk):
    """stream_compose.background with the slow-part gain on the deviation term."""
    t = np.arange(len(chunk))
    return src["raw_min"][j] + src["scale"][j] * (src["level"][j] + src["slope"][j] * t
                                                  + GAIN * src["dev"][j] * SC.unit(chunk))


def grid_of(src, j, opt):
    """Step and offset of the channel grid in normalized units of window j; (0, 0) without grid."""
    q = float(src["tex"][j][SC.PARAMS.index("q")])
    if opt.get("grid", False) and q > 0 and src.get("qraw", 0.0) > 0:
        qz = src["qraw"] / src["scale"][j]
        return qz, ((src["qorigin"] - src["raw_min"][j]) / src["scale"][j]) % qz
    return 0.0, 0.0


def limited(z, src, j, rng, share, opt, p=None):
    """
    Chain output with the residual limiter; returns the output and the stages
    (chain output before the grid, limits, grid step and offset).
    """
    p = LIMIT_Q if p is None else p
    zt = _BASE_TEXTURE(z, {**src, "qraw": 0.0}, j, rng, share, opt)
    r = zt - z
    lo, hi = np.quantile(r, [p, 1.0 - p])
    y = z + np.clip(r, lo, hi)
    qz, off = grid_of(src, j, opt)
    if qz > 0:
        y = qz * np.round((y - off) / qz) + off
    return y, dict(zt=zt, lo=float(lo), hi=float(hi), qz=float(qz), off=float(off))


def texture(z, src, j, rng, share, opt):
    """Texture stage followed by the residual limiter."""
    return limited(z, src, j, rng, share, opt)[0]


def init(run_path):
    """Initialize the composition with the limited background and texture."""
    SB.init(run_path)
    SC.background = background
    BV.texture = texture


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
    print("slow-part gain", GAIN, "residual limiter at", LIMIT_Q, flush=True)
    SB.HS.main(LAYER, args[0] if args else SC.RUN, smoke)
