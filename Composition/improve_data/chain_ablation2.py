"""
Second set of chain variants, after chain_ablation.py: the real fitting nominal windows
have about 8 distinct values with many samples at the extremes, the composed windows
about 15 distinct values with isolated extremes, and none of the switches of the first
set changes this.

Two parameter changes that keep the Simulink slow part and the chain structure:
  coarser step         the channel grid step doubled (tc_q only)
  slow part halved     the amplitude of the Simulink slow part inside the window halved
                       (gain on the deviation term, before the chain)
  both
Same reference, measures and forest as chain_ablation.py.

Outputs (results/): chain_ablation2_day<d>.csv, chain_ablation2_day<d>_summary.csv,
chain_ablation2_day<d>_run.log
Usage: python chain_ablation2.py [day]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_ablation as A  # noqa: E402

BV = A.BV
SC = A.SC
_BACKGROUND = SC.background


def texture(z, src, j, rng, share, opt):
    """Texture stage with an optional factor on the quantizer step."""
    if opt.get("step_factor", 1.0) != 1.0 and src.get("qraw", 0.0) > 0:
        src = {**src, "qraw": src["qraw"] * opt["step_factor"]}
    return A.texture(z, src, j, rng, share, opt)


def make_background(factor):
    """Background function with the slow part scaled by the given factor."""
    def background(src, j, chunk):
        """Background with the slow part scaled by the variant factor."""
        t = np.arange(len(chunk))
        return src["raw_min"][j] + src["scale"][j] * (src["level"][j] + src["slope"][j] * t
                                                      + factor * src["dev"][j] * SC.unit(chunk))
    return background


_INIT = A.init


def init(run):
    """Initialize the composition with the texture of this study."""
    _INIT(run)
    BV.texture = texture


def run_variant(args):
    """Compose the streams of one task with the slow-part factor of the variant."""
    task, opt = args
    f = opt.get("slow_factor", 1.0)
    SC.background = make_background(f) if f != 1.0 else _BACKGROUND
    return BV.compose(task, opt)


if __name__ == "__main__":
    A.VARIANTS = {
        "coarser step": dict(A.BASE, step_factor=2.0),
        "slow part halved": dict(A.BASE, slow_factor=0.5),
        "coarser step, slow part halved": dict(A.BASE, step_factor=2.0, slow_factor=0.5),
    }
    A.init = init
    A.run_variant = run_variant
    A.main(int(sys.argv[1]) if len(sys.argv) > 1 else 1, name="chain_ablation2")
