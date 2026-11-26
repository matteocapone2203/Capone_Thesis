"""
Residual limiter in the acquisition chain, on the fitting half only.

diag_dwell.py showed that the extremes of the real fitting nominal windows are visited
many times for one or two samples (62% of the windows hop on and off the extreme level,
median 54 runs at the maximum), while 64% of the composed windows reach the extreme with
one or two samples only. The real residual around the slow part is bounded; the composed
residual (calm noise, toggles, impulses) has a few samples in the tails that set the range.

Variant: in each textured part the residual r = (textured part) - (slow part) is limited
to its own p and 1-p quantiles before the channel grid, as a Saturation block on the
residual with fixed limits per part would do. Values of p: 0.002, 0.005, 0.01, 0.02.
The chain in use (slow-part gain 0.5) is the reference. Same real windows, measures and
forest as chain_ablation.py; the held-out half is not used.

Outputs (results/): chain_limiter_day<d>.csv, chain_limiter_day<d>_summary.csv,
chain_limiter_day<d>_run.log
Usage: python chain_limiter.py [day]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_ablation as A  # noqa: E402
import chain_ablation2 as A2  # noqa: E402

BV = A.BV
SC = A.SC
GAIN = 0.5
QUANTILES = (0.002, 0.005, 0.01, 0.02)


def texture(z, src, j, rng, share, opt):
    """Chain in use with the residual limited to its own quantiles before the channel grid."""
    p = opt.get("limit_q", 0.0)
    if p <= 0:
        return A2.texture(z, src, j, rng, share, opt)
    q = float(src["tex"][j][SC.PARAMS.index("q")])
    zt = A2.texture(z, {**src, "qraw": 0.0}, j, rng, share, opt)
    r = zt - z
    lo, hi = np.quantile(r, [p, 1.0 - p])
    zt = z + np.clip(r, lo, hi)
    if opt.get("grid", False) and q > 0 and src.get("qraw", 0.0) > 0:
        qz = src["qraw"] / src["scale"][j]
        off = ((src["qorigin"] - src["raw_min"][j]) / src["scale"][j]) % qz
        zt = qz * np.round((zt - off) / qz) + off
    return zt


def init(run):
    """Initialize the composition with the limited texture."""
    A2.init(run)
    BV.texture = texture


if __name__ == "__main__":
    A.WORKERS = 3
    A.VARIANTS = {"in use (gain 0.5)": dict(A.BASE, slow_factor=GAIN)}
    A.VARIANTS.update({f"limiter at {p:g}": dict(A.BASE, slow_factor=GAIN, limit_q=p) for p in QUANTILES})
    A.init = init
    A.run_variant = A2.run_variant
    A.main(int(sys.argv[1]) if len(sys.argv) > 1 else 1, name="chain_limiter")
