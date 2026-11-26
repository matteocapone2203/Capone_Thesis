"""
Confirmation of the residual limiter on further Simulink days, on the fitting half only.

On day 1 (chain_limiter.py) only the limit at the 0.01 quantile scored below the chain in use
(0.295 against 0.298). The chain in use and the limits at 0.005 and 0.01 are measured again on
the days given on the command line, with the same windows, measures and forest.

Outputs (results/): chain_limiter_confirm_day<d>.csv, chain_limiter_confirm_day<d>_summary.csv,
chain_limiter_confirm_day<d>_run.log
Usage: python chain_limiter_confirm.py day [day ...]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_ablation as A  # noqa: E402
import chain_ablation2 as A2  # noqa: E402
import chain_limiter as L  # noqa: E402

QUANTILES = (0.005, 0.01)

if __name__ == "__main__":
    A.WORKERS = 3
    A.VARIANTS = {"in use (gain 0.5)": dict(A.BASE, slow_factor=L.GAIN)}
    A.VARIANTS.update({f"limiter at {p:g}": dict(A.BASE, slow_factor=L.GAIN, limit_q=p) for p in QUANTILES})
    A.init = L.init
    A.run_variant = A2.run_variant
    for day in [int(d) for d in sys.argv[1:]]:
        A.main(day, name="chain_limiter_confirm")
