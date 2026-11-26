"""
Choice of the gain on the Simulink slow part, on the fitting half only.

chain_ablation2.py showed that halving the amplitude of the Simulink slow part inside
the window (gain 0.5 on the deviation term) lowers the own-source forest score from
.332 to .298 on all three days. This script measures the neighbouring values 0.3, 0.4,
0.6 and 0.7 with the same reference, measures and forest, so that the value is chosen
on the fitting half before any measure on the held-out half.

Outputs (results/): chain_gain_choice_day<d>.csv, chain_gain_choice_day<d>_summary.csv,
chain_gain_choice_day<d>_run.log
Usage: python chain_gain_choice.py [day]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_ablation as A  # noqa: E402
import chain_ablation2 as A2  # noqa: E402

GAINS = (0.3, 0.4, 0.6, 0.7)

if __name__ == "__main__":
    A.WORKERS = 2
    A.VARIANTS = {f"slow part gain {g:.1f}": dict(A.BASE, slow_factor=g) for g in GAINS}
    A.init = A2.init
    A.run_variant = A2.run_variant
    A.main(int(sys.argv[1]) if len(sys.argv) > 1 else 1, name="chain_gain_choice")
