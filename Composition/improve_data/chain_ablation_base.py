"""
Reference variant of chain_ablation.py (configuration in use) on one day, to compare
with chain_ablation2.py on the same day.

Outputs (results/): chain_ablation_base_day<d>.csv, chain_ablation_base_day<d>_summary.csv,
chain_ablation_base_day<d>_run.log
Usage: python chain_ablation_base.py [day]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_ablation as A  # noqa: E402

if __name__ == "__main__":
    A.VARIANTS = {"in use": dict(A.BASE)}
    A.main(int(sys.argv[1]) if len(sys.argv) > 1 else 1, name="chain_ablation_base")
