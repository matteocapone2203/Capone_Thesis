"""
Simulink check of the filtered segments of the model with the other-domain segments.

Same procedure as simcheck_xd0.py (telemetry-only injection into the measured
angular rate of sat_model/provapertesi_injm.slx), with the pools of
cross_domain_retrain/pools_xd0_med5 and only the classes that are filtered.

Usage: python simcheck_med5.py export [m]
       (MATLAB) run_nasa_injection_set('xd0_med5_<class>') for every filtered class
       python simcheck_med5.py compare
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import filtered_pools as FP  # noqa: E402
import simcheck_xd0 as S  # noqa: E402

S.TAG = "xd0_med5"
S.POOLS = FP.TAGS["xd0_med5"][1]
S.CLASSES = FP.FILTERED

if __name__ == "__main__":
    if sys.argv[1] == "export":
        S.export(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    else:
        S.compare()
