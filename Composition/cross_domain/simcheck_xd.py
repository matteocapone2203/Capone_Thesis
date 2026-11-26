"""
Simulink check of the NASA segments of the cross-domain models of splits 1 and 2.

The procedure of simcheck_xd0.py is repeated unchanged with the pools of the
model named by the tag (cross_domain_retrain/pools_<tag>): same windows, same
seed, same comparison. Outputs take the tag in their names.

Usage: python simcheck_xd.py <tag> export [m]
       (MATLAB) run_nasa_injection_set('<tag>_<class>') for every class
       python simcheck_xd.py <tag> compare
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simcheck_xd0 as S  # noqa: E402

TAGS = ("xd1", "xd2")

if __name__ == "__main__":
    tag = sys.argv[1]
    if tag not in TAGS:
        raise ValueError(tag)
    S.TAG = tag
    S.POOLS = os.path.join(S.BS, "cross_domain_retrain", f"pools_{tag}")
    if not os.path.isdir(S.POOLS):
        raise FileNotFoundError(S.POOLS)
    if sys.argv[2] == "export":
        S.export(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    else:
        S.compare()
