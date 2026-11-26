"""
Step 2, part b, second run: calib_when.py with one more variant per pool, the
calibrated draw with clustering and regularity removed (slow background only:
n = 0, k = 1, donor sigma and rho kept). The variant was added after the first
run showed that the donors match the slow variation of the ESA rate but put
too many short gaps. The other variants are simulated again with the same seed
but a different random stream, so they differ from the first run only by noise.

Usage: python -I calib_when_slow.py
Outputs are written to apriori_timing/calibrated/when_slow.
"""

import os
import sys

HERE = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"apriori_timing")
sys.path.insert(0, HERE)
import calib_when as cw  # noqa: E402

if __name__ == "__main__":
    cw.OUT = os.path.join(HERE, "calibrated", "when_slow")
    cw.main(slow=True)
