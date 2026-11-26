"""
Texture banks in use for the windows of the generator in use (adopted on
2026-11-12, after the checks of esa_bank_sign.py).

The ESA banks bank_<class>_v6.csv equal bank_<class>_v5.csv except for amp_dn,
which carries a negative sign (amp_dn = -|amp_dn|), so that relative down
toggles lower the value as in the real windows. The NASA banks _v6 are copies
of the _v5 banks. The toggle tables toggles_interval_<class>_v6.csv are refits
from the _v6 banks and equal the _v5 tables.

install() sets tc_core.BANK_TAG to "_v6" and clears the cached toggle tables of
adopted.py; it must be called before the evaluation contexts (tc_eval.Ctx,
nasa_eval) are built, since they read the bank file at construction.
adopted.py, tc_core.py and the _v5 files are not modified. tc_bank.py writes
bank_<class>{BANK_TAG}.csv and must not be run after install().

Usage:
    import adopted_esa_bank_sign as AEB
    AEB.install()
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
if BS not in sys.path:
    sys.path.insert(0, BS)

TAG = "_v6"


def install():
    """Point the window composition to the texture banks with the corrected toggle sign."""
    import adopted as A
    import tc_core as T
    T.BANK_TAG = TAG
    A._toggle_bank.clear()
    return TAG
