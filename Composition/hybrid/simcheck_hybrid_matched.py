"""
Python-Simulink check of simcheck_hybrid.py on the hybrid layer with matched
channel pairing (plans of hybrid_events_matched.py, seed 0, day run 1).

Same windows rule, chain and comparison as simcheck_hybrid.py; only the plan
differs. New names: simulink/io_chk_hybm.mat, simulink/py_chk_hybm.npz,
simulink/out_chk_hybm.mat, hybrid/results/simcheck_hybrid_matched.json.

Usage: python simcheck_hybrid_matched.py export
       (MATLAB, folder simulink) run_tc_chain('io_chk_hybm.mat', 'out_chk_hybm.mat')
       python simcheck_hybrid_matched.py compare
"""
import builtins
import sys

import hybrid_streams_matched as HM
import simcheck_hybrid as SH


def _open(path, *a, **k):
    """Redirect the result file of the base check to the file of this layer."""
    path = str(path)
    assert path.endswith("simcheck_hybrid.json") or "chk_hybm" in path or "r" in (a[0] if a else k.get("mode", "r"))
    return builtins.open(path.replace("simcheck_hybrid.json", "simcheck_hybrid_matched.json"), *a, **k)


if __name__ == "__main__":
    SH.TAG = "chk_hybm"
    SH.H.hybrid_tasks = HM.matched_tasks
    SH.open = _open
    {"export": SH.export, "compare": SH.compare}[sys.argv[1]]()
