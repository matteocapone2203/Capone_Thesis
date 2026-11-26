"""
Python-Simulink check of simcheck_hybrid.py on the hybrid layer with matched
channel pairing and interval durations kept in samples (plans of
hybrid_events_samples.py, seed 0, day run 1).

Same windows rule, chain and comparison as simcheck_hybrid.py; only the plan
differs. New names: simulink/io_chk_hybs.mat, simulink/py_chk_hybs.npz,
simulink/out_chk_hybs.mat, hybrid/results/simcheck_hybrid_samples.json.

Usage: python simcheck_hybrid_samples.py export
       (MATLAB, folder simulink) run_tc_chain('io_chk_hybs.mat', 'out_chk_hybs.mat')
       python simcheck_hybrid_samples.py compare
"""
import builtins
import sys

import hybrid_streams_samples as HSS
import simcheck_hybrid as SH


def _open(path, *a, **k):
    """Redirect the result file of the base check to the file of this layer."""
    path = str(path)
    assert path.endswith("simcheck_hybrid.json") or "chk_hybs" in path or "r" in (a[0] if a else k.get("mode", "r"))
    return builtins.open(path.replace("simcheck_hybrid.json", "simcheck_hybrid_samples.json"), *a, **k)


if __name__ == "__main__":
    SH.TAG = "chk_hybs"
    SH.H.hybrid_tasks = HSS.samples_tasks
    SH.open = _open
    {"export": SH.export, "compare": SH.compare}[sys.argv[1]]()
