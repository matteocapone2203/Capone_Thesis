"""
Python-Simulink check of the acquisition chain on the streams composed with the
generated incident plans whose interval lengths are expressed in samples
(generated_plan_samples.py), seed 0, day run 1.

The check is that of background_chain/simcheck_background.py (owned parts of
full length captured while the streams are composed, replayed in Python with
the recorded stages, passed to tc_chain_bg; segments of the satellite signal
passed to tc_shaping_bg); only the incident plans change. Inputs and outputs
are written to new folders, so the files of the earlier check are kept:
generated_stream/sim_samples/ and generated_stream/results/simcheck_samples/.

Usage: python simcheck_samples.py export
       MATLAB: simcheck_samples_run (folder generated_stream)
       python simcheck_samples.py compare
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import simcheck_background as CB  # noqa: E402

CB.SIM = os.path.join(HERE, "sim_samples")
CB.OUT = os.path.join(HERE, "results", "simcheck_samples")
CB.SB.PREFIX = "generated_samples"

if __name__ == "__main__":
    os.makedirs(CB.SIM, exist_ok=True)
    os.makedirs(CB.OUT, exist_ok=True)
    {"export": CB.export, "compare": CB.compare}[sys.argv[1]]()
