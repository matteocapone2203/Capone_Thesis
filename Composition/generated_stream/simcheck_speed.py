"""
Python-Simulink check of the acquisition chain on the streams composed with the
generated incident plans in which the channel choice follows the incident
duration (generated_plan_speed.py --lengths samples --repeats channel), seed 0,
day run 1.

The check is that of simcheck_samples.py; only the incident plans and the
folders change: generated_stream/sim_speed/ and
generated_stream/results/simcheck_speed/.

Usage: python simcheck_speed.py export
       MATLAB: simcheck_speed_run (folder generated_stream)
       python simcheck_speed.py compare
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import simcheck_background as CB  # noqa: E402

CB.SIM = os.path.join(HERE, "sim_speed")
CB.OUT = os.path.join(HERE, "results", "simcheck_speed")
CB.SB.PREFIX = "generated_speed_samples_chanrep"

if __name__ == "__main__":
    os.makedirs(CB.SIM, exist_ok=True)
    os.makedirs(CB.OUT, exist_ok=True)
    {"export": CB.export, "compare": CB.compare}[sys.argv[1]]()
