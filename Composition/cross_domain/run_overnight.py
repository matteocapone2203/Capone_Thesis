"""
Sequential run of the cross-domain retraining, its evaluation and the Simulink check.

Only one GPU or MATLAB step runs at a time, since the steps are executed one after
the other. Every step writes its own log in cross_domain_retrain/logs; the state of
the run is kept in cross_domain_retrain/logs/overnight_state.txt. A failed step stops
the run only when the following steps depend on it.

Usage: python run_overnight.py
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
LOGS = os.path.join(BS, "cross_domain_retrain", "logs")
EXP = os.path.join(BS, "exp49_cross_domain.py")
SIMCHECK = os.path.join(HERE, "simcheck_xd0.py")
SIM = os.path.join(BS, "simulink")
PY = sys.executable
CLASSES = ("Bias", "Drifting", "Erratic_Behavior", "Spikes")
MATLAB_CMD = ("addpath('{sim}'); for c = {{{cls}}}, run_nasa_injection_set(c{{1}}); end"
              .format(sim=SIM, cls=", ".join(f"'xd0_{c}'" for c in CLASSES)))

# (name, command, stop the run on failure)
STEPS = [
    ("selfcheck", [PY, EXP, "selfcheck", "xd0"], True),
    ("train", [PY, EXP, "train", "xd0"], True),
    ("pools", [PY, EXP, "pools", "xd0"], True),
    ("rf", [PY, EXP, "rf", "xd0"], False),
    ("nearest", [PY, EXP, "nearest", "xd0"], False),
    ("nearest_new", [PY, EXP, "nearest_new", "xd0"], False),
    ("downstream_NASA", [PY, EXP, "downstream", "xd0", "NASA"], False),
    ("downstream_ESA", [PY, EXP, "downstream", "xd0", "ESA"], False),
    ("cnn", [PY, EXP, "cnn", "xd0"], False),
    ("report", [PY, EXP, "report", "xd0"], False),
    ("simcheck_export", [PY, SIMCHECK, "export", "1"], False),
    ("simcheck_matlab", [r"C:\Program Files\MATLAB\R2026a\bin\matlab.exe", "-batch", MATLAB_CMD], False),
    ("simcheck_compare", [PY, SIMCHECK, "compare"], False),
]


def keep_awake():
    """Prevent the system from sleeping during the run."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def state(line):
    """Append a timestamped line to the run state file."""
    with open(os.path.join(LOGS, "overnight_state.txt"), "a", encoding="utf-8", newline="\n") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + " " + line + "\n")


def main():
    """Run retraining, evaluation and Simulink check of division 0 in sequence."""
    os.makedirs(LOGS, exist_ok=True)
    keep_awake()
    state("start")
    for name, cmd, required in STEPS:
        t0 = time.time()
        state(f"{name} started")
        with open(os.path.join(LOGS, f"{name}.log"), "w", encoding="utf-8", newline="\n") as log:
            rc = subprocess.call(cmd, cwd=BS, stdout=log, stderr=subprocess.STDOUT)
        state(f"{name} ended with code {rc} after {(time.time() - t0) / 60:.1f} min")
        if rc != 0 and required:
            state("stopped: a required step failed")
            return
    state("done")


if __name__ == "__main__":
    main()
