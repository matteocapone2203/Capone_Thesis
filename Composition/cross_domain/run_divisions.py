"""
Sequential run of the cross-domain retraining of splits 1 and 2, with evaluation and Simulink check.

The steps of run_overnight.py are repeated for each tag in TAGS, one tag after the
other, so that only one GPU or MATLAB step runs at a time. Every step writes its log
in cross_domain_retrain/logs_divisions; the state of the run is kept in
cross_domain_retrain/logs_divisions/divisions_state.txt. A failed required step
stops the remaining steps of that tag; the next tag still runs.

Usage: python run_divisions.py
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
LOGS = os.path.join(BS, "cross_domain_retrain", "logs_divisions")
EXP = os.path.join(BS, "exp49_cross_domain.py")
SIMCHECK = os.path.join(HERE, "simcheck_xd.py")
SIM = os.path.join(BS, "simulink")
MATLAB = r"C:\Program Files\MATLAB\R2026a\bin\matlab.exe"
PY = sys.executable
CLASSES = ("Bias", "Drifting", "Erratic_Behavior", "Spikes")
TAGS = ("xd1", "xd2")


def steps(tag):
    """(name, command, stop the remaining steps of the tag on failure)"""
    matlab_cmd = ("addpath('{sim}'); for c = {{{cls}}}, run_nasa_injection_set(c{{1}}); end"
                  .format(sim=SIM, cls=", ".join(f"'{tag}_{c}'" for c in CLASSES)))
    return [
        ("selfcheck", [PY, EXP, "selfcheck", tag], True),
        ("train", [PY, EXP, "train", tag], True),
        ("pools", [PY, EXP, "pools", tag], True),
        ("rf", [PY, EXP, "rf", tag], False),
        ("nearest", [PY, EXP, "nearest", tag], False),
        ("nearest_new", [PY, EXP, "nearest_new", tag], False),
        ("downstream_NASA", [PY, EXP, "downstream", tag, "NASA"], False),
        ("downstream_ESA", [PY, EXP, "downstream", tag, "ESA"], False),
        ("cnn", [PY, EXP, "cnn", tag], False),
        ("report", [PY, EXP, "report", tag], False),
        ("simcheck_export", [PY, SIMCHECK, tag, "export", "1"], False),
        ("simcheck_matlab", [MATLAB, "-batch", matlab_cmd], False),
        ("simcheck_compare", [PY, SIMCHECK, tag, "compare"], False),
    ]


def keep_awake():
    """Prevent the system from sleeping during the run."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def state(line):
    """Append a timestamped line to the run state file."""
    with open(os.path.join(LOGS, "divisions_state.txt"), "a", encoding="utf-8", newline="\n") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + " " + line + "\n")


def main():
    """Run retraining, evaluation and Simulink check of divisions 1 and 2 in sequence."""
    os.makedirs(LOGS, exist_ok=True)
    keep_awake()
    state("start")
    for tag in TAGS:
        for name, cmd, required in steps(tag):
            t0 = time.time()
            state(f"{tag} {name} started")
            with open(os.path.join(LOGS, f"{tag}_{name}.log"), "w", encoding="utf-8", newline="\n") as log:
                rc = subprocess.call(cmd, cwd=BS, stdout=log, stderr=subprocess.STDOUT)
            state(f"{tag} {name} ended with code {rc} after {(time.time() - t0) / 60:.1f} min")
            if rc != 0 and required:
                state(f"{tag} stopped: a required step failed")
                break
    state("done")


if __name__ == "__main__":
    main()
