"""
Sequential run of the evaluation of the filtered segments and of their Simulink check.

Only one GPU or MATLAB step runs at a time. Logs go to
cross_domain_retrain/logs_filtered, the state of the run to filtered_state.txt in
the same folder.

Usage: python run_filtered.py
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
LOGS = os.path.join(BS, "cross_domain_retrain", "logs_filtered")
FP = os.path.join(HERE, "filtered_pools.py")
SIMCHECK = os.path.join(HERE, "simcheck_med5.py")
SIM = os.path.join(BS, "simulink")
PY = sys.executable
CLASSES = ("Bias", "Erratic_Behavior", "Spikes")
MATLAB_CMD = ("addpath('{sim}'); for c = {{{cls}}}, run_nasa_injection_set(c{{1}}); end"
              .format(sim=SIM, cls=", ".join(f"'xd0_med5_{c}'" for c in CLASSES)))

# (name, command, stop the run on failure)
STEPS = [("make", [PY, FP, "make"], True)]
for _tag in ("xd0_med5", "ch0_med5"):
    STEPS += [(f"rf_{_tag}", [PY, FP, "rf", _tag], False),
              (f"nearest_{_tag}", [PY, FP, "nearest", _tag], False),
              (f"downstream_{_tag}", [PY, FP, "downstream", _tag], False)]
for _tag in ("xd0_med5", "ch0_med5"):
    STEPS.append((f"cnn_{_tag}", [PY, FP, "cnn", _tag], False))
STEPS += [
    ("report", [PY, FP, "report"], False),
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
    with open(os.path.join(LOGS, "filtered_state.txt"), "a", encoding="utf-8", newline="\n") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + " " + line + "\n")


def main():
    """Run the evaluation and Simulink check of the filtered segments in sequence."""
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
