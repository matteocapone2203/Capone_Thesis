"""Tennessee Eastman (Rieth et al. 2017): reduced copies of the testing files.

Source (read only): Datasets_Esterni/TennesseeEastman_Rieth/*.RData.
The testing runs last 960 samples (3 min each, 48 h); the fault is introduced after 8 h, that is
from the 161st sample. Only the first runs of each fault are kept, read with row limits so that the
4 GB file is never loaded at once.
Output: cache/tep_faulty_testing.npz and cache/tep_faultfree_testing.npz (float32 arrays
runs x samples x variables, with fault numbers, run numbers and variable names).
"""
import os
import sys

import numpy as np
import pyreadr

from new_common import CACHE, EXT

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SRC = os.path.join(EXT, "TennesseeEastman_Rieth")
N_SAMPLES = 960
RUNS_FAULTY = 10
RUNS_FREE = 50
N_RUNS_FILE = 500


def read_block(path, offset, limit):
    """Read a block of rows of an RData file."""
    res = pyreadr.read_r(path, row_offset=offset, row_limit=limit)
    return next(iter(res.values()))


def main():
    # Fault-free testing: the first RUNS_FREE runs.
    """Write reduced copies of the fault-free and faulty testing files."""
    df = read_block(os.path.join(SRC, "TEP_FaultFree_Testing.RData"), 0, RUNS_FREE * N_SAMPLES)
    names = [c for c in df.columns if c.startswith(("xmeas", "xmv"))]
    assert (df["sample"].to_numpy()[:N_SAMPLES] == np.arange(1, N_SAMPLES + 1)).all()
    free = df[names].to_numpy(np.float32).reshape(RUNS_FREE, N_SAMPLES, len(names))
    np.savez_compressed(os.path.join(CACHE, "tep_faultfree_testing.npz"), X=free,
                        run=df["simulationRun"].to_numpy()[::N_SAMPLES], names=np.array(names))
    print("fault-free", free.shape, flush=True)

    # The faulty file is ordered by run, then by fault: the first RUNS_FAULTY runs of all 20 faults
    # are its first rows.
    df = read_block(os.path.join(SRC, "TEP_Faulty_Testing.RData"), 0, RUNS_FAULTY * 20 * N_SAMPLES)
    df = df.sort_values(["faultNumber", "simulationRun", "sample"], kind="stable")
    n = len(df) // N_SAMPLES
    assert (df["sample"].to_numpy().reshape(n, N_SAMPLES) == np.arange(1, N_SAMPLES + 1)).all()
    X = df[names].to_numpy(np.float32).reshape(n, N_SAMPLES, len(names))
    faults = df["faultNumber"].to_numpy()[::N_SAMPLES]
    runs = df["simulationRun"].to_numpy()[::N_SAMPLES]
    print("faulty", X.shape, "faults", np.unique(faults), "runs", np.unique(runs), flush=True)
    np.savez_compressed(os.path.join(CACHE, "tep_faulty_testing.npz"), X=X, fault=faults, run=runs,
                        names=np.array(names))


if __name__ == "__main__":
    main()
