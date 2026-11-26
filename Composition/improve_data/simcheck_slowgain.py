"""
Python-Simulink check of the gain on the Simulink slow part (chain_gain_choice.py).

The gain g multiplies the deviation term of the per-window background of
stream_compose.background,
    raw_min + scale * (level + slope * t + g * dev * unit(chunk)),
where chunk is the shaped satellite signal of the window. The acquisition chain,
the shaping filter and every other step of the corrected background
(adopted_stream_background.py) are unchanged.

Two parts, same seed and day run as background_chain/simcheck_background.py:
  slow-part gain  the first windows of the first held-out channels are captured
                  while the background is composed; the normalized trend
                  (level + slope * t), the unit deviation unit(chunk) and the
                  product g * dev are passed to tc_slowgain_bg.slx (new model:
                  two From Workspace blocks, a Gain block with tc_gd, a Sum,
                  To Workspace) and its output must equal the Python term
  chain           simcheck_background.export / compare run unchanged on the
                  streams composed with the gain: 30 owned parts through
                  tc_chain_bg.slx and 10 filter segments through tc_shaping_bg.slx
                  (existing models, not modified)

New names: improve_data/sim_slowgain/ (inputs and outputs of MATLAB),
improve_data/results/simcheck_slowgain/ (parts table and summary JSON).

Usage: python simcheck_slowgain.py export <gain>
       MATLAB: simcheck_slowgain_run (folder improve_data)
       python simcheck_slowgain.py compare <gain>
"""
import json
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import simcheck_background as CB  # noqa: E402

SB, BV, SC = CB.SB, CB.BV, CB.SC
SIM = os.path.join(HERE, "sim_slowgain")
OUT = os.path.join(HERE, "results", "simcheck_slowgain")
GAIN_WINDOWS = 12
CB.SIM = SIM
CB.OUT = OUT
_INIT = SB.init


def make_background(gain, rec=None):
    """stream_compose.background with gain on the deviation term; rec collects the first windows."""
    def background(src, j, chunk):
        """Background with the slow part scaled by the gain, recorded for the check."""
        t = np.arange(len(chunk))
        trend = src["level"][j] + src["slope"][j] * t
        u = SC.unit(chunk)
        gd = gain * src["dev"][j]
        if rec is not None and len(rec) < GAIN_WINDOWS:
            rec.append(dict(trend=trend.copy(), u=u.copy(), gd=float(gd), z=trend + gd * u))
        return src["raw_min"][j] + src["scale"][j] * (trend + gd * u)
    return background


def export(gain):
    """Export the windows with the given slow-part gain for the Simulink run."""
    os.makedirs(SIM, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    rec = []

    def init(run_path):
        """Initialize the composition with the recording background."""
        _INIT(run_path)
        SC.background = make_background(gain, rec)

    SB.init = init
    CB.export()
    sio.savemat(os.path.join(SIM, "io_slowgain.mat"),
                dict(trend=np.array([r["trend"] for r in rec]), u=np.array([r["u"] for r in rec]),
                     gd=np.array([[r["gd"]] for r in rec]), gain=float(gain)))
    np.savez(os.path.join(SIM, "py_slowgain.npz"), z=np.array([r["z"] for r in rec]))
    print("slow-part gain windows exported:", len(rec), flush=True)


def compare(gain):
    """Compare the Python and Simulink windows of the slow-part gain."""
    CB.compare()
    py = np.load(os.path.join(SIM, "py_slowgain.npz"))["z"]
    so = sio.loadmat(os.path.join(SIM, "out_slowgain.mat"))["out"]
    err = np.abs(py - so)
    rel = err.max(axis=1) / np.maximum(np.abs(py).max(axis=1), 1e-12)
    with open(os.path.join(OUT, "simcheck_background.json"), encoding="utf-8") as f:
        chain = json.load(f)
    res = dict(gain=float(gain), gain_windows=int(len(py)), gain_max_abs_error=float(err.max()),
               gain_max_relative_error=float(rel.max()), chain=chain)
    with open(os.path.join(OUT, "simcheck_slowgain.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "chain"}, indent=1), flush=True)


if __name__ == "__main__":
    {"export": export, "compare": compare}[sys.argv[1]](float(sys.argv[2]))
