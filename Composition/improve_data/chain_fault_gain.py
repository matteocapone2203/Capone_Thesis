"""
Amplitude of the placed fault shapes, selected on the fitting half. Exploratory: the
held-out half is not used, and any adoption alters the fault amplitude.

Motivation (diag_amplitude_raw.py, coverage check): in raw units and at the same share
of the window covered by the interval, the real labeled windows of the fitting half
widen the inner spread of the window far more than the composed ones. With 5 to 20
percent of the window inside the interval, the 5th to 95th percentile spread is 3.25
times the nominal one in the real windows and 1.31 times in the composed ones; with 20
to 50 percent, the 25th to 75th percentile spread is 2.99 against 1.08 times. The real
fault moves the signal to another level for a part of the window, the composed fault
stays close to the background. The placed shape spans a median of 0.18 of the scale of
the real window that held the event, the real fault spans most of it.

Here the composition in use (chain_distance_gain, slow-part gain 0.5) is kept and only
the shapes are rescaled before they are placed:
  factor k      every shape multiplied by k
  unit          every shape divided by the median range of its window-length stretches,
                so that one window of fault spans the scale of the real event window
                (factor capped at CAP)
Every random draw is unchanged, so the variants differ only in the fault amplitude.

Measures, real reference and outputs as in chain_distance_gain.py (new names in
improve_data/results/faultgain).
Usage: python chain_fault_gain.py <day> [variant,variant,...]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_distance_gain as CDG  # noqa: E402

FD, SB, SC, BV, HS, W, EP = CDG.FD, CDG.SB, CDG.SC, CDG.BV, CDG.HS, CDG.W, CDG.EP
OUT = os.path.join(HERE, "results", "faultgain")
CAP = 10.0
# name: (gain near, gain far, decay scale, fault amplitude rule)
VARIANTS = {
    "amp2_flat050": (0.5, 0.5, 3.0, 2.0),
    "amp3_flat050": (0.5, 0.5, 3.0, 3.0),
    "unit_flat050": (0.5, 0.5, 3.0, "unit"),
}
_ORIG_COMPOSE = CDG.compose


def window_ptp(sh):
    """Median range of the window-length stretches of a shape."""
    k = min(len(sh), SC.WINDOW)
    w = [np.ptp(sh[a:a + k]) for a in range(0, len(sh) - k + 1, max(1, k // 2))]
    return float(np.median(w))


def rescale(tasks, rule):
    """Rescale the placed fault shapes of every task with the rule of the variant."""
    for t in tasks:
        out = []
        for sh in t["shapes"]:
            sh = np.asarray(sh, dtype=np.float64)
            if rule == "unit":
                f = min(1.0 / max(window_ptp(sh), 1e-12), CAP)
            else:
                f = float(rule)
            out.append(sh * f)
        t["shapes"] = out


def compose_amp(tasks, run_path, name, log):
    """Compose the streams after rescaling the fault shapes."""
    rescale(tasks, VARIANTS[name][3])
    return _ORIG_COMPOSE(tasks, run_path, name, log)


def init_worker(run_path, params):
    """Initialize a worker with the gain parameters and the distance-gain stream."""
    SB.init(run_path)
    CDG._P["params"] = params[:3]
    SC.stream = CDG.stream_dist


if __name__ == "__main__":
    args = sys.argv[1:]
    CDG.OUT = OUT
    CDG.VARIANTS = VARIANTS
    CDG.init_worker = init_worker
    CDG.compose = compose_amp
    names = args[1].split(",") if len(args) > 1 else list(VARIANTS)
    CDG.main(int(args[0]), names)
    # Rename the outputs so that they never collide with the distance-gain files.
    for f in os.listdir(OUT):
        if f.startswith("distgain_"):
            dst = os.path.join(OUT, "faultgain_" + f[len("distgain_"):])
            if os.path.exists(dst):
                stem, ext = os.path.splitext(dst)
                dst = stem + "_" + "_".join(names) + ext
            if not os.path.exists(dst):
                os.replace(os.path.join(OUT, f), dst)
    pd.set_option("display.width", 200)
