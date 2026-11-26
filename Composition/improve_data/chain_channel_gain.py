"""
Slow-part gain per source channel instead of one gain for every channel, on top of the
composition with the toggles on a fixed level. Exploratory, fitting half only.

Motivation: with one gain of 0.5 for every channel, the slow variation inside the
nominal windows (standard deviation of a 201-sample centered moving mean of the
normalized window) is about half the real one in the source channels whose windows are
dominated by fast wide noise (channel_41, channel_43, channel_70 to channel_74), while
it is 1.3 to 1.6 times the real one in channel_13, channel_19, channel_29 and channel_30.
In the first group the composed windows have a narrower bulk than every real window of
the source (standard deviation AUC 0.00 to 0.05).

Change: the gain of the deviation term of each window is
    g_c = clip(0.5 * s_real_c / s_comp_c, GAIN_MIN, GAIN_MAX)
where s_real_c is the median slow variation of the real nominal fitting windows of
source c and s_comp_c the same median for the composed nominal windows built from
source c with gain 0.5 and the toggles on a fixed level (day 1). Only real windows of
the source channels enter the gain; the clean downstream test scores each fold on the
real windows of the channels whose sources lie in the other fold. Sources without slow
variation keep 0.5. Every random draw follows the seeds of the composition in use.

Outputs (new names, improve_data/results/channel_gain):
  chgain_gains.csv, chgain_windows_<variant>_day<d>.npz, chgain_day<d>.csv,
  chgain_extra_day<d>.csv, chgain_run_day<d>.log
Usage: python chain_channel_gain.py gains
       python chain_channel_gain.py <day>
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_toggle_level as CTL  # noqa: E402

CDG = CTL.CDG
FD, W = CDG.FD, CDG.W
OUT = os.path.join(HERE, "results", "channel_gain")
GAINS = os.path.join(OUT, "chgain_gains.csv")
CALIBRATION = os.path.join(HERE, "results", "toggle_level", "toglvl_windows_toglvl201_flat050_day1.npz")
MAPPING = os.path.join(HERE, "results", "fitdown", "fitdown_mapping.csv")
GAIN_MIN, GAIN_MAX, SPAN = 0.25, 1.0, 201
# name: (unused near gain, unused far gain, unused scale, moving-mean span of the toggle level)
VARIANTS = {"chgain025_100": (0.5, 0.5, 3.0, 201)}
_G = {}


def slow_variation(x):
    """Standard deviation of the centered moving mean over SPAN samples, per window."""
    m = uniform_filter1d(np.asarray(x, dtype=np.float64), SPAN, axis=1, mode="nearest")
    return m[:, SPAN // 2:-(SPAN // 2)].std(axis=1)


def fit_gains():
    """Fit one slow-part gain per source channel on the fitting half."""
    mp = pd.read_csv(MAPPING).set_index("channel")
    Xr, yr, rows_r = W.real_windows(FD.fitting_channels(), "fitting")
    rch = np.array([q["channel"] for q in rows_r])
    sr = slow_variation(Xr[yr == 0])
    rc = rch[yr == 0]
    g = np.load(CALIBRATION)
    m = g["label"] == 0
    sg, cg = slow_variation(g["x"][m]), g["channel"].astype(str)[m]
    rows = []
    for t in sorted(set(cg)):
        s = mp.source[t]
        a, b = sg[cg == t], sr[rc == s]
        s_comp = float(np.median(a)) if len(a) else 0.0
        s_real = float(np.median(b)) if len(b) else 0.0
        gain = 0.5 if s_comp <= 1e-6 or s_real <= 1e-6 else float(np.clip(0.5 * s_real / s_comp, GAIN_MIN, GAIN_MAX))
        rows.append(dict(source=s, target=t, slow_real=s_real, slow_composed=s_comp, gain=gain))
    d = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(GAINS, index=False, encoding="utf-8", lineterminator="\n")
    return d


def gains_per_source(task):
    """Slow-part gain of every window of a task, from its source channel."""
    return np.full(len(task["starts"]), _G["gain"].get(task["source"], 0.5))


def init_worker(run_path, params):
    """Initialize a worker with the per-source gains."""
    CTL.init_worker(run_path, params)
    _G["gain"] = pd.read_csv(GAINS).set_index("source").gain.to_dict()
    CDG.gains = gains_per_source


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "gains":
        d = fit_gains()
        pd.set_option("display.width", 200)
        print(d.round(4).to_string(index=False))
        print("median gain", round(float(d.gain.median()), 3))
        sys.exit(0)
    CDG.OUT = OUT
    CDG.VARIANTS = VARIANTS
    CDG.init_worker = init_worker
    names = list(VARIANTS)
    CDG.main(int(args[0]), names)
    for f in os.listdir(OUT):
        if f.startswith("distgain_"):
            dst = os.path.join(OUT, "chgain_" + f[len("distgain_"):])
            if not os.path.exists(dst):
                os.replace(os.path.join(OUT, f), dst)
