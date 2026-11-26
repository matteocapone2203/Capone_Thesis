"""
Converter grid of the channel applied to every source window, selected on the fitting half.
Exploratory: the held-out half is not used.

Motivation: the chain rounds a composed window on the converter grid of its source
channel (background_variants.texture, option "grid") only when the step fitted on that
source window is positive. In channel_71, channel_72 and channel_73 the raw values of
every window lie on one constant grid (spacing 0.0004573, 40 to 48 distinct values per
window), but the step fit returns zero in 92% to 100% of the windows, so the composed
windows of the fitting channels that draw their background from these sources have
2000 to 3000 distinct values against 7 to 48 in the real windows. The same happens in
the few windows with a zero fitted step of channels that are otherwise quantized.

Correction: for every source channel whose raw spacing is the same in all sampled
windows (relative spread below 1%), the channel step is that spacing and the grid is
applied to all its windows, including those with a zero fitted step. Channels with an
irregular spacing and windows with a positive fitted step are unchanged; every random
draw follows the same seeds as the composition in use (chain_distance_gain, slow-part
gain 0.5), since with the grid option the internal quantizer draws nothing.

Measures, real reference and outputs as in chain_distance_gain.py (new names in
improve_data/results/channel_grid).
Usage: python chain_channel_grid.py <day> [variant,variant,...]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_distance_gain as CDG  # noqa: E402

FD, SB, SC, BV, HS, W, EP = CDG.FD, CDG.SB, CDG.SC, CDG.BV, CDG.HS, CDG.W, CDG.EP
OUT = os.path.join(HERE, "results", "channel_grid")
# name: (gain near, gain far, decay scale)
VARIANTS = {
    "chgrid_flat050": (0.5, 0.5, 3.0),
}
SAMPLED = 20
TOL = 0.01
_S = {}


def raw_spacing(x):
    """Median of the smallest spacings between the distinct raw values of one window."""
    u = np.unique(np.round(x, 12))
    if len(u) < 2:
        return np.nan
    d = np.diff(u)
    d = d[d > 1e-9 * max(float(np.abs(x).max()), 1e-12)]
    if not len(d):
        return np.nan
    return float(np.median(d[d <= 1.5 * d.min()]))


def channel_steps():
    """Constant converter step of every source channel, from SAMPLED windows; zero when the spacing varies."""
    rows = []
    for c in sorted(SC._G["src"]):
        src = SC._G["src"][c]
        n = len(src["files"])
        rng = np.random.default_rng([7, sum(map(ord, c))])
        sp = []
        for j in rng.choice(n, min(SAMPLED, n), replace=False):
            x = src["raw_min"][j] + src["scale"][j] * np.nan_to_num(np.load(src["files"][j]).astype(np.float64).ravel())
            sp.append(raw_spacing(x))
        sp = np.array(sp)
        step = 0.0
        if len(sp) and np.isfinite(sp).all():
            lo, hi = np.percentile(sp, [10, 90])
            if lo > 0 and hi / lo - 1.0 < TOL:
                step = float(np.median(sp))
        src["qstep"] = step
        added = False
        if step > 0 and not src.get("qraw", 0.0) > 0:
            src["qraw"] = step
            src["qorigin"] = float(src["raw_min"][0])
            added = True
        iq = SC.PARAMS.index("q")
        zero = int(sum(1 for j in range(n) if not float(src["tex"][j][iq]) > 0))
        rows.append(dict(channel=c, step=step, qraw=src.get("qraw", 0.0), added=added, windows=n, zero_step=zero))
    return pd.DataFrame(rows)


def texture_channel_grid(z, src, j, rng, share, opt):
    """background_variants.texture with the channel grid also on windows whose fitted step is zero."""
    iq = SC.PARAMS.index("q")
    if opt.get("grid", False) and not float(src["tex"][j][iq]) > 0 and src.get("qstep", 0.0) > 0:
        tex = np.array(src["tex"][j], dtype=np.float64).copy()
        # Positive marker: the grid of the channel is applied after the chain (step qraw).
        tex[iq] = 1e-12
        src = {**src, "tex": {j: tex}}
    return _S["texture"](z, src, j, rng, share, opt)


def init_worker(run_path, params):
    """Initialize a worker with the converter grid of each channel."""
    SB.init(run_path)
    CDG._P["params"] = params[:3]
    steps = channel_steps()
    if not _S.get("logged"):
        os.makedirs(OUT, exist_ok=True)
        path = os.path.join(OUT, "channel_steps.csv")
        if not os.path.exists(path):
            steps.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        _S["logged"] = True
    _S["texture"] = BV.texture
    BV.texture = texture_channel_grid
    SC.stream = CDG.stream_dist


if __name__ == "__main__":
    args = sys.argv[1:]
    CDG.OUT = OUT
    CDG.VARIANTS = VARIANTS
    CDG.init_worker = init_worker
    names = args[1].split(",") if len(args) > 1 else list(VARIANTS)
    CDG.main(int(args[0]), names)
    # Rename the outputs so that they never collide with the distance-gain files.
    for f in os.listdir(OUT):
        if f.startswith("distgain_"):
            dst = os.path.join(OUT, "chgrid_" + f[len("distgain_"):])
            if os.path.exists(dst):
                stem, ext = os.path.splitext(dst)
                dst = stem + "_" + "_".join(names) + ext
            if not os.path.exists(dst):
                os.replace(os.path.join(OUT, f), dst)
    pd.set_option("display.width", 200)
