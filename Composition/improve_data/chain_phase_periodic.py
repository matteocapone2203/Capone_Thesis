"""
Phase-preserving residual noise for the periodic source windows only, on top of the
composition with the toggles on a fixed level. Exploratory, fitting half only.

Motivation: in the source channels with a fitted periodic component (channel_41,
channel_43 and channel_44, period of about 103 samples; channel_73, period 4) the
chain adds a sinusoid with a random phase to blocks of the calm residual, and toggles
of about half the window range on top. The real residual is not a pure sinusoid: its
harmonics stay locked to the fundamental and keep the window inside its range. With
the real slow part, the sinusoid and the calm blocks alone widen the range from 1.0 to
1.3-1.5, and the toggles to 1.5-2.1; the normalized standard deviation falls from
about 0.21 to about 0.12 and the kurtosis rises from about 1.8 to about 2.8.

Change: for a source window with a fitted periodic component, the noise is the
phase-preserving block bootstrap of its whole residual (background_variants.phase_noise:
every block starts at the point of the period that matches its output position), and
the fitted sinusoid, toggles and isolated impulses are not added again because the
residual already contains them. Every other source window keeps the chain in use.
background_variants.py is not modified: its texture function is wrapped.

Outputs (new names, improve_data/results/phase_periodic):
  phper_windows_<variant>_day<d>.npz, phper_day<d>.csv, phper_extra_day<d>.csv
Usage: python chain_phase_periodic.py <day>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_toggle_level as CTL  # noqa: E402

CDG = CTL.CDG
BV, SC = CDG.BV, CDG.SC
OUT = os.path.join(HERE, "results", "phase_periodic")
# name: (gain near, gain far, decay scale, moving-mean span of the toggle level)
VARIANTS = {"phper_flat050": (0.5, 0.5, 3.0, 201)}
_ORIG = {}


def texture_phase_periodic(z, src, j, rng, share, opt):
    """background_variants.texture with the phase-preserving residual for periodic source windows."""
    tex = src["tex"][j]
    per_a = float(tex[SC.PARAMS.index("per_a")])
    per_p = float(tex[SC.PARAMS.index("per_p")])
    if per_a > 0 and per_p > 0:
        opt = {**opt, "noise": "phase"}
    return _ORIG["texture"](z, src, j, rng, share, opt)


def init_worker(run_path, params):
    """Initialize a worker with the phase-preserving texture for periodic sources."""
    CTL.init_worker(run_path, params)
    if "texture" not in _ORIG:
        _ORIG["texture"] = BV.texture
    BV.texture = texture_phase_periodic


if __name__ == "__main__":
    args = sys.argv[1:]
    os.makedirs(OUT, exist_ok=True)
    CDG.OUT = OUT
    CDG.VARIANTS = VARIANTS
    CDG.init_worker = init_worker
    names = list(VARIANTS)
    CDG.main(int(args[0]), names)
    for f in os.listdir(OUT):
        if f.startswith("distgain_"):
            dst = os.path.join(OUT, "phper_" + f[len("distgain_"):])
            if not os.path.exists(dst):
                os.replace(os.path.join(OUT, f), dst)
