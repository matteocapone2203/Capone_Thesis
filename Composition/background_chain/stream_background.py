"""
Streams of the incident plans with generated marks (beta-duration variant) with
the corrected background of background_variants.py.

Runs generated_stream/generated_streams.py (hybrid/hybrid_streams.main) with the
same plans, pairing, shapes and seeds; only the background composition of
stream_compose.stream changes, through a replacement installed in the workers:
  down toggles   amplitude of the down toggles with negative sign
  channel grid   converter step and origin fixed per channel (tc_q, tc_qoff)
  shaping        channel shaping filter of background_variants.shaping_fir on
                 the satellite signal, fitted on fitting windows of the source
The source channel is the fitting partner of the plan, as in the stream it
replaces, because the raw scale and steps of the placed shapes belong to it; the
group-matched source of background_variants.py is therefore not used here.
These are Python emulations: the Simulink chain is not changed, and the
shaping filter would be a new block of a renamed copy of tc_chain.slx.

Outputs (new names, background_chain/results/streams):
hybrid_stream_*_generated_marks_betad_bgfix<day tag>.*

Usage: python stream_background.py [smoke] [run.mat]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "generated_stream"))
import background_variants as BV  # noqa: E402
import generated_streams as GS  # noqa: E402

HS = GS.HS
SC = BV.SC
OUT = os.path.join(HERE, "results", "streams")
PREFIX = "generated_betad"
LAYER = "generated_marks_betad_bgfix"
OPT = dict(crossfade=True, texture="owned", impulses=1.0, down_sign=-1.0, grid=True, shaping=True)


def stream_bg(task, rng):
    """stream_compose.stream with the corrected background (down toggles, channel grid, shaping filter)."""
    st = task["starts"].astype(int)
    n, length = len(st), int(st[-1]) + SC.WINDOW
    src = SC._G["src"][task["source"]]
    nf = len(src["level"])
    j = np.concatenate([(rng.integers(nf) + np.arange(SC.BLOCK_W)) % nf
                        for _ in range(int(np.ceil(n / SC.BLOCK_W)))])[:n]
    sat = SC.satellite(length, rng).astype(np.float64)
    sat = BV.fftconvolve(sat, BV.shaping_fir(task["source"]), mode="same")
    y = np.zeros(length)
    wt = np.zeros(length, dtype=np.float32)
    for k in range(n):
        ov_prev = max(0, st[k - 1] + SC.WINDOW - st[k]) if k else 0
        ov_next = max(0, st[k] + SC.WINDOW - st[k + 1]) if k + 1 < n else 0
        ramp = np.ones(SC.WINDOW)
        if ov_prev:
            ramp[:ov_prev] = np.minimum(ramp[:ov_prev], (np.arange(ov_prev) + 0.5) / ov_prev)
        if ov_next:
            ramp[SC.WINDOW - ov_next:] = np.minimum(ramp[SC.WINDOW - ov_next:],
                                                    1.0 - (np.arange(ov_next) + 0.5) / ov_next)
        y[st[k]:st[k] + SC.WINDOW] += ramp * SC.background(src, j[k], sat[st[k]:st[k] + SC.WINDOW])
        wt[st[k]:st[k] + SC.WINDOW] += ramp
    del sat
    cov = wt > 0
    y[cov] /= wt[cov]
    if not cov.all():
        y[~cov] = np.interp(np.flatnonzero(~cov), np.flatnonzero(cov), y[cov])
    del wt
    _, sc, jl, jr = SC._G["marks"].get(task["source"], (None,) * 4)
    for e, (u0, u1, i) in enumerate(zip(task["u0"], task["u1"], task["src"])):
        a, _ = SC.span(u0, u1, length)
        SC.place(y, a, task["shapes"][e] * sc[i], jl[i], jr[i], True, True)
    lb = np.array([(st[k] + st[k - 1] + SC.WINDOW) // 2 if k and st[k] < st[k - 1] + SC.WINDOW else st[k]
                   for k in range(n)])
    rb = np.array([lb[k + 1] if k + 1 < n and st[k + 1] < st[k] + SC.WINDOW else st[k] + SC.WINDOW
                   for k in range(n)])
    for k in range(n):
        if rb[k] <= lb[k]:
            continue
        z = (y[lb[k]:rb[k]] - src["raw_min"][j[k]]) / src["scale"][j[k]]
        z = BV.texture(z, src, j[k], rng, (rb[k] - lb[k]) / SC.WINDOW, OPT)
        y[lb[k]:rb[k]] = src["raw_min"][j[k]] + src["scale"][j[k]] * z
    return SC.windows_out(y, st)


def init(run_path):
    """Worker state of hybrid_streams.init plus the channel grid of background_variants.init and the new stream."""
    BV.init(run_path)
    SC._G["marks"] = HS.positional_marks()
    SC.windows_out = HS.windows_out_saving
    SC.stream = stream_bg


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    GS.PREFIX = PREFIX
    HS.OUT = OUT
    HS.hybrid_tasks = GS.generated_tasks
    HS.init = init
    args = sys.argv[1:]
    smoke = bool(args) and args[0] == "smoke"
    args = args[1:] if smoke else args
    HS.main(LAYER, args[0] if args else SC.RUN, smoke)
