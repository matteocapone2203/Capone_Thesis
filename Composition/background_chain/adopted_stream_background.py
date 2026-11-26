"""
Background in use for the long streams (adopted on 2026-11-12, after the
Simulink check of simcheck_background.py).

The background of the long streams is the composition of stream_compose.stream
(Simulink satellite signal, source windows of the fitting partner, cross-faded
windows, acquisition chain on the owned parts) with three corrections, all of
them parameters of the existing chain or a fixed filter before it:
  down toggles   amplitude of the down toggles with negative sign
                 (tc_amp_dn = -|amp_dn| in tc_chain.slx)
  channel grid   converter step and origin fixed per channel, expressed per
                 window as tc_q and tc_qoff
  shaping        zero-phase FIR filter per source channel on the satellite
                 signal (background_variants.shaping_fir; Simulink model
                 tc_shaping_bg.slx, causal FIR with the input shifted by half
                 its length)
The source channel stays the fitting partner of the incident plan, because the
raw scale of the placed shapes belongs to it.

Simulink check (results/simcheck_background.json): 30 owned parts of 8
held-out channels, day run 1, seed 0, through tc_chain_bg.slx (renamed copy of
the chain): largest absolute difference 0 with the toggle states of Simulink;
10 filter segments through tc_shaping_bg.slx: largest relative difference
1.8e-14.

Not covered here: the windows of the generator in use (adopted.py and its
banks); the down-toggle sign of its ESA banks is corrected separately in
adopted_esa_bank_sign.py. adopted.py, stream_compose.py and tc_core.py are not
modified.

Usage, inside a stream script after the plan and shapes are built:
    import adopted_stream_background as ASB
    ASB.install(hybrid_streams_module)   # worker init with the corrected background
Entry points that already use this background: stream_background.py (generated
incidents, layer suffix _bgfix) and stream_background_copied.py (copied
incidents, layer suffix _bgfix).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stream_background as SB  # noqa: E402

OPT = dict(SB.OPT)
LAYER_SUFFIX = "_bgfix"
SIMULINK_CHAIN = "tc_chain_bg"
SIMULINK_SHAPING = "tc_shaping_bg"
CHECK = os.path.join(HERE, "results", "simcheck_background.json")


def install(hs):
    """Makes the worker initializer of the hybrid stream module `hs` compose with the corrected background."""
    hs.init = SB.init
    return hs


def stream(task, rng):
    """Background composition in use for one channel stream (stream_background.stream_bg)."""
    return SB.stream_bg(task, rng)


if __name__ == "__main__":
    print("corrected background options:", OPT)
    print("check file present:", os.path.exists(CHECK))
