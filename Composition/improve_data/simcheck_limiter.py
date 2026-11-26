"""
Python-Simulink check of the residual limiter (stream_limiter.py).

The chain before the limiter (slow-part gain, corrected acquisition chain, shaping
filter) is unchanged and was checked in simcheck_slowgain.py. The limiter adds three
stages after the chain output zt and before the channel grid:
    r = zt - z,   y = z + clip(r, lo, hi),   grid: qz * round((y - off) / qz) + off,
where z is the part before the chain and lo, hi are the LIMIT_Q and 1 - LIMIT_Q
quantiles of r in the part.

Full-length owned parts of the first held-out channels (seed 0, day run 1, same
tasks as background_chain/simcheck_background.py) are captured while the streams
are composed with the limiter; z, zt, the limits and the grid of each part are
passed to tc_limiter_bg.slx (new model built by build_tc_limiter_bg.m: two From
Workspace blocks, Sum, Saturation with tc_lo and tc_hi, Sum, Bias, Quantizer, Bias,
two To Workspace blocks). The limited part before the grid and the final part must
equal the Python values; parts without grid are compared before the grid only.

New names: improve_data/sim_limiter/ (inputs and outputs of MATLAB),
improve_data/results/simcheck_limiter/simcheck_limiter.json.

Usage: python simcheck_limiter.py export
       MATLAB: simcheck_limiter_run (folder improve_data)
       python simcheck_limiter.py compare
"""
import json
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import simcheck_background as CB  # noqa: E402
import stream_limiter as SL  # noqa: E402

SB, BV, SC = CB.SB, CB.BV, CB.SC
SIM = os.path.join(HERE, "sim_limiter")
OUT = os.path.join(HERE, "results", "simcheck_limiter")
PER_CHANNEL = 3
TOTAL = 24
MIN_NO_GRID = 4


class Enough(Exception):
    """Raised to stop the Simulink comparison once enough parts have been checked."""


def export():
    """Export the windows with the residual limiter for the Simulink run."""
    os.makedirs(SIM, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    tasks = CB.held_out_tasks()
    SL.init(SC.RUN)
    SC.windows_out = lambda y, st: None
    parts = []
    for t in tasks:
        if len(parts) >= TOTAL:
            break
        state = {"n": 0}

        def texture(z, src, j, rng, share, opt, t=t, state=state):
            """Texture stage with the limiter that records the selected windows."""
            y, st = SL.limited(z, src, j, rng, share, opt)
            if len(z) == SC.STRIDE and state["n"] < PER_CHANNEL and len(parts) < TOTAL:
                grid = st["qz"] > 0
                no_grid = sum(1 for p in parts if p["qz"] == 0)
                if grid or no_grid < MIN_NO_GRID:
                    lim = np.asarray(z, dtype=np.float64) + np.clip(st["zt"] - z, st["lo"], st["hi"])
                    parts.append(dict(channel=t["channel"], source=t["source"], j=int(j),
                                      z=np.array(z, dtype=np.float64), zt=st["zt"].copy(), lo=st["lo"], hi=st["hi"],
                                      qz=st["qz"], off=st["off"], lim=lim, py=y.copy()))
                    state["n"] += 1
            elif state["n"] >= PER_CHANNEL or len(parts) >= TOTAL:
                raise Enough
            return y

        BV.texture = texture
        try:
            SB.stream_bg(t, np.random.default_rng([t["seed"], t["key"], 1]))
        except Enough:
            pass
        finally:
            BV.texture = SL.texture
        print(f"{t['channel']:12s} parts {state['n']} total {len(parts)}", flush=True)
    has_grid = np.array([[1.0 if p["qz"] > 0 else 0.0] for p in parts])
    sio.savemat(os.path.join(SIM, "io_limiter.mat"),
                dict(z=np.array([p["z"] for p in parts]), zt=np.array([p["zt"] for p in parts]),
                     lo=np.array([[p["lo"]] for p in parts]), hi=np.array([[p["hi"]] for p in parts]),
                     qz=np.array([[p["qz"] if p["qz"] > 0 else 1.0] for p in parts]),
                     off=np.array([[p["off"]] for p in parts]), has_grid=has_grid))
    np.savez(os.path.join(SIM, "py_limiter.npz"), lim=np.array([p["lim"] for p in parts]),
             py=np.array([p["py"] for p in parts]), has_grid=has_grid.ravel(),
             meta=json.dumps([dict(channel=p["channel"], source=p["source"], j=p["j"], lo=p["lo"], hi=p["hi"],
                                   qz=p["qz"]) for p in parts]))
    print("exported", len(parts), "parts,", int(has_grid.sum()), "with grid", flush=True)


def compare():
    """Compare the Python and Simulink windows of the residual limiter."""
    py = np.load(os.path.join(SIM, "py_limiter.npz"))
    so = sio.loadmat(os.path.join(SIM, "out_limiter.mat"))
    meta = json.loads(str(py["meta"]))
    g = py["has_grid"] > 0
    err_lim = np.abs(py["lim"] - so["lim"]).max(axis=1)
    err_out = np.abs(py["py"] - so["out"]).max(axis=1)
    io = sio.loadmat(os.path.join(SIM, "io_limiter.mat"))
    clipped = (py["lim"] != io["zt"]).mean()
    res = dict(share_of_samples_limited=float(clipped),parts=int(len(meta)), channels=len({m["channel"] for m in meta}), parts_with_grid=int(g.sum()),
               limiter_max_abs_error=float(err_lim.max()),
               output_max_abs_error_grid_parts=float(err_out[g].max()) if g.any() else None,
               output_parts_exact=int((err_out[g] == 0).sum()) if g.any() else 0,
               output_samples_differing=int((np.abs(py["py"][g] - so["out"][g]) > 1e-12).sum()) if g.any() else 0,
               limit_q=SL.LIMIT_Q)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "simcheck_limiter.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    {"export": export, "compare": compare}[sys.argv[1]]()
