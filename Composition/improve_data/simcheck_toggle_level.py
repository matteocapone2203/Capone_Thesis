"""
Python-Simulink check of the toggles on a fixed level (chain_toggle_level.py, moving-mean
span 201 samples, composition in use with slow-part gain 0.5).

One stage changes with respect to the chain in use (simcheck_slowgain.py): inside the
texture of every owned part, the toggled samples are set to the local level of the
signal before the toggles plus the toggle amplitude,
    base = centered moving mean of y over SPAN samples (nearest-value padding),
    y1   = where(t_up > 0, base + amp_up, y),
    out  = where(t_dn > 0, base + amp_dn, y1),
with y the owned part after the calm noise and the periodic term, and t_up, t_dn the
Markov toggle trains drawn by tc_core.toggles. The calm noise, the impulses, the internal
quantizer, the crossfade, the acquisition chain and the grid are unchanged and were
checked in background_chain/simcheck_background.py and simcheck_slowgain.py.

Streams of the first fitting channels with planned intervals (day run 1, same tasks as
chain_toggle_level.py) are composed with a recording copy of the toggle stage; the copy
is first checked to give exactly the stream of the original function. For each stream
the owned parts with the most toggled samples are exported, with y padded by the
nearest value on both sides (HALF = (SPAN - 1) / 2 samples) and the toggle trains padded
with zeros, and passed to tc_toggle_level_bg.slx (new model built by
build_tc_toggle_level_bg.m: From Workspace y, Discrete FIR Filter with SPAN equal
coefficients 1 / SPAN, Bias amp_up, Bias amp_dn, Delay HALF on y and on the toggle
trains, two Switch blocks, To Workspace). The causal filter output at sample m + 2 HALF
is the centered moving mean at sample m. The Simulink outputs must equal the Python
values.

New names: improve_data/sim_toggle_level/ (inputs and outputs of MATLAB),
improve_data/results/simcheck_toggle_level/simcheck_toggle_level.json.

Usage: python simcheck_toggle_level.py export
       MATLAB: simcheck_toggle_level_run (folder improve_data)
       python simcheck_toggle_level.py compare
"""
import json
import os
import sys

import numpy as np
import scipy.io as sio
from scipy.ndimage import uniform_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, BS)
import chain_toggle_level as CTL  # noqa: E402

CDG = CTL.CDG
FD, SB, SC, BV, EP = CDG.FD, CDG.SB, CDG.SC, CDG.BV, CDG.EP
T = SC.T
SIM = os.path.join(HERE, "sim_toggle_level")
OUT = os.path.join(HERE, "results", "simcheck_toggle_level")
PARAMS = CTL.VARIANTS["toglvl201_flat050"]
SPAN = int(PARAMS[3])
HALF = (SPAN - 1) // 2
STREAMS = 8
PER_STREAM = 3
_REC = []


def apply_texture_record(slow, tex, rng):
    """chain_toggle_level.apply_texture_level that also records the inputs and outputs of the toggle stage."""
    n = len(slow)
    y = np.asarray(slow, dtype=np.float64) + tex["sigma"] * T.ar1(n, tex["phi"], rng)
    if tex.get("per_a", 0.0) > 0 and tex.get("per_p", 0.0) > 0:
        y = y + tex["per_a"] * np.sin(2 * np.pi * np.arange(n) / tex["per_p"] + rng.uniform(0, 2 * np.pi))
    rec = dict(y=y.copy(), t_up=np.zeros(n), t_dn=np.zeros(n), amp_up=0.0, amp_dn=0.0, absolute=False)
    base = None
    for key in ("up", "dn"):
        if tex[f"rho_{key}"] > 0 and tex[f"amp_{key}"] != 0:
            t = T.toggles(n, tex[f"rho_{key}"], tex[f"lam_{key}"], rng)
            if tex.get(f"abs_{key}", 0.0) > 0:
                y = np.where(t > 0, tex[f"lvl_{key}"], y)
                rec["absolute"] = True
            else:
                if base is None:
                    base = uniform_filter1d(y, size=CTL._S["span"], mode="nearest")
                y = np.where(t > 0, base + tex[f"amp_{key}"], y)
                rec[f"t_{key}"] = np.asarray(t, dtype=np.float64)
                rec[f"amp_{key}"] = float(tex[f"amp_{key}"])
    if base is not None:
        rec["base"] = base
        rec["out"] = y.copy()
        _REC.append(rec)
    if "imp_n_up" in tex:
        y = y + T.impulses(n, tex, rng)
    q = tex["q"]
    if q > 0:
        off = rng.random() * q
        y = q * np.round((y - off) / q) + off
    return y


def setup():
    """Channel tasks of the fitting half used in the check."""
    run = os.path.join(BS, "longrun", "day_seed1.mat")
    ch, starts, events = EP.load()
    fit = FD.fitting_channels()
    pl, mp = FD.plan(fit, starts)
    tasks = FD.tasks_of(fit, starts, pl, mp)
    SC.build_shapes(tasks, 0, np.random.default_rng(FD.SHAPE_SEED))
    SB.init(run)
    CDG._P["params"] = PARAMS[:3]
    CTL._S["span"] = SPAN
    SC.windows_out = lambda y, st: y.copy()
    return tasks


def pad(rows, length, mode):
    """Rows padded to a common length (nearest value or zeros at the end)."""
    out = np.zeros((len(rows), length))
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
        out[i, len(r):] = r[-1] if mode == "edge" else 0.0
    return out


def export():
    """Export the windows with the toggles on a fixed level for the Simulink run."""
    os.makedirs(SIM, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    tasks = setup()
    sel, same = [], []
    for t in [t for t in tasks if len(t["u0"])][:STREAMS]:
        T.apply_texture = CTL.apply_texture_level
        y0 = CDG.stream_dist(t, np.random.default_rng([t["seed"], t["key"], 1]))
        _REC.clear()
        T.apply_texture = apply_texture_record
        y1 = CDG.stream_dist(t, np.random.default_rng([t["seed"], t["key"], 1]))
        same.append(bool(np.array_equal(y0, y1)))
        recs = [r for r in _REC if not r["absolute"]]
        both = [r for r in recs if r["t_up"].any() and r["t_dn"].any()]
        order = sorted(recs, key=lambda r: -(r["t_up"].sum() + r["t_dn"].sum()))
        pick, seen = [], set()
        for r in both[:1] + order:
            if id(r) not in seen and len(pick) < PER_STREAM:
                seen.add(id(r))
                pick.append(r)
        for r in pick:
            r["channel"] = t["channel"]
        sel += pick
        print(f"{t['channel']:12s} identical stream {same[-1]}, parts with toggles {len(recs)}, "
              f"absolute-level parts {len(_REC) - len(recs)}, exported {len(pick)}", flush=True)
    lens = np.array([len(r["y"]) for r in sel])
    n = int(lens.max())
    ypad = [np.concatenate([np.full(HALF, r["y"][0]), r["y"], np.full(HALF, r["y"][-1])]) for r in sel]
    tup = [np.concatenate([np.zeros(HALF), r["t_up"], np.zeros(HALF)]) for r in sel]
    tdn = [np.concatenate([np.zeros(HALF), r["t_dn"], np.zeros(HALF)]) for r in sel]
    sio.savemat(os.path.join(SIM, "io_toggle_level.mat"), dict(
        ypad=pad(ypad, n + 2 * HALF, "edge"), tup=pad(tup, n + 2 * HALF, "zero"),
        tdn=pad(tdn, n + 2 * HALF, "zero"), amp_up=np.array([[r["amp_up"]] for r in sel]),
        amp_dn=np.array([[r["amp_dn"]] for r in sel]), len=lens[:, None].astype(float),
        span=float(SPAN), half=float(HALF)))
    np.savez(os.path.join(SIM, "py_toggle_level.npz"), base=pad([r["base"] for r in sel], n, "edge"),
             out=pad([r["out"] for r in sel], n, "edge"), len=lens,
             meta=json.dumps(dict(identical_streams=same, parts=[
                 dict(channel=r["channel"], length=int(len(r["y"])), toggled_up=int(r["t_up"].sum()),
                      toggled_down=int(r["t_dn"].sum()), amp_up=r["amp_up"], amp_dn=r["amp_dn"]) for r in sel])))
    print("exported", len(sel), "parts; identical streams", sum(same), "of", len(same), flush=True)


def compare():
    """Compare the Python and Simulink windows of the toggles on a fixed level."""
    py = np.load(os.path.join(SIM, "py_toggle_level.npz"))
    so = sio.loadmat(os.path.join(SIM, "out_toggle_level.mat"))
    meta = json.loads(str(py["meta"]))
    eb, eo, rel = [], [], []
    for i, m in enumerate(py["len"]):
        b_py, o_py = py["base"][i, :m], py["out"][i, :m]
        b_sl = so["base"][i, 2 * HALF:2 * HALF + m]
        o_sl = so["out"][i, 2 * HALF:2 * HALF + m]
        eb.append(float(np.abs(b_py - b_sl).max()))
        eo.append(float(np.abs(o_py - o_sl).max()))
        rel.append(eo[-1] / max(float(np.ptp(o_py)), 1e-12))
    res = dict(streams=len(meta["identical_streams"]),
               recording_copy_identical_streams=int(sum(meta["identical_streams"])),
               parts=len(meta["parts"]),
               parts_with_both_toggle_sides=int(sum(p["toggled_up"] > 0 and p["toggled_down"] > 0
                                                    for p in meta["parts"])),
               toggled_samples=[p["toggled_up"] + p["toggled_down"] for p in meta["parts"]],
               moving_mean_max_abs_error=float(max(eb)), output_max_abs_error=float(max(eo)),
               output_max_error_relative_to_range=float(max(rel)),
               span=SPAN)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "simcheck_toggle_level.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    {"export": export, "compare": compare}[sys.argv[1]]()
