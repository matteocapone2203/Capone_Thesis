"""
Python-Simulink check of the distance gain with range saturation (chain_bank_block.py,
variant with gain 2.0 near the planned intervals, 0.10 far from them, decay scale one
window, saturation margin 0, bank blocks of 100 windows).

Two stages change with respect to the chain in use (simcheck_slowgain.py):
  window background  b = raw_min + scale * (level + slope * t + g(d) * dev * u),
                     g(d) = g_far + (g_near - g_far) * exp(-d / s),
                     with u the unit Simulink signal of the window and d the distance,
                     in window lengths, of the window from the nearest planned interval;
  saturation         out = z + clip(zb + (zt - z), lo, hi) - zb,
                     with z the owned part with the fault shapes, zb the same part
                     without them, zt the acquisition chain output and lo = -m * ptp,
                     hi = (1 + m) * ptp the range of the source bank window.
The crossfade, the acquisition chain and the grid are unchanged and were checked in
background_chain/simcheck_background.py and simcheck_slowgain.py.

Streams of the first fitting channels with planned intervals (day run 1, same tasks
as chain_distance_gain.py) are composed with a recording copy of
chain_range_clip.stream_clip; the copy is first checked to give exactly the stream of
the original function. For each stream, windows at the smallest, median and largest
distance and the owned parts with the largest saturated share are exported and passed
to tc_distgain_bg.slx (new model built by build_tc_distgain_bg.m: From Workspace u,
Constant d, Gain, Math Function exp, Gain, Bias, Product, Gain, Digital Clock, Gain,
Sum, Gain, Bias, To Workspace; From Workspace z, zb, zt, Sum, Saturation, Sum, To
Workspace). The Simulink outputs must equal the Python values.

New names: improve_data/sim_distgain/ (inputs and outputs of MATLAB),
improve_data/results/simcheck_distgain/simcheck_distgain.json.

Usage: python simcheck_distgain.py export
       MATLAB: simcheck_distgain_run (folder improve_data)
       python simcheck_distgain.py compare
"""
import json
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, BS)
import chain_distance_gain as CDG  # noqa: E402
import chain_range_clip as CRC  # noqa: E402

FD, SB, SC, BV, EP = CDG.FD, CDG.SB, CDG.SC, CDG.BV, CDG.EP
SIM = os.path.join(HERE, "sim_distgain")
OUT = os.path.join(HERE, "results", "simcheck_distgain")
PARAMS = (2.0, 0.10, 1.0)
MARGIN = 0.0
STREAMS = 8
PER_STREAM = 3


def stream_record(task, rng, rec):
    """chain_range_clip.stream_clip that also records the inputs and outputs of the two stages."""
    st = task["starts"].astype(int)
    n, length = len(st), int(st[-1]) + SC.WINDOW
    src = SC._G["src"][task["source"]]
    nf = len(src["level"])
    j = np.concatenate([(rng.integers(nf) + np.arange(SC.BLOCK_W)) % nf
                        for _ in range(int(np.ceil(n / SC.BLOCK_W)))])[:n]
    sat = SC.satellite(length, rng).astype(np.float64)
    sat = BV.fftconvolve(sat, BV.shaping_fir(task["source"]), mode="same")
    g = CDG.gains(task)
    d = CDG.distances(task["starts"], task["u0"], task["u1"])
    margin = CDG._P["margin"]
    t = np.arange(SC.WINDOW)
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
        chunk = sat[st[k]:st[k] + SC.WINDOW]
        u = SC.unit(chunk)
        b = src["raw_min"][j[k]] + src["scale"][j[k]] * (src["level"][j[k]] + src["slope"][j[k]] * t
                                                         + g[k] * src["dev"][j[k]] * u)
        rec["win"].append(dict(k=k, d=float(d[k]), g=float(g[k]), u=u, level=float(src["level"][j[k]]),
                               slope=float(src["slope"][j[k]]), dev=float(src["dev"][j[k]]),
                               raw_min=float(src["raw_min"][j[k]]), scale=float(src["scale"][j[k]]), b=b))
        y[st[k]:st[k] + SC.WINDOW] += ramp * b
        wt[st[k]:st[k] + SC.WINDOW] += ramp
    del sat
    cov = wt > 0
    y[cov] /= wt[cov]
    if not cov.all():
        y[~cov] = np.interp(np.flatnonzero(~cov), np.flatnonzero(cov), y[cov])
    del wt
    yb = y.copy()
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
        lo_raw, s = src["raw_min"][j[k]], src["scale"][j[k]]
        z = (y[lb[k]:rb[k]] - lo_raw) / s
        zb = (yb[lb[k]:rb[k]] - lo_raw) / s
        zt = BV.texture(z, src, j[k], rng, (rb[k] - lb[k]) / SC.WINDOW, SB.OPT)
        p = float(src["ptp"][j[k]])
        lo, hi = -margin * p, (1.0 + margin) * p
        out = z + np.clip(zb + (zt - z), lo, hi) - zb
        rec["part"].append(dict(k=k, z=z.copy(), zb=zb.copy(), zt=zt.copy(), lo=lo, hi=hi, out=out.copy(),
                                clipped=float(np.mean((zb + (zt - z) < lo) | (zb + (zt - z) > hi))),
                                shapes=bool(np.any(z != zb))))
        y[lb[k]:rb[k]] = lo_raw + s * out
    return y


def pick(rec):
    """Windows at the smallest, median and largest distance; parts with the largest saturated share."""
    win = sorted(rec["win"], key=lambda w: w["d"])
    fin = [w for w in win if np.isfinite(w["d"])]
    wsel = [fin[0], fin[len(fin) // 2], win[-1]] if fin else win[:PER_STREAM]
    full = [p for p in rec["part"] if len(p["z"]) == SC.STRIDE]
    psel = sorted(full, key=lambda p: (-p["shapes"], -p["clipped"]))[:1] + \
        sorted(full, key=lambda p: -p["clipped"])[:PER_STREAM]
    out, seen = [], set()
    for p in psel:
        if p["k"] not in seen:
            seen.add(p["k"])
            out.append(p)
    return wsel[:PER_STREAM], out[:PER_STREAM]


def export():
    """Export the stream windows with the distance gain for the Simulink run."""
    os.makedirs(SIM, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    run = os.path.join(BS, "longrun", "day_seed1.mat")
    ch, starts, events = EP.load()
    fit = FD.fitting_channels()
    pl, mp = FD.plan(fit, starts)
    tasks = FD.tasks_of(fit, starts, pl, mp)
    SC.build_shapes(tasks, 0, np.random.default_rng(FD.SHAPE_SEED))
    SB.init(run)
    CDG._P["params"] = PARAMS
    CDG._P["margin"] = MARGIN
    SC.BLOCK_W = 100
    SC.windows_out = lambda y, st: y.copy()
    wins, parts, same = [], [], []
    for t in [t for t in tasks if len(t["u0"])][:STREAMS]:
        y0 = CRC.stream_clip(t, np.random.default_rng([t["seed"], t["key"], 1]))
        rec = {"win": [], "part": []}
        y1 = stream_record(t, np.random.default_rng([t["seed"], t["key"], 1]), rec)
        same.append(bool(np.array_equal(y0, y1)))
        w, p = pick(rec)
        for q in w:
            q["channel"] = t["channel"]
        for q in p:
            q["channel"] = t["channel"]
        wins += w
        parts += p
        print(f"{t['channel']:12s} identical stream {same[-1]}, windows {len(w)}, parts {len(p)}", flush=True)
    m = min(len(wins), len(parts))
    wins, parts = wins[:m], parts[:m]
    sio.savemat(os.path.join(SIM, "io_distgain.mat"), dict(
        u=np.array([w["u"] for w in wins]), d=np.array([[min(w["d"], 1e6)] for w in wins]),
        level=np.array([[w["level"]] for w in wins]), slope=np.array([[w["slope"]] for w in wins]),
        dev=np.array([[w["dev"]] for w in wins]), raw_min=np.array([[w["raw_min"]] for w in wins]),
        scale=np.array([[w["scale"]] for w in wins]),
        g_near=PARAMS[0], g_far=PARAMS[1], g_scale=PARAMS[2],
        z=np.array([p["z"] for p in parts]), zb=np.array([p["zb"] for p in parts]),
        zt=np.array([p["zt"] for p in parts]), lo=np.array([[p["lo"]] for p in parts]),
        hi=np.array([[p["hi"]] for p in parts])))
    np.savez(os.path.join(SIM, "py_distgain.npz"), b=np.array([w["b"] for w in wins]),
             out=np.array([p["out"] for p in parts]),
             meta=json.dumps(dict(identical_streams=same,
                                  windows=[dict(channel=w["channel"], k=w["k"], d=w["d"], g=w["g"]) for w in wins],
                                  parts=[dict(channel=p["channel"], k=p["k"], clipped=p["clipped"],
                                              shapes=p["shapes"]) for p in parts])))
    print("exported", m, "windows and parts; identical streams", sum(same), "of", len(same), flush=True)


def compare():
    """Compare the Python and Simulink windows of the distance gain."""
    py = np.load(os.path.join(SIM, "py_distgain.npz"))
    so = sio.loadmat(os.path.join(SIM, "out_distgain.mat"))
    meta = json.loads(str(py["meta"]))
    eb = np.abs(py["b"] - so["b"][:, :py["b"].shape[1]]).max(axis=1)
    rel_b = eb / np.maximum(np.abs(py["b"]).max(axis=1), 1e-12)
    eo = np.abs(py["out"] - so["out"][:, :py["out"].shape[1]]).max(axis=1)
    res = dict(streams=len(meta["identical_streams"]),
               recording_copy_identical_streams=int(sum(meta["identical_streams"])),
               windows=len(meta["windows"]), parts=len(meta["parts"]),
               window_distances=[round(w["d"], 3) if np.isfinite(w["d"]) else None for w in meta["windows"]],
               window_gains=[round(w["g"], 4) for w in meta["windows"]],
               parts_with_fault_shapes=int(sum(p["shapes"] for p in meta["parts"])),
               saturated_share_of_parts=[round(p["clipped"], 4) for p in meta["parts"]],
               background_max_abs_error=float(eb.max()), background_max_rel_error=float(rel_b.max()),
               saturation_max_abs_error=float(eo.max()),
               params=dict(g_near=PARAMS[0], g_far=PARAMS[1], scale=PARAMS[2], margin=MARGIN))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "simcheck_distgain.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    {"export": export, "compare": compare}[sys.argv[1]]()
