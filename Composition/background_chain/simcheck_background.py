"""
Python-Simulink check of the corrected background of stream_background.py
(down toggles with negative amplitude, converter grid fixed per channel,
channel shaping filter), streams with generated incidents, seed 0, day run 1.

Acquisition chain. Owned parts of full length (STRIDE samples) of the held-out
channels, in decreasing order of labeled windows, are captured while
stream_background.stream_bg composes the streams: the input of
background_variants.texture and the state of the random generator. Parts with
relative down toggles, up toggles, a periodic component or the channel grid are
preferred. Every part is replayed in Python with the stages of tc_core recorded
(slow input, white-noise part, phase of the periodic component, impulses), and
the deterministic inputs are passed to tc_chain_bg, a renamed copy of the chain
with logged toggle states built by build_tc_chain_iv.m; the parameters are
those of the corrected background: negative tc_amp_dn, tc_q and tc_qoff of the
channel grid, tc_sigma = 0 (the white-noise part is part of the input). The
toggles of Simulink come from its own random blocks; the part is then replayed
in Python a second time with the same random draws but with the toggle states
of Simulink, and the two outputs must agree to numerical precision. The share
of toggle samples and the sign of the down shift are compared as statistics.

Shaping filter. Segments of the satellite signal of the first channels are
filtered by tc_shaping_bg (From Workspace, Discrete FIR Filter with the
coefficients of background_variants.shaping_fir, To Workspace). A causal FIR on
the input shifted by half the filter length reproduces the zero-phase
convolution of stream_background.py on the owned part; the outputs must agree
to numerical precision.

New names: background_chain/sim/io_bgchk_chain.mat, io_bgchk_fir.mat,
out_bgchk_chain.mat, out_bgchk_fir.mat, py_bgchk.npz,
background_chain/results/simcheck_background.json.

Usage: python simcheck_background.py export
       MATLAB: simcheck_background_run (folder background_chain)
       python simcheck_background.py compare
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import stream_background as SB  # noqa: E402

BV, GS, HS, SC = SB.BV, SB.GS, SB.HS, SB.SC
T = SC.T
EP = HS.EP
SIM = os.path.join(HERE, "sim")
OUT = os.path.join(HERE, "results")
SEED = 0
PER_CHANNEL = 4
TOTAL = 30
QUOTA = {"down": 14, "up": 6, "periodic": 6, "grid": 30}
FIR_CHANNELS = 5
FIR_PER_CHANNEL = 2
SIDES = ("up", "dn")


class Enough(Exception):
    """Raised to stop the Simulink comparison once enough parts have been checked."""


def categories(src, j):
    """Stages of the acquisition chain that the source window j exercises."""
    tex = dict(zip(SC.PARAMS, src["tex"][j]))
    cat = set()
    if tex["rho_dn"] > 0 and tex["amp_dn"] != 0 and tex["abs_dn"] == 0:
        cat.add("down")
    if tex["rho_up"] > 0 and tex["amp_up"] != 0:
        cat.add("up")
    if tex["per_a"] > 0 and tex["per_p"] > 0:
        cat.add("periodic")
    if tex["q"] > 0 and src.get("qraw", 0.0) > 0:
        cat.add("grid")
    return cat


def grid_of(src, j):
    """Step and offset of the channel grid in normalized units of window j (background_variants.texture); zeros without grid."""
    q = float(src["tex"][j][SC.PARAMS.index("q")])
    if q > 0 and src.get("qraw", 0.0) > 0:
        qz = src["qraw"] / src["scale"][j]
        return qz, ((src["qorigin"] - src["raw_min"][j]) / src["scale"][j]) % qz
    return 0.0, 0.0


def replay(z, src, j, state, share, given=None):
    """
    background_variants.texture from the recorded generator state with the stages
    of tc_core recorded; with `given` (dict side -> 0/1 array) the Python
    toggles are still drawn, so the later draws are unchanged, but the given
    states are used in their place.
    """
    rng = np.random.default_rng()
    rng.bit_generator.state = state
    rec = {"on": {}}
    orig = {k: getattr(T, k) for k in ("apply_texture", "ar1", "toggles", "impulses")}

    def apply_texture(slow, tex, g):
        """Record the slow part and texture parameters before the texture stage."""
        rec["slow"], rec["tex"] = np.array(slow, dtype=np.float64), dict(tex)
        rec["order"] = [s for s in SIDES if tex[f"rho_{s}"] > 0 and tex[f"amp_{s}"] != 0]
        return orig["apply_texture"](slow, tex, g)

    def ar1(n, phi, g):
        """Record the autoregressive noise."""
        y = orig["ar1"](n, phi, g)
        rec["ar1"] = y
        h = np.random.Generator(type(g.bit_generator)())
        h.bit_generator.state = g.bit_generator.state
        rec["phase"] = float(h.uniform(0, 2 * np.pi))
        return y

    def toggles(n, rho, lam, g):
        """Record the toggle sequence and its side."""
        t = orig["toggles"](n, rho, lam, g)
        side = rec["order"][len(rec["on"])]
        rec["on"][side] = t.copy()
        return np.asarray(given[side], dtype=np.float64) if given is not None else t

    def impulses(n, tex, g):
        """Record the impulses."""
        rec["imp"] = orig["impulses"](n, tex, g)
        return rec["imp"]

    T.apply_texture, T.ar1, T.toggles, T.impulses = apply_texture, ar1, toggles, impulses
    try:
        out = BV.texture(np.array(z, dtype=np.float64), src, j, rng, share, SB.OPT)
    finally:
        for k, v in orig.items():
            setattr(T, k, v)
    return out, rec


def norm01(y):
    """Min-max normalization to the unit range."""
    y = np.asarray(y, dtype=np.float64)
    span = float(y.max() - y.min())
    return (y - y.min()) / span if span > 1e-12 else y - y.min()


def held_out_tasks():
    """Channel tasks of the held-out half used in the Simulink check."""
    GS.PREFIX = SB.PREFIX
    HS.hybrid_tasks = GS.generated_tasks
    ch, starts, events = EP.load()
    names = np.unique(ch.index.values)
    half = set(np.random.default_rng(SEED).choice(names, len(names) // 2, replace=False))
    ref = [c for c in names if c in half]
    fit = [c for c in names if c not in half]
    tasks = HS.hybrid_tasks(SEED, ref, fit, starts)
    SC.build_shapes(tasks, SEED, np.random.default_rng(5000 + SEED))
    nlab = {t["channel"]: int((EP.window_view(t["starts"], t["cat"], t["u0"], t["u1"])[0] < EP.NOMINAL).sum())
            for t in tasks}
    return sorted(tasks, key=lambda t: (-nlab[t["channel"]], t["channel"]))


def export():
    """Export the Python background pieces and their parameters for the Simulink run."""
    os.makedirs(SIM, exist_ok=True)
    tasks = held_out_tasks()
    SB.init(SC.RUN)
    SC.windows_out = lambda y, st: None
    parts, fir = [], []
    filled = {k: 0 for k in QUOTA}
    orig_texture, orig_conv = BV.texture, BV.fftconvolve
    for ti, t in enumerate(tasks):
        if len(parts) >= TOTAL:
            break
        state = {"n": 0}

        def conv(a, h, mode="same", t=t, ti=ti):
            """Record the filter output of the first channels."""
            out = orig_conv(a, h, mode=mode)
            if ti < FIR_CHANNELS:
                rs = np.random.default_rng([SEED, 81, ti])
                n, L = SC.STRIDE, len(h)
                d = (L - 1) // 2
                for s in rs.choice(len(a) - n, FIR_PER_CHANNEL, replace=False):
                    lo = s + d - (L - 1)
                    u = np.zeros(n + L - 1)
                    a0, a1 = max(lo, 0), min(lo + n + L - 1, len(a))
                    u[a0 - lo:a1 - lo] = a[a0:a1]
                    fir.append(dict(channel=t["channel"], source=t["source"], start=int(s), u=u, h=np.asarray(h),
                                    expected=out[s:s + n].copy()))
            return out

        def texture(z, src, j, rng, share, opt, t=t, state=state):
            """Texture stage that records the inputs of the selected windows."""
            if len(z) == SC.STRIDE and state["n"] < PER_CHANNEL and len(parts) < TOTAL:
                cat = categories(src, j)
                need = [c for c in cat if c != "grid" and filled[c] < QUOTA[c]]
                left = sum(max(QUOTA[c] - filled[c], 0) for c in ("down", "up", "periodic"))
                if need or ("grid" in cat and len(parts) < TOTAL - left):
                    st = rng.bit_generator.state
                    out = orig_texture(z, src, j, rng, share, opt)
                    parts.append(dict(channel=t["channel"], source=t["source"], j=int(j), share=float(share),
                                      state=json.dumps(st), z=np.array(z, dtype=np.float64), py=out.copy(),
                                      cat=sorted(cat)))
                    for c in cat:
                        filled[c] += 1
                    state["n"] += 1
                    return out
            if state["n"] >= PER_CHANNEL or len(parts) >= TOTAL:
                raise Enough
            return orig_texture(z, src, j, rng, share, opt)

        BV.texture, BV.fftconvolve = texture, conv
        try:
            SB.stream_bg(t, np.random.default_rng([t["seed"], t["key"], 1]))
        except Enough:
            pass
        finally:
            BV.texture, BV.fftconvolve = orig_texture, orig_conv
        print(f"{t['channel']:12s} parts {state['n']} total {len(parts)} filled {filled} fir {len(fir)}", flush=True)

    # Simulink inputs of the chain from the recorded stages.
    slow, imp, par, tog, meta = [], [], [], [], []
    for w, p in enumerate(parts):
        src = SC._G["src"][p["source"]]
        out, rec = replay(p["z"], src, p["j"], json.loads(p["state"]), p["share"])
        assert np.array_equal(out, p["py"]), "replay differs from the composed part"
        tex = rec["tex"]
        sigma = float(tex["sigma"])
        n = len(out)
        drive = rec.get("imp", np.zeros(n))
        qz, off = grid_of(src, p["j"])
        periodic = tex["per_a"] > 0 and tex["per_p"] > 0
        slow.append(rec["slow"] + sigma * rec["ar1"])
        imp.append(drive)
        par.append([0.0, tex["phi"], tex["per_a"], tex["per_p"], rec["phase"] if periodic else 0.0,
                    tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                    tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                    qz, off, 7000 + 10 * w])
        tog.append([0, n - 1, tex["rho_up"], tex["lam_up"], tex["rho_up"], tex["lam_up"],
                    tex["rho_dn"], tex["lam_dn"], tex["rho_dn"], tex["lam_dn"]])
        on = {s: rec["on"].get(s, np.zeros(n)) for s in SIDES}
        meta.append(dict(channel=p["channel"], source=p["source"], j=p["j"], share=p["share"], cat=",".join(p["cat"]),
                         sigma_input=sigma, q_grid=qz, amp_dn=float(tex["amp_dn"]), abs_dn=float(tex["abs_dn"]),
                         py_on_up=int(on["up"].sum()), py_on_dn=int(on["dn"].sum())))
    sio.savemat(os.path.join(SIM, "io_bgchk_chain.mat"),
                dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), tog=np.array(tog, dtype=np.float64),
                     ptp=np.ones((len(parts), 1))))
    L = max(len(f["h"]) for f in fir)
    sio.savemat(os.path.join(SIM, "io_bgchk_fir.mat"),
                dict(u=np.array([f["u"] for f in fir]), h=np.array([f["h"] for f in fir]), n=float(SC.STRIDE),
                     taps=float(L)))
    np.savez(os.path.join(SIM, "py_bgchk.npz"),
             z=np.array([p["z"] for p in parts]), py=np.array([p["py"] for p in parts]),
             state=np.array([p["state"] for p in parts]), meta=json.dumps(meta),
             fir_expected=np.array([f["expected"] for f in fir]),
             fir_meta=json.dumps([dict(channel=f["channel"], source=f["source"], start=f["start"]) for f in fir]))
    print("exported", len(parts), "parts,", len(fir), "filter segments; filled", filled, flush=True)


def compare():
    """Compare the Python and Simulink backgrounds and write the error summary."""
    BV.init(SC.RUN)
    py = np.load(os.path.join(SIM, "py_bgchk.npz"))
    meta = json.loads(str(py["meta"]))
    so = sio.loadmat(os.path.join(SIM, "out_bgchk_chain.mat"))
    rows = []
    for w, m in enumerate(meta):
        src = SC._G["src"][m["source"]]
        state = json.loads(str(py["state"][w]))
        sim = np.asarray(so["out"][w], dtype=np.float64)
        on = {"up": so["on_up"][w].astype(np.float64), "dn": so["on_dn"][w].astype(np.float64)}
        own, _ = replay(py["z"][w], src, m["j"], state, m["share"])
        rep, rec = replay(py["z"][w], src, m["j"], state, m["share"], given=on)
        err = np.abs(norm01(rep) - sim)
        used = {s: s in rec["order"] for s in SIDES}
        r = dict(m, max_abs_error=float(err.max()), samples_above_1e9=int((err > 1e-9).sum()),
                 python_consistent=bool(np.array_equal(own, py["py"][w])),
                 sim_on_up=int(on["up"].sum()) if used["up"] else 0,
                 sim_on_dn=int(on["dn"].sum()) if used["dn"] else 0)
        if "down" in m["cat"].split(",") and used["dn"]:
            dn = on["dn"] > 0
            rest = (on["dn"] == 0) & (on["up"] == 0)
            if dn.sum() >= 20 and rest.sum() >= 20:
                r["down_shift"] = float(np.median(sim[dn]) - np.median(sim[rest]))
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "simcheck_background_parts.csv"), index=False, encoding="utf-8")
    n = SC.STRIDE
    fo = sio.loadmat(os.path.join(SIM, "out_bgchk_fir.mat"))
    L = int(sio.loadmat(os.path.join(SIM, "io_bgchk_fir.mat"))["taps"].item())
    fir_err = []
    for i, e in enumerate(py["fir_expected"]):
        y = np.asarray(fo["y"][i], dtype=np.float64).ravel()
        got = y[L - 1:L - 1 + len(e)]
        fir_err.append(float(np.abs(got - e).max() / max(np.abs(e).max(), 1e-12)))
    down = tab.dropna(subset=["down_shift"]) if "down_shift" in tab else tab.iloc[0:0]
    res = {
        "parts": int(len(tab)),
        "channels": int(tab.channel.nunique()),
        "parts_per_stage": {c: int(tab.cat.str.contains(c).sum()) for c in QUOTA},
        "chain_max_abs_error": float(tab.max_abs_error.max()),
        "chain_parts_exact_1e9": int((tab.samples_above_1e9 == 0).sum()),
        "python_replay_consistent": int(tab.python_consistent.sum()),
        "toggle_per_mille_up": {"python": float(1000 * tab.py_on_up.sum() / (len(tab) * n)),
                                "simulink": float(1000 * tab.sim_on_up.sum() / (len(tab) * n))},
        "toggle_per_mille_dn": {"python": float(1000 * tab.py_on_dn.sum() / (len(tab) * n)),
                                "simulink": float(1000 * tab.sim_on_dn.sum() / (len(tab) * n))},
        "down_parts_with_20_samples": int(len(down)),
        "down_shift_negative": int((down.down_shift < 0).sum()) if len(down) else 0,
        "down_shift_median": float(down.down_shift.median()) if len(down) else None,
        "amp_dn_negative_in_relative_down_parts": int(((tab.amp_dn < 0) & tab.cat.str.contains("down")).sum()),
        "fir_segments": len(fir_err),
        "fir_max_relative_error": float(max(fir_err)) if fir_err else None,
    }
    with open(os.path.join(OUT, "simcheck_background.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    {"export": export, "compare": compare}[sys.argv[1]]()
