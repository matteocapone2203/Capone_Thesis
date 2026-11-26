"""
Python-Simulink check of the phase-preserving residual for the periodic source windows
(chain_phase_periodic.py), on top of the composition with slow-part gain 0.5 and the
toggles on a fixed level.

For a source window with a fitted periodic component the variant changes only values
and parameters of the acquisition chain: the noise added to the owned part before the
chain is the phase-preserving block bootstrap of the whole residual of the source
window (background_variants.phase_noise), and the fitted sinusoid, the toggles and the
isolated impulses are switched off (per_a, rho_up, rho_dn, imp_n_up, imp_n_dn set to 0).
The noise therefore enters tc_chain as part of its input signal, as the calm-noise
bootstrap in background_chain/simcheck_background.py; no block changes. The quantizer
uses the converter grid of the channel (tc_q, tc_qoff).

Streams of the fitting channels with planned intervals (day run 1, same tasks as
chain_toggle_level.py) are composed with a capturing copy of the texture function; the
copy is first checked to give exactly the stream of the variant. Owned parts of full
length whose source window is periodic are captured with the input of the chain and
passed to tc_chain_phper_bg, a new model built by simulink/build_tc_chain_iv.m (the
existing chain models are not modified). The normalized Simulink outputs must equal the
normalized Python parts.

New names: improve_data/sim_phase_periodic/ (inputs and outputs of MATLAB),
improve_data/results/simcheck_phase_periodic/simcheck_phase_periodic.json and
simcheck_phase_periodic_parts.csv.

Usage: python simcheck_phase_periodic.py export
       MATLAB: simcheck_phase_periodic_run (folder improve_data)
       python simcheck_phase_periodic.py compare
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
sys.path.insert(0, BS)
import chain_phase_periodic as CPP  # noqa: E402

CTL = CPP.CTL
CDG = CTL.CDG
FD, SB, SC, BV, EP = CDG.FD, CDG.SB, CDG.SC, CDG.BV, CDG.EP
T = SC.T
SIM = os.path.join(HERE, "sim_phase_periodic")
OUT = os.path.join(HERE, "results", "simcheck_phase_periodic")
PARAMS = CPP.VARIANTS["phper_flat050"]
TOTAL = 24
PER_STREAM = 3
ZEROED = ("per_a", "rho_up", "rho_dn", "imp_n_up", "imp_n_dn")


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
    CTL._S["span"] = int(PARAMS[3])
    T.apply_texture = CTL.apply_texture_level
    SC.windows_out = lambda y, st: y.copy()
    CPP._ORIG["texture"] = BV.texture
    return tasks


def source_name(src):
    """Name of the source channel of a bank."""
    for c, s in SC._G["src"].items():
        if s is src:
            return c
    return ""


def is_periodic(src, j):
    """True when the window of one source has a periodic component."""
    tex = src["tex"][j]
    return float(tex[SC.PARAMS.index("per_a")]) > 0 and float(tex[SC.PARAMS.index("per_p")]) > 0


def grid_of(src, j):
    """Step and offset of the channel grid in normalized units of window j (background_variants.texture)."""
    q = float(src["tex"][j][SC.PARAMS.index("q")])
    if q > 0 and src.get("qraw", 0.0) > 0:
        qz = src["qraw"] / src["scale"][j]
        return qz, ((src["qorigin"] - src["raw_min"][j]) / src["scale"][j]) % qz
    return 0.0, 0.0


def norm01(y):
    """Min-max normalization to the unit range."""
    y = np.asarray(y, dtype=np.float64)
    span = float(y.max() - y.min())
    return (y - y.min()) / span if span > 1e-12 else y - y.min()


def export():
    """Export the periodic windows with the phase-preserving residual for the Simulink run."""
    os.makedirs(SIM, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    tasks = setup()
    parts, same = [], []
    for t in [t for t in tasks if len(t["u0"])]:
        if len(parts) >= TOTAL:
            break
        BV.texture = CPP.texture_phase_periodic
        y0 = CDG.stream_dist(t, np.random.default_rng([t["seed"], t["key"], 1]))
        got = []

        def capture(z, src, j, rng, share, opt, got=got):
            """Texture stage that records the periodic windows."""
            if len(z) == SC.STRIDE and is_periodic(src, j) and len(got) < PER_STREAM:
                rec = {}
                orig_at, orig_imp = T.apply_texture, T.impulses

                def rec_at(slow, tex, g):
                    """Record the slow part and texture parameters."""
                    rec["slow"], rec["tex"] = np.array(slow, dtype=np.float64), dict(tex)
                    return orig_at(slow, tex, g)

                def rec_imp(n, tex, g):
                    """Record the impulses."""
                    rec["imp"] = orig_imp(n, tex, g)
                    return rec["imp"]

                T.apply_texture, T.impulses = rec_at, rec_imp
                try:
                    out = CPP.texture_phase_periodic(z, src, j, rng, share, opt)
                finally:
                    T.apply_texture, T.impulses = orig_at, orig_imp
                got.append(dict(source=source_name(src), j=int(j), share=float(share), py=out.copy(),
                                qz_off=grid_of(src, j), **rec))
                return out
            return CPP.texture_phase_periodic(z, src, j, rng, share, opt)

        BV.texture = capture
        y1 = CDG.stream_dist(t, np.random.default_rng([t["seed"], t["key"], 1]))
        BV.texture = CPP.texture_phase_periodic
        same.append(bool(np.array_equal(y0, y1)))
        for g in got:
            g["channel"] = t["channel"]
        parts += got[:TOTAL - len(parts)]
        if got:
            print(f"{t['channel']:12s} identical stream {same[-1]}, periodic parts {len(got)}, total {len(parts)}",
                  flush=True)
    slow, imp, par, tog, meta = [], [], [], [], []
    for w, p in enumerate(parts):
        tex = p["tex"]
        n = len(p["py"])
        qz, off = p["qz_off"]
        drive = p.get("imp", np.zeros(n))
        slow.append(p["slow"])
        imp.append(drive)
        par.append([0.0, tex["phi"], tex["per_a"], tex["per_p"], 0.0,
                    tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                    tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                    qz, off, 9000 + 10 * w])
        tog.append([0, n - 1, tex["rho_up"], tex["lam_up"], tex["rho_up"], tex["lam_up"],
                    tex["rho_dn"], tex["lam_dn"], tex["rho_dn"], tex["lam_dn"]])
        meta.append(dict(channel=p["channel"], source=p["source"], j=p["j"], share=p["share"], q_grid=qz,
                         sigma=float(tex["sigma"]), per_p_bank=float(p["tex"]["per_p"]),
                         zeroed=bool(all(float(tex[k]) == 0.0 for k in ZEROED)),
                         impulse_input_zero=bool(not np.any(drive)), q_internal=float(tex["q"])))
    sio.savemat(os.path.join(SIM, "io_phase_periodic.mat"),
                dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), tog=np.array(tog, dtype=np.float64),
                     ptp=np.ones((len(parts), 1))))
    np.savez(os.path.join(SIM, "py_phase_periodic.npz"), py=np.array([p["py"] for p in parts]),
             meta=json.dumps(dict(identical_streams=same, parts=meta)))
    print("exported", len(parts), "parts from", len({p["channel"] for p in parts}), "channels; identical streams",
          sum(same), "of", len(same), flush=True)


def compare():
    """Compare the Python and Simulink windows of the phase-preserving residual."""
    py = np.load(os.path.join(SIM, "py_phase_periodic.npz"))
    meta = json.loads(str(py["meta"]))
    so = sio.loadmat(os.path.join(SIM, "out_phase_periodic.mat"))
    rows = []
    for w, m in enumerate(meta["parts"]):
        sim = np.asarray(so["out"][w], dtype=np.float64)
        err = np.abs(norm01(py["py"][w]) - sim)
        rows.append(dict(m, max_abs_error=float(err.max()), samples_above_1e9=int((err > 1e-9).sum()),
                         sim_on_up=int(so["on_up"][w].sum()), sim_on_dn=int(so["on_dn"][w].sum())))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "simcheck_phase_periodic_parts.csv"), index=False, encoding="utf-8")
    res = dict(streams=len(meta["identical_streams"]),
               capturing_copy_identical_streams=int(sum(meta["identical_streams"])),
               parts=int(len(tab)), channels=int(tab.channel.nunique()), sources=sorted(tab.source.unique().tolist()),
               parts_with_sine_toggles_impulses_off=int(tab.zeroed.sum()),
               parts_with_channel_grid=int((tab.q_grid > 0).sum()),
               simulink_toggle_samples=int(tab.sim_on_up.sum() + tab.sim_on_dn.sum()),
               chain_max_abs_error=float(tab.max_abs_error.max()),
               chain_parts_exact_1e9=int((tab.samples_above_1e9 == 0).sum()))
    with open(os.path.join(OUT, "simcheck_phase_periodic.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    {"export": export, "compare": compare}[sys.argv[1]]()
