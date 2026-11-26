"""
Python-Simulink check of the acquisition chain of the adopted configuration
with the toggle rates inside and outside the fault interval (adopted.py,
ADOPTED_BG=stationary, ADOPTED_IMP=interval, ADOPTED_TOG=interval).

Same procedure as simcheck_impulses.py (seed 0, default split, every
reference window; independent and matched Python references, see
exp33_simcheck.py). tc_chain.slx draws the toggles with one onset and one hold
threshold per side; the copy tc_chain_iv.slx (simulink/build_tc_chain_iv.m)
reads both thresholds per sample, from the part of the window (inside or
outside the interval) that holds it, and logs the toggle states. The check
compares the toggle samples per thousand samples inside and outside the
interval of Simulink with those of adopted.interval_toggles drawn with the
same rates, and the share of the toggle samples on the sides of the refitted
windows (tog_interval.side_share) of the real windows, of the independent
reference and of Simulink.

Usage: python simcheck_toggles.py export  <class>
       (MATLAB, folder simulink) run_tc_chain_iv('io_chk_stit_<class>.mat', 'out_chk_stit_<class>.mat')
       python simcheck_toggles.py compare <class>
Outputs: simulink/io_chk_stit_<class>.mat, simulink/py_chk_stit_<class>.npz,
         longrun/results/simcheck_toggles_<class>.json
"""
import json
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import adopted as A  # noqa: E402
import bs_common as B  # noqa: E402
import exp10_noise as NZ  # noqa: E402
import exp22_edges as X22  # noqa: E402
import exp33_simcheck as C  # noqa: E402
import tc_core as T  # noqa: E402
import tc_eval as E  # noqa: E402
import tc_sat as S  # noqa: E402
import tog_interval as TI  # noqa: E402

SIM = os.path.join(B.HERE, "simulink")
RES = os.path.join(HERE, "results")
A.BACKGROUND, A.IMPULSES, A.TOGGLES = "stationary", "interval", "interval"


def export(cname):
    """Export the windows of one class for the Simulink check of the toggles."""
    A.use_adopted_pools()
    ctx = E.Ctx(cname)
    pick, allowed = NZ.default_split(ctx, 0)
    if A.CONFIG[cname][0] == "TCSna":
        T.segment_slow = X22.segment_slow_sp
        S.sat_slow = X22.anchored_sat_slow(X22.real_jumps(cname, ctx.real, ctx.bank))
    try:
        with A.background(), A.interval_placement():
            parts, rng = NZ.window_parts(ctx, 0, len(pick), allowed, *NZ.MODES["TCSn"])
    finally:
        T.segment_slow, S.sat_slow = X22._orig, X22._sat_slow
    slow, imp, par, tog, ptp, iv, ind, mat, rnd, py_up, py_dn = [], [], [], [], [], [], [], [], [], [], []
    for i, (y, tex, noise, b) in enumerate(parts):
        im = A.interval_impulses(B.L, tex, rng)
        sigma = tex["sigma"] if noise is None else 0.0
        drive = im + (noise if noise is not None else 0.0)
        phase, qoff = rng.uniform(0, 2 * np.pi), rng.random() * tex["q"]
        lo, hi = int(b.lo), int(b.hi)
        slow.append(y); imp.append(drive); ptp.append(b.ptp); iv.append([lo, hi])
        par.append([sigma, tex["phi"], tex["per_a"], tex["per_p"], phase,
                    tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                    tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                    tex["q"], qoff, 1000 + 10 * i])
        tog.append([lo, hi] + [tex[k] for k in A.TOG_KEYS])
        base = {**{k: tex[k] for k in T.TEX_KEYS + A.TOG_KEYS}, "sigma": sigma, "imp_lo": lo, "imp_hi": hi}
        ind.append(E.normalize(A.interval_texture(y + drive, base, rng), b))
        mat.append(E.normalize(C.matched_chain(y, drive, tex, phase, qoff), b))
        rnd.append(C.has_random_stage(sigma, tex))
        # Toggle states of the Python generator with the rates given to Simulink (separate stream).
        g = np.random.default_rng(1000 + 10 * i)
        for key, dst in (("up", py_up), ("dn", py_dn)):
            on = tex[f"rho_{key}"] > 0 and tex[f"amp_{key}"] != 0
            side = (tex[f"rho_{key}_out"], tex[f"lam_{key}_out"])
            rates = [side, (tex[f"rho_{key}_in"], tex[f"lam_{key}_in"]), side]
            dst.append(A.interval_toggles(B.L, lo, min(hi, B.L - 1), rates, g) if on else np.zeros(B.L))
    tag = f"chk_stit_{cname}"
    sio.savemat(os.path.join(SIM, f"io_{tag}.mat"),
                dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), tog=np.array(tog, dtype=np.float64),
                     ptp=np.array(ptp)[:, None]))
    np.savez(os.path.join(SIM, f"py_{tag}.npz"), independent=np.array(ind, dtype=np.float32),
             matched=np.array(mat, dtype=np.float32), iv=np.array(iv), random_stage=np.array(rnd),
             pick=np.asarray(pick), py_up=np.array(py_up, dtype=np.uint8), py_dn=np.array(py_dn, dtype=np.uint8))
    print("exported", tag, len(slow), "windows,", int(np.sum(rnd)), "with random stages,",
          int(sum(np.any(u) or np.any(d) for u, d in zip(py_up, py_dn))), "with Python toggles", flush=True)


def per_mille(masks, iv):
    """Toggle samples per thousand samples inside the intervals and on the sides."""
    n_in = n_out = t_in = t_out = 0
    for m, (lo, hi) in zip(masks, iv):
        hi = min(int(hi), len(m) - 1)
        k = int(m[lo:hi + 1].sum())
        t_in += k
        t_out += int(m.sum()) - k
        n_in += hi + 1 - lo
        n_out += len(m) - (hi + 1 - lo)
    return dict(inside=1000.0 * t_in / max(n_in, 1), sides=1000.0 * t_out / max(n_out, 1))


def compare(cname):
    """Compare the Python and Simulink windows of one class."""
    tag = f"chk_stit_{cname}"
    P = np.load(os.path.join(SIM, f"py_{tag}.npz"))
    ind, mat, iv, rnd = P["independent"].astype(float), P["matched"].astype(float), P["iv"], P["random_stage"]
    O = sio.loadmat(os.path.join(SIM, f"out_{tag}.mat"))
    sl = O["out"].astype(float)
    A.use_adopted_pools()
    ctx = E.Ctx(cname)
    pick, allowed = NZ.default_split(ctx, 0)
    assert np.array_equal(pick, P["pick"])
    real = ctx.real[pick].astype(float)
    lohi = ctx.bank[["lo", "hi"]].values.astype(int)[pick]
    gen = A.generate(cname, ctx, 0, len(pick), allowed)

    span = np.maximum(np.ptp(mat, axis=1), 1e-12)
    err = np.abs(sl - mat).max(axis=1) / span
    det = ~rnd
    corr = lambda a, b: float(np.median([np.corrcoef(x, y)[0, 1] for x, y in zip(a, b) if np.ptp(x) > 0 and np.ptp(y) > 0]))
    tog = {"python": {k: per_mille(P[f"py_{k}"], iv) for k in ("up", "dn")},
           "simulink": {k: per_mille(O[f"on_{k}"], iv) for k in ("up", "dn")}}
    share = {"real": TI.side_share(real, lohi), "independent": TI.side_share(ind, iv), "simulink": TI.side_share(sl, iv)}
    met = {k: B.metrics(real.astype(np.float32), w.astype(np.float32), 0)
           for k, w in (("generator", gen), ("independent", ind), ("simulink", sl))}
    res = dict(windows=int(len(sl)), windows_without_random_stage=int(det.sum()),
               max_abs_err_rel_without_random_stage=float(err[det].max()) if det.any() else None,
               median_abs_err_rel_with_random_stage=float(np.median(err[rnd])) if rnd.any() else None,
               corr_simulink_matched=corr(sl, mat), corr_simulink_independent=corr(sl, ind),
               toggle_per_mille=tog, side_share=share,
               metrics={k: dict(zip(("frechet", "acf_mad", "disc", "tstr_mae"), map(float, v))) for k, v in met.items()})
    os.makedirs(RES, exist_ok=True)
    json.dump(res, open(os.path.join(RES, f"simcheck_toggles_{cname}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    {"export": export, "compare": compare}[sys.argv[1]](sys.argv[2])
