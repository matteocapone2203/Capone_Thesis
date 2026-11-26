"""
Python-Simulink check of the acquisition chain of the adopted configuration
(Anomalies, Rare_Events: edge-preserving stretch and side anchoring).

The slow composites, impulse trains and texture parameters of seed 0 (default
split, every reference window) are exported as inputs of run_tc_chain.m
(tc_chain.slx). Two Python references are kept:

    independent   the chain of adopted.simexport: AR(1) noise, toggles,
                  periodic phase and quantizer offset drawn by numpy;
    matched       the same chain with the periodic phase and the quantizer
                  offset passed to Simulink, so that every window without
                  random stages (no AR(1) noise, no toggles) must coincide
                  with the Simulink output up to rounding.

The comparison reports the sample-wise agreement on the windows without
random stages, the level steps at the interval ends of every version and of
the real reference, and the standard metrics of the adopted generator, of the
independent reference and of the Simulink output against the real reference.

Usage: python exp33_simcheck.py export  <class>
       (MATLAB, folder simulink) run_tc_chain('io_chk_<class>.mat', 'out_chk_<class>.mat')
       python exp33_simcheck.py compare <class>
"""
import json
import os
import sys

import numpy as np
import scipy.io as sio

import adopted as A
import bs_common as B
import exp10_noise as NZ
import exp22_edges as X22
import tc_core as T
import tc_eval as E
import tc_sat as S

SIM = os.path.join(B.HERE, "simulink")
RES = os.path.join(B.HERE, "results")


def matched_chain(slow, drive, tex, phase, qoff):
    """Chain of tc_chain.slx without its random stages: periodic component with the given phase, impulses, quantizer with the given offset."""
    n = len(slow)
    y = np.asarray(slow, dtype=np.float64) + drive
    if tex["per_a"] > 0 and tex["per_p"] > 0:
        y = y + tex["per_a"] * np.sin(2 * np.pi * np.arange(n) / max(tex["per_p"], 1.0) + phase)
    q = tex["q"]
    if q > 0:
        y = q * np.round((y - qoff) / q) + qoff
    return y


def has_random_stage(sigma, tex):
    """True when the chain has a random stage, so only matched windows can be compared sample by sample."""
    return sigma > 0 or any(tex[f"rho_{k}"] > 0 for k in ("up", "dn"))


def export(cname):
    """Export the Python windows and their chain parameters for the Simulink check of one class."""
    A.use_adopted_pools()
    ctx = E.Ctx(cname)
    pick, allowed = NZ.default_split(ctx, 0)
    T.segment_slow = X22.segment_slow_sp
    S.sat_slow = X22.anchored_sat_slow(X22.real_jumps(cname, ctx.real, ctx.bank))
    try:
        parts, rng = NZ.window_parts(ctx, 0, len(pick), allowed, *NZ.MODES["TCSn"])
    finally:
        T.segment_slow, S.sat_slow = X22._orig, X22._sat_slow
    slow, imp, par, ptp, iv, ind, mat, rnd, qrel = [], [], [], [], [], [], [], [], []
    for i, (y, tex, noise, b) in enumerate(parts):
        im = T.impulses(B.L, tex, rng)
        sigma = tex["sigma"] if noise is None else 0.0
        drive = im + (noise if noise is not None else 0.0)
        phase, qoff = rng.uniform(0, 2 * np.pi), rng.random() * tex["q"]
        slow.append(y); imp.append(drive); ptp.append(b.ptp); iv.append([int(b.lo), int(b.hi)])
        par.append([sigma, tex["phi"], tex["per_a"], tex["per_p"], phase,
                    tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                    tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                    tex["q"], qoff, 1000 + 10 * i])
        base = {**{k: tex[k] for k in T.TEX_KEYS}, "sigma": sigma}
        ind.append(E.normalize(T.apply_texture(y + drive, base, rng), b))
        m = matched_chain(y, drive, tex, phase, qoff)
        mat.append(E.normalize(m, b))
        rnd.append(has_random_stage(sigma, tex))
        qrel.append(tex["q"] / max(float(np.ptp(m)), 1e-12))
    tag = f"chk_{cname}"
    sio.savemat(os.path.join(SIM, f"io_{tag}.mat"),
                dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), ptp=np.array(ptp)[:, None]))
    np.savez(os.path.join(SIM, f"py_{tag}.npz"), independent=np.array(ind, dtype=np.float32),
             matched=np.array(mat, dtype=np.float32), iv=np.array(iv), random_stage=np.array(rnd),
             q_rel=np.array(qrel), pick=np.asarray(pick))
    print("exported", tag, len(slow), "windows,", int(np.sum(rnd)), "with random stages", flush=True)


def step_list(windows, iv):
    """Step heights of each window inside its fault interval."""
    return [X22.steps(np.asarray(w, dtype=float), *v) for w, v in zip(windows, iv)]


def compare(cname):
    """Compare Python and Simulink windows of one class and write the error summary."""
    tag = f"chk_{cname}"
    P = np.load(os.path.join(SIM, f"py_{tag}.npz"))
    ind, mat, iv, rnd = P["independent"].astype(float), P["matched"].astype(float), P["iv"], P["random_stage"]
    sl = sio.loadmat(os.path.join(SIM, f"out_{tag}.mat"))["out"].astype(float)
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
    st = {"real": step_list(real, lohi), "independent": step_list(ind, iv),
          "matched": step_list(mat, iv), "simulink": step_list(sl, iv)}
    flat = {k: np.concatenate(v) for k, v in st.items()}
    # Per-window difference of the steps of the matched reference and of Simulink (same sides, same order).
    d_step = [np.abs(np.array(a) - np.array(b)) for a, b in zip(st["matched"], st["simulink"])]
    d_det = np.concatenate([d for d, r in zip(d_step, rnd) if not r])
    d_rnd = np.concatenate([d for d, r in zip(d_step, rnd) if r])
    # Constant windows have no correlation and are left out.
    corr = lambda a, b: float(np.median([np.corrcoef(x, y)[0, 1] for x, y in zip(a, b) if np.ptp(x) > 0 and np.ptp(y) > 0]))
    met = {k: B.metrics(real.astype(np.float32), w.astype(np.float32), 0)
           for k, w in (("generator", gen), ("independent", ind), ("simulink", sl))}
    res = dict(windows=int(len(sl)), windows_without_random_stage=int(det.sum()),
               max_abs_err_rel_without_random_stage=float(err[det].max()) if det.any() else None,
               median_abs_err_rel_with_random_stage=float(np.median(err[rnd])) if rnd.any() else None,
               corr_simulink_matched=corr(sl, mat), corr_simulink_independent=corr(sl, ind),
               step_q50={k: float(np.median(v)) for k, v in flat.items()},
               step_q75={k: float(np.quantile(v, 0.75)) for k, v in flat.items()},
               step_abs_diff_without_random_stage_max=float(d_det.max()) if len(d_det) else None,
               step_abs_diff_with_random_stage_q50=float(np.median(d_rnd)) if len(d_rnd) else None,
               step_abs_diff_with_random_stage_max=float(d_rnd.max()) if len(d_rnd) else None,
               q_rel_q50=float(np.median(P["q_rel"])),
               metrics={k: dict(zip(("frechet", "acf_mad", "disc", "tstr_mae"), map(float, v))) for k, v in met.items()})
    json.dump(res, open(os.path.join(RES, f"exp33_simcheck_{cname}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    {"export": export, "compare": compare}[sys.argv[1]](sys.argv[2])
