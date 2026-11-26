"""
Python-Simulink check of the acquisition chain on windows of the long streams
composed with the hybrid event layer (hybrid_streams.py, seed 0, day run 1).

The hybrid layer changes where the intervals fall and which source interval
gives their scale and steps; the composition of a window is the one of
longrun/stream_compose.py. The check therefore takes the part of the stream
that a window owns (between the midpoints of its overlaps, STRIDE samples for
an interior window) just before the acquisition chain, in the normalized units
of its source window, and passes it through tc_chain.slx with the drive
(impulses plus the block-bootstrapped calm residual) and the chain parameters
used by the Python composition. The Python reference is the chain without its
random stages with the same periodic phase and quantizer offset
(exp33_simcheck.matched_chain); on windows without random stages the two must
agree to numerical precision, on the others the comparison is statistical.

Windows: interior windows holding a labeled interval, PER_CHANNEL per held-out
channel on the channels with the most labeled windows, plus as many nominal
windows of the same channels.

Usage: python simcheck_hybrid.py export
       (MATLAB, folder simulink) run_tc_chain('io_chk_hyb.mat', 'out_chk_hyb.mat')
       python simcheck_hybrid.py compare
Outputs: simulink/io_chk_hyb.mat, simulink/py_chk_hyb.npz,
         hybrid/results/simcheck_hybrid.json
"""
import json
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "longrun"))
sys.path.insert(0, BS)
import event_process as EP  # noqa: E402
import exp22_edges as X22  # noqa: E402
import exp33_simcheck as C  # noqa: E402
import hybrid_streams as H  # noqa: E402
import stream_compose as SC  # noqa: E402
import tc_core as T  # noqa: E402

SIM = os.path.join(BS, "simulink")
TAG = "chk_hyb"
CHANNELS = 6
PER_CHANNEL = 3
SEED = 0


def owned_bounds(st):
    """Boundaries of the stream part owned by each window (as in stream_compose.stream)."""
    n, W = len(st), SC.WINDOW
    lb = np.array([(st[k] + st[k - 1] + W) // 2 if k and st[k] < st[k - 1] + W else st[k] for k in range(n)])
    rb = np.array([lb[k + 1] if k + 1 < n and st[k + 1] < st[k] + W else st[k] + W for k in range(n)])
    return lb, rb


def pick_windows(task, rng):
    """Pick the windows of one channel task used in the Simulink check."""
    st = task["starts"].astype(int)
    lb, rb = owned_bounds(st)
    lab = EP.window_view(task["starts"], task["cat"], task["u0"], task["u1"])[0]
    full = np.flatnonzero(rb - lb == SC.STRIDE)
    # Windows whose owned part holds at least one interval end, and nominal windows.
    ends = np.r_[task["u0"], task["u1"]]
    has_end = np.array([np.any((ends >= lb[k] + X22.STEP_W) & (ends < rb[k] - X22.STEP_W)) for k in full], dtype=bool)
    a = full[(lab[full] < EP.NOMINAL) & has_end]
    b = full[lab[full] == EP.NOMINAL]
    a = rng.choice(a, min(len(a), PER_CHANNEL), replace=False) if len(a) else a
    b = rng.choice(b, min(len(b), PER_CHANNEL), replace=False) if len(b) else b
    return sorted(np.r_[a, b].astype(int).tolist()), lb, rb, lab


def export():
    """Export the stream windows and their parameters for the Simulink run."""
    H.init(SC.RUN)
    ch, starts, events = EP.load()
    names = np.unique(ch.index.values)
    half = set(np.random.default_rng(SEED).choice(names, len(names) // 2, replace=False))
    ref = [c for c in names if c in half]
    fit = [c for c in names if c not in half]
    rng = np.random.default_rng(5000 + SEED)
    tasks = H.hybrid_tasks(SEED, ref, fit, starts)
    SC.build_shapes(tasks, SEED, rng)
    nlab = {t["channel"]: int((EP.window_view(t["starts"], t["cat"], t["u0"], t["u1"])[0] < EP.NOMINAL).sum()) for t in tasks}
    chosen = sorted(tasks, key=lambda t: -nlab[t["channel"]])[:CHANNELS]
    pick_rng = np.random.default_rng([SEED, 99])
    slow, imp, par, ptp, ivs, mat, rnd, meta = [], [], [], [], [], [], [], []
    orig_texture = SC.texture
    for t in chosen:
        keep, lb, rb, lab = pick_windows(t, pick_rng)
        calls = {int(k): i for i, k in enumerate(np.flatnonzero(rb > lb))}
        want = {calls[k]: k for k in keep}
        state = {"i": 0}

        def texture(z, src, j, rng_, share=1.0, t=t, want=want, state=state, lb=lb, rb=rb, lab=lab):
            """Texture stage that records the parameters of the selected windows."""
            i = state["i"]
            state["i"] += 1
            if i not in want:
                return orig_texture(z, src, j, rng_, share)
            k = want[i]
            tex = dict(zip(SC.PARAMS, src["tex"][j]))
            for key in ("imp_n_up", "imp_n_dn"):
                v = tex[key] * share
                tex[key] = float(np.floor(v) + (rng_.random() < v - np.floor(v)))
            noise = SC.calm_noise(src["files"][j], tex["per_a"], tex["per_p"], len(z), rng_)
            sigma = tex["sigma"] if noise is None else 0.0
            drive = T.impulses(len(z), tex, rng_) + (noise if noise is not None else 0.0)
            phase, qoff = rng_.uniform(0, 2 * np.pi), rng_.random() * tex["q"]
            m = C.matched_chain(z, drive, tex, phase, qoff)
            random_stage = C.has_random_stage(sigma, tex)
            slow.append(np.asarray(z, dtype=np.float64)); imp.append(drive); ptp.append(1.0)
            par.append([sigma, tex["phi"], tex["per_a"], tex["per_p"], phase,
                        tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                        tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                        tex["q"], qoff, 3000 + 10 * len(par)])
            mat.append(m)
            rnd.append(random_stage)
            # Interval ends inside the owned part, in owned-part samples.
            iv = [(max(int(np.floor(u0)) - lb[k], 0), min(int(np.ceil(u1)) - lb[k], rb[k] - lb[k] - 1))
                  for u0, u1 in zip(t["u0"], t["u1"]) if u1 >= lb[k] and u0 < rb[k]]
            ivs.append(iv)
            meta.append((t["channel"], int(k), int(lab[k])))
            if random_stage:
                base = {**tex, "sigma": sigma}
                return T.apply_texture(z + (noise if noise is not None else 0.0), base, rng_)
            return m

        SC.texture = texture
        try:
            SC.stream(t, np.random.default_rng([t["seed"], t["key"], 1]))
        finally:
            SC.texture = orig_texture
        print(f"{t['channel']:12s} {len(keep)} windows", flush=True)
    sio.savemat(os.path.join(SIM, f"io_{TAG}.mat"),
                dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), ptp=np.array(ptp)[:, None]))
    iv_flat = np.array([(w, a, b) for w, iv in enumerate(ivs) for a, b in iv], dtype=int).reshape(-1, 3)
    np.savez(os.path.join(SIM, f"py_{TAG}.npz"), matched=np.array(mat), random_stage=np.array(rnd), iv=iv_flat,
             channel=np.array([m[0] for m in meta]), window=np.array([m[1] for m in meta]),
             label=np.array([m[2] for m in meta]))
    print("exported", len(slow), "windows,", int(np.sum(rnd)), "with random stages", flush=True)


def norm(y):
    """Min-max normalization to the unit range."""
    z = y - y.min()
    s = float(np.ptp(y))
    return z / s if s > 1e-12 else z


def compare():
    """Compare the Python and Simulink windows and write the error summary."""
    P = np.load(os.path.join(SIM, f"py_{TAG}.npz"))
    mat = np.array([norm(m) for m in P["matched"].astype(float)])
    rnd = P["random_stage"].astype(bool)
    sl = sio.loadmat(os.path.join(SIM, f"out_{TAG}.mat"))["out"].astype(float)
    err = np.abs(sl - mat).max(axis=1)
    det = ~rnd
    corr = [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(sl, mat) if np.ptp(a) > 0 and np.ptp(b) > 0]
    d_det, d_rnd = [], []
    for w, lo, hi in P["iv"]:
        a, b = X22.steps(mat[w], lo, hi), X22.steps(sl[w], lo, hi)
        d = np.abs(np.array(a) - np.array(b)) if len(a) == len(b) else np.array([])
        (d_rnd if rnd[w] else d_det).extend(d.tolist())
    lab = P["label"] < EP.NOMINAL
    res = dict(windows=int(len(sl)), labeled_windows=int(lab.sum()), channels=int(len(set(P["channel"].tolist()))),
               windows_without_random_stage=int(det.sum()),
               max_abs_err_rel_without_random_stage=float(err[det].max()) if det.any() else None,
               max_abs_err_rel_without_random_stage_labeled=float(err[det & lab].max()) if (det & lab).any() else None,
               median_abs_err_rel_with_random_stage=float(np.median(err[rnd])) if rnd.any() else None,
               corr_simulink_matched_median=float(np.median(corr)) if corr else None,
               corr_simulink_matched_min=float(np.min(corr)) if corr else None,
               interval_ends=int(len(d_det) + len(d_rnd)),
               step_abs_diff_without_random_stage_max=float(max(d_det)) if d_det else None,
               step_abs_diff_with_random_stage_q50=float(np.median(d_rnd)) if d_rnd else None)
    path = os.path.join(HERE, "results", "simcheck_hybrid.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    {"export": export, "compare": compare}[sys.argv[1]]()
