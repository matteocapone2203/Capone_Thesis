"""
Exact Python-Simulink check of the acquisition chain for the hybrid layer with
matched channel pairing and interval durations kept in samples (plans of
hybrid_events_samples.py, seed 0, day run 1).

simcheck_hybrid_samples.py draws its windows without regard to the random
stages of the chain, and none of the 36 drawn windows is free of them, so that
check is only statistical. Here the windows are selected among those whose
chain has no random stage (no white-noise part and no random toggles; the drive
is impulses plus the block-bootstrapped calm residual, passed to Simulink as an
input), over all held-out channels in decreasing order of labeled windows:
interior windows whose owned part holds an interval end, at most LAB_PER_CHANNEL
per channel and LAB_TOTAL in all, and nominal windows, at most NOM_PER_CHANNEL
per channel and NOM_TOTAL in all. On these windows Python and Simulink must
agree to numerical precision. The share of candidate windows free of random
stages is also counted.

The window composition, the chain parameters and the comparison are those of
simcheck_hybrid.py. New names: simulink/io_chk_hybse.mat,
simulink/py_chk_hybse.npz, simulink/out_chk_hybse.mat,
hybrid/results/simcheck_hybrid_samples_exact.json and
hybrid/results/simcheck_hybrid_samples_exact_counts.json.

Usage: python simcheck_hybrid_samples_exact.py export
       (MATLAB, folder simulink) run_tc_chain('io_chk_hybse.mat', 'out_chk_hybse.mat')
       python simcheck_hybrid_samples_exact.py compare
"""
import builtins
import json
import os
import sys

import numpy as np
import scipy.io as sio

import hybrid_streams_samples as HSS
import simcheck_hybrid as SH

EP, X22, C, H, SC, T = SH.EP, SH.X22, SH.C, SH.H, SH.SC, SH.T
TAG = "chk_hybse"
LAB_PER_CHANNEL, LAB_TOTAL = 2, 24
NOM_PER_CHANNEL, NOM_TOTAL = 1, 12
_CALM = {}


def calm_missing(path, per_a, per_p):
    """True when the source window has no calm run, so that the chain uses its white-noise stage."""
    key = (path, float(per_a), float(per_p))
    if key not in _CALM:
        _CALM[key] = SC.calm_noise(path, per_a, per_p, 1, np.random.default_rng(0)) is None
    return _CALM[key]


def random_stage_of(src, j):
    """True when the window of one source passes through the random toggle stage."""
    tex = dict(zip(SC.PARAMS, src["tex"][j]))
    if tex["rho_up"] > 0 or tex["rho_dn"] > 0:
        return True
    return tex["sigma"] > 0 and calm_missing(src["files"][j], tex["per_a"], tex["per_p"])


def candidates(task):
    """Interior windows with an interval end in the owned part (kind 0) and nominal interior windows (kind 1)."""
    st = task["starts"].astype(int)
    lb, rb = SH.owned_bounds(st)
    lab = EP.window_view(task["starts"], task["cat"], task["u0"], task["u1"])[0]
    full = np.flatnonzero(rb - lb == SC.STRIDE)
    ends = np.r_[task["u0"], task["u1"]]
    kind = {}
    for k in full:
        if lab[k] < EP.NOMINAL and np.any((ends >= lb[k] + X22.STEP_W) & (ends < rb[k] - X22.STEP_W)):
            kind[int(k)] = 0
        elif lab[k] == EP.NOMINAL:
            kind[int(k)] = 1
    return kind, lb, rb, lab


def export():
    """Export every window of the layer for the exact Simulink check."""
    H.hybrid_tasks = HSS.samples_tasks
    H.init(SC.RUN)
    ch, starts, events = EP.load()
    names = np.unique(ch.index.values)
    half = set(np.random.default_rng(SH.SEED).choice(names, len(names) // 2, replace=False))
    ref = [c for c in names if c in half]
    fit = [c for c in names if c not in half]
    rng = np.random.default_rng(5000 + SH.SEED)
    tasks = H.hybrid_tasks(SH.SEED, ref, fit, starts)
    SC.build_shapes(tasks, SH.SEED, rng)
    nlab = {t["channel"]: int((EP.window_view(t["starts"], t["cat"], t["u0"], t["u1"])[0] < EP.NOMINAL).sum()) for t in tasks}
    order = sorted(tasks, key=lambda t: (-nlab[t["channel"]], t["channel"]))
    slow, imp, par, ptp, ivs, mat, rnd, meta = [], [], [], [], [], [], [], []
    counts = {"candidates_labeled_with_end": 0, "candidates_nominal": 0,
              "free_labeled_with_end": 0, "free_nominal": 0, "channels_composed": 0, "per_channel": {}}
    taken = [0, 0]
    orig_texture = SC.texture
    for t in order:
        if taken[0] >= LAB_TOTAL and taken[1] >= NOM_TOTAL:
            break
        kind, lb, rb, lab = candidates(t)
        owned = [int(k) for k in np.flatnonzero(rb > lb)]
        state = {"i": 0, "lab": 0, "nom": 0, "cand": [0, 0], "free": [0, 0]}

        def texture(z, src, j, rng_, share=1.0, t=t, kind=kind, owned=owned, state=state, lb=lb, rb=rb, lab=lab):
            """Texture stage that records the parameters of every window of the layer."""
            k = owned[state["i"]]
            state["i"] += 1
            if k not in kind:
                return orig_texture(z, src, j, rng_, share)
            g = kind[k]
            state["cand"][g] += 1
            if random_stage_of(src, j):
                return orig_texture(z, src, j, rng_, share)
            state["free"][g] += 1
            room = (state["lab"] < LAB_PER_CHANNEL and taken[0] < LAB_TOTAL) if g == 0 else \
                   (state["nom"] < NOM_PER_CHANNEL and taken[1] < NOM_TOTAL)
            if not room:
                return orig_texture(z, src, j, rng_, share)
            tex = dict(zip(SC.PARAMS, src["tex"][j]))
            for key in ("imp_n_up", "imp_n_dn"):
                v = tex[key] * share
                tex[key] = float(np.floor(v) + (rng_.random() < v - np.floor(v)))
            noise = SC.calm_noise(src["files"][j], tex["per_a"], tex["per_p"], len(z), rng_)
            sigma = tex["sigma"] if noise is None else 0.0
            assert not C.has_random_stage(sigma, tex)
            drive = T.impulses(len(z), tex, rng_) + (noise if noise is not None else 0.0)
            phase, qoff = rng_.uniform(0, 2 * np.pi), rng_.random() * tex["q"]
            m = C.matched_chain(z, drive, tex, phase, qoff)
            slow.append(np.asarray(z, dtype=np.float64)); imp.append(drive); ptp.append(1.0)
            par.append([sigma, tex["phi"], tex["per_a"], tex["per_p"], phase,
                        tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                        tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                        tex["q"], qoff, 5000 + 10 * len(par)])
            mat.append(m)
            rnd.append(False)
            iv = [(max(int(np.floor(u0)) - lb[k], 0), min(int(np.ceil(u1)) - lb[k], rb[k] - lb[k] - 1))
                  for u0, u1 in zip(t["u0"], t["u1"]) if u1 >= lb[k] and u0 < rb[k]]
            ivs.append(iv)
            meta.append((t["channel"], int(k), int(lab[k])))
            if g == 0:
                state["lab"] += 1; taken[0] += 1
            else:
                state["nom"] += 1; taken[1] += 1
            return m

        SC.texture = texture
        try:
            SC.stream(t, np.random.default_rng([t["seed"], t["key"], 1]))
        finally:
            SC.texture = orig_texture
        counts["channels_composed"] += 1
        counts["candidates_labeled_with_end"] += state["cand"][0]
        counts["candidates_nominal"] += state["cand"][1]
        counts["free_labeled_with_end"] += state["free"][0]
        counts["free_nominal"] += state["free"][1]
        counts["per_channel"][t["channel"]] = dict(candidates=state["cand"], free=state["free"],
                                                   taken=[state["lab"], state["nom"]])
        print(f"{t['channel']:12s} candidates {state['cand']} free {state['free']} taken {[state['lab'], state['nom']]}",
              flush=True)
    if not slow:
        raise SystemExit("no window without random stages")
    sio.savemat(os.path.join(SH.SIM, f"io_{TAG}.mat"),
                dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), ptp=np.array(ptp)[:, None]))
    iv_flat = np.array([(w, a, b) for w, iv in enumerate(ivs) for a, b in iv], dtype=int).reshape(-1, 3)
    np.savez(os.path.join(SH.SIM, f"py_{TAG}.npz"), matched=np.array(mat), random_stage=np.array(rnd), iv=iv_flat,
             channel=np.array([m[0] for m in meta]), window=np.array([m[1] for m in meta]),
             label=np.array([m[2] for m in meta]))
    counts["exported_labeled"], counts["exported_nominal"] = taken
    with open(os.path.join(SH.HERE, "results", "simcheck_hybrid_samples_exact_counts.json"), "w",
              encoding="utf-8", newline="\n") as f:
        json.dump(counts, f, indent=1)
    print("exported", len(slow), "windows without random stages:", taken, flush=True)


def _open(path, *a, **k):
    """Redirect the result file of the base check to the file of this check."""
    path = str(path)
    assert path.endswith("simcheck_hybrid.json") or TAG in path or "r" in (a[0] if a else k.get("mode", "r"))
    return builtins.open(path.replace("simcheck_hybrid.json", "simcheck_hybrid_samples_exact.json"), *a, **k)


def compare():
    """Compare the Python and Simulink windows of the exact check."""
    SH.TAG = TAG
    SH.open = _open
    SH.compare()


if __name__ == "__main__":
    {"export": export, "compare": compare}[sys.argv[1]]()
