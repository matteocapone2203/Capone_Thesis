"""
Cross-check of the Simulink chain on the satellite background (method TCS of tc_sat.py).

export:  for one class and seed 0, the TCS pairing of tc_sat is reproduced and
         the slow composite (segment on the interval, satellite chunk outside
         it), the impulse train and the texture parameters of every window are
         written to simulink/io_sat_<cls>.mat, together with the Python output
         of the same chain (simulink/py_sat_<cls>.npy).
compare: after run_tc_chain('io_sat_<cls>.mat', 'out_sat_<cls>.mat') in MATLAB,
         both outputs are evaluated against the same real reference subset.
mcheck:  evaluates the output of the MATLAB-only path
         (tc_prepare_sat.m + run_tc_chain.m, file msout_<cls>.mat).
"""
import os
import sys

import numpy as np
import scipy.io as sio

import bs_common as B
import tc_core as T
import tc_eval as E
import tc_sat as S

cname, step = sys.argv[1], sys.argv[2]
seed = 0
sim = os.path.join(B.HERE, "simulink")
ctx = E.Ctx(cname)
N = len(ctx.real)
n = min(N, B.N_MAX)
pick = np.sort(np.random.default_rng(seed).choice(N, n, replace=False)) if N > n else np.arange(N)
allowed = np.ones(N, dtype=bool)
allowed[pick] = False


def report(name, w):
    m = B.metrics(ctx.real[pick], w, seed)
    f = B.cu.extract_features(w)
    print(f"{name:9s} Fr {m[0]:.4f} ACF {m[1]:.3f} Disc {m[2]:.3f} TSTR {m[3]:.4f}  median std {np.median(f[:, 1]):.4f} lag1 {np.median(f[:, 5]):.3f}")
    return f


if step == "export":
    rng = np.random.default_rng(seed)
    sat_rng = np.random.default_rng(seed + 101)
    segs = E.segments_for(ctx, seed, n, rng)
    fz = (E.pair_features(segs) - ctx.f_mu) / ctx.f_sd
    cand = np.flatnonzero(allowed)
    slow, imp, par, ptp, py = [], [], [], [], []
    for i in range(n):
        d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
        b = ctx.bank.iloc[cand[rng.choice(np.argsort(d)[:E.k_pairing(len(cand))])]]
        y = S.sat_slow(segs[i], b, S.sat_chunk(sat_rng), keep_lines=True)
        tex = {k: float(b[k]) for k in T.TEX_KEYS + T.IMP_KEYS}
        im = T.impulses(B.L, tex, rng)
        phase, qoff = rng.uniform(0, 2 * np.pi), rng.random() * tex["q"]
        slow.append(y); imp.append(im); ptp.append(b.ptp)
        par.append([tex["sigma"], tex["phi"], tex["per_a"], tex["per_p"], phase,
                    tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                    tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                    tex["q"], qoff, 1000 + 10 * i])
        base = {k: tex[k] for k in T.TEX_KEYS}
        py.append(E.normalize(T.apply_texture(y + im, base, rng), b))
    sio.savemat(os.path.join(sim, f"io_sat_{cname}.mat"),
                dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), ptp=np.array(ptp)[:, None]))
    np.save(os.path.join(sim, f"py_sat_{cname}.npy"), np.array(py, dtype=np.float32))
    print("exported", n)
elif step == "compare":
    sl = sio.loadmat(os.path.join(sim, f"out_sat_{cname}.mat"))["out"].astype(np.float32)
    py = np.load(os.path.join(sim, f"py_sat_{cname}.npy"))
    fp = report("python", py)
    fs = report("simulink", sl)
    print("per-window |std_py - std_sl| median", np.median(np.abs(fp[:, 1] - fs[:, 1])),
          " |lag1| median", np.median(np.abs(fp[:, 5] - fs[:, 5])))
else:
    w = sio.loadmat(os.path.join(sim, f"msout_{cname}.mat"))["out"].astype(np.float32)
    m = B.metrics(ctx.real[pick], w, seed)
    print(f"{cname} MATLAB path (satellite) Fr {m[0]:.4f} ACF {m[1]:.3f} Disc {m[2]:.3f} TSTR {m[3]:.4f}")
