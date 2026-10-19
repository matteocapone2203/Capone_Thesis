"""
Cross-check of the Simulink chain (simulink/tc_chain.slx) against the Python chain.

Step 1 (export): for one class and seed, the TC pairing of tc_eval is
reproduced, and the slow composite, the impulse train and the texture
parameters of every window are written to simulink/io_<cls>.mat together with
the Python output of the same chain. Step 2 (compare), after
run_tc_chain('io_<cls>.mat', 'out_<cls>.mat') in MATLAB: both outputs are
evaluated against the same real reference subset.
"""
import os
import sys

import numpy as np
import scipy.io as sio

import bs_common as B
import tc_core as T
import tc_eval as E

cname, step = sys.argv[1], sys.argv[2]
seed = 0
io_path = os.path.join(B.HERE, "simulink", f"io_{cname}.mat")
out_path = os.path.join(B.HERE, "simulink", f"out_{cname}.mat")
ctx = E.Ctx(cname)
N = len(ctx.real)
n = min(N, B.N_MAX)
pick = np.sort(np.random.default_rng(seed).choice(N, n, replace=False)) if N > n else np.arange(N)
allowed = np.ones(N, dtype=bool)
allowed[pick] = False

if step == "export":
    rng = np.random.default_rng(seed)
    segs = E.segments_for(ctx, seed, n, rng)
    fz = (E.pair_features(segs) - ctx.f_mu) / ctx.f_sd
    cand = np.flatnonzero(allowed)
    slow, imp, par, ptp, py = [], [], [], [], []
    for i in range(n):
        d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
        b = ctx.bank.iloc[cand[rng.choice(np.argsort(d)[:E.k_pairing(len(cand))])]]
        lo, hi = int(b.lo), int(b.hi)
        y = T.compose_slow(segs[i], lo, hi, (b.l_level, b.l_slope, b.r_level, b.r_slope), B.L)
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
    sio.savemat(io_path, dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), ptp=np.array(ptp)[:, None]))
    np.save(os.path.join(B.HERE, "simulink", f"py_{cname}.npy"), np.array(py, dtype=np.float32))
    print("exported", n)
else:
    sl = sio.loadmat(out_path)["out"].astype(np.float32)
    py = np.load(os.path.join(B.HERE, "simulink", f"py_{cname}.npy"))
    ref = ctx.real[pick]
    for name, w in (("python", py), ("simulink", sl)):
        m = B.metrics(ref, w, seed)
        f = B.cu.extract_features(w)
        print(f"{name:9s} Fr {m[0]:.4f} ACF {m[1]:.3f} Disc {m[2]:.3f} TSTR {m[3]:.4f}  median std {np.median(f[:, 1]):.4f} lag1 {np.median(f[:, 5]):.3f}")
    fp, fs = B.cu.extract_features(py), B.cu.extract_features(sl)
    print("per-window |std_py - std_sl| median", np.median(np.abs(fp[:, 1] - fs[:, 1])), " |lag1| median", np.median(np.abs(fp[:, 5] - fs[:, 5])))
