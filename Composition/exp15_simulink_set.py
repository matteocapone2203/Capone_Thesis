"""
Full synthetic ESA set produced by the Simulink chain with the resampled noise (exp10_noise, TCSn).

For every class, seed and protocol (default and held-out channel split) the
inputs of run_tc_chain are written to simulink/set/io_<cls>_<protocol>_<seed>.mat
(slow composite, impulse train plus resampled noise, chain parameters with
sigma = 0, range); after the MATLAB batch (simulink/run_set.m) the Simulink
outputs set/out_*.mat are scored with the standard metrics against the same
real reference windows, next to the Python outputs of the same inputs.

Usage: python exp15_simulink_set.py export | score
"""
import json
import os
import sys

import numpy as np
import scipy.io as sio

import bs_common as B
import exp10_noise as NZ
import tc_core as T
import tc_eval as E

CLASSES = ["Anomalies", "Rare_Events", "Comm_Gaps"]
SET = os.path.join(B.HERE, "simulink", "set")


def split(ctx, s, protocol):
    if protocol == "default":
        return NZ.default_split(ctx, s)
    ch = np.unique(ctx.meta.channel.values)
    rs = np.random.default_rng(s)
    half = set(rs.choice(ch, len(ch) // 2, replace=False))
    in_ref = np.array([c in half for c in ctx.meta.channel.values])
    pick = np.flatnonzero(in_ref)
    if len(pick) > B.N_MAX:
        pick = np.sort(rs.choice(pick, B.N_MAX, replace=False))
    return pick, ~in_ref


def export():
    os.makedirs(SET, exist_ok=True)
    for cname in CLASSES:
        ctx = E.Ctx(cname)
        for protocol in ("default", "heldout"):
            for s in B.SEEDS:
                name = f"{cname}_{protocol}_{s}"
                if os.path.exists(os.path.join(SET, f"io_{name}.mat")):
                    continue
                pick, allowed = split(ctx, s, protocol)
                parts, rng = NZ.window_parts(ctx, s, len(pick), allowed, False)
                slow, imp, par, ptp, py = [], [], [], [], []
                for i, (y, tex, noise, b) in enumerate(parts):
                    im = T.impulses(B.L, tex, rng)
                    sigma = tex["sigma"] if noise is None else 0.0
                    drive = im + (noise if noise is not None else 0.0)
                    phase, qoff = rng.uniform(0, 2 * np.pi), rng.random() * tex["q"]
                    slow.append(y); imp.append(drive); ptp.append(b.ptp)
                    par.append([sigma, tex["phi"], tex["per_a"], tex["per_p"], phase,
                                tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                                tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                                tex["q"], qoff, 1000 + 10 * i + 100000 * s])
                    py.append(E.normalize(T.apply_texture(y + drive, {**{k: tex[k] for k in T.TEX_KEYS}, "sigma": sigma}, rng), b))
                sio.savemat(os.path.join(SET, f"io_{name}.mat"),
                            dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), ptp=np.array(ptp)[:, None]))
                np.save(os.path.join(SET, f"py_{name}.npy"), np.array(py, dtype=np.float32))
                np.save(os.path.join(SET, f"pick_{name}.npy"), pick)
                print("exported", name, len(pick), flush=True)


def score():
    res = {}
    for cname in CLASSES:
        ctx = E.Ctx(cname)
        for protocol in ("default", "heldout"):
            vals = {"python": [], "simulink": []}
            for s in B.SEEDS:
                name = f"{cname}_{protocol}_{s}"
                pick = np.load(os.path.join(SET, f"pick_{name}.npy"))
                py = np.load(os.path.join(SET, f"py_{name}.npy"))
                sl = sio.loadmat(os.path.join(SET, f"out_{name}.mat"))["out"].astype(np.float32)
                vals["python"].append(B.metrics(ctx.real[pick], py, s))
                vals["simulink"].append(B.metrics(ctx.real[pick], sl, s))
            for k, v in vals.items():
                v = np.array(v, dtype=float)
                res[f"{cname}|{protocol}|{k}"] = dict(mean=np.nanmean(v, axis=0).tolist(), std=np.nanstd(v, axis=0).tolist())
                m, sd = res[f"{cname}|{protocol}|{k}"]["mean"], res[f"{cname}|{protocol}|{k}"]["std"]
                print(f"{cname:12s} {protocol:8s} {k:9s} Fr {m[0]:.4f} ACF {m[1]:.3f} Disc {m[2]:.3f}+-{sd[2]:.3f} TSTR {m[3]:.4f}",
                      flush=True)
    json.dump(res, open(os.path.join(B.HERE, "results", "exp15_simulink_set.json"), "w"), indent=1)


if __name__ == "__main__":
    {"export": export, "score": score}[sys.argv[1]]()
