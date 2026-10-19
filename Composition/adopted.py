"""
Adopted configuration of the composition: one entry point for every class.

    Anomalies, Rare_Events   acquisition chain on the satellite dynamics with the
                             edge-preserving stretch and side anchoring at the
                             interval ends (signed steps of the paired real window)
    Comm_Gaps                acquisition chain on the satellite dynamics, unchanged
    Bias, Drifting, Spikes   NASA composition with paired outside parts, official segments
    Erratic_Behavior         NASA composition with paired outside parts, segments of the
                             fine-tuned model (window discriminator on the hard classes)

The segment pools of the configuration are copied into adopted/pools (official
pools for every class except Erratic_Behavior, whose pools come from the
fine-tuned model); the official pools are only read.

Usage: python adopted.py pools                   copy the pools of the configuration
       python adopted.py eval                    RF protocol (TC_SPLIT / NT_SPLIT select the split)
       python adopted.py cnn                     CNN discriminator, default split
       python adopted.py steps                   level steps at the interval ends (seed 0)
       python adopted.py simexport | simcompare <class>   Simulink check of the anchored composition
"""
import json
import os
import shutil
import sys

import numpy as np

import bs_common as B
import ConditionalDiffusionUNet_Unified as U
import exp10_noise as NZ
import exp13_finetune as F13
import exp22_edges as X22
import exp7_nasa_outside as N7
import nasa_eval as NE
import tc_core as T
import tc_eval as E
import tc_sat as S

HERE = os.path.join(B.HERE, "adopted")
POOLS = os.path.join(HERE, "pools")
FT_POOLS = os.path.join(B.HERE, "cache", "ft19pools", "winr")
RES = os.path.join(B.HERE, "results")

ESA = ("Anomalies", "Rare_Events", "Comm_Gaps")
NASA = ("Bias", "Drifting", "Erratic_Behavior", "Spikes")
# Composition and segment source of every class.
CONFIG = {"Anomalies": ("TCSna", "official"), "Rare_Events": ("TCSna", "official"), "Comm_Gaps": ("TCSn", "official"),
          "Bias": ("N3p", "official"), "Drifting": ("N3p", "official"),
          "Erratic_Behavior": ("N3p", "finetuned"), "Spikes": ("N3p", "official")}


def pool_path(cname, seed):
    return os.path.join(POOLS, f"pool_{cname}_{seed}.npy")


def copy_pools():
    os.makedirs(POOLS, exist_ok=True)
    for cname, (_, src) in CONFIG.items():
        for s in B.SEEDS:
            if not os.path.exists(pool_path(cname, s)):
                d = FT_POOLS if src == "finetuned" else F13.OFFICIAL_POOLS
                shutil.copyfile(os.path.join(d, f"pool_{cname}_{s}.npy"), pool_path(cname, s))
    json.dump(CONFIG, open(os.path.join(HERE, "config.json"), "w"), indent=1)
    print("pools in", POOLS, flush=True)


def use_adopted_pools():
    E.segments_for = lambda ctx, seed, n, rng: U.snap_constant_segments(
        U.match_constant_fraction(np.load(pool_path(ctx.cname, seed)), n, ctx.share, rng))
    NE.gen_pool = lambda cname, seed: np.load(pool_path(cname, seed))


def _nasa(ctx, s, n, allowed, return_iv=False):
    return N7.method(ctx, s, n, allowed, "paired", return_iv=return_iv)


def generate(cname, ctx, seed, n, allowed, return_iv=False):
    """Synthetic windows of one class with the adopted configuration."""
    if cname in ESA:
        return X22.METHODS[CONFIG[cname][0]](ctx, seed, n, allowed, return_iv=return_iv)
    return _nasa(ctx, seed, n, allowed, return_iv=return_iv)


# Registration under one name, so that the evaluation loops of tc_eval and nasa_eval can run it.
E.METHODS["ADOPTED"] = lambda ctx, s, n, a: generate(ctx.cname, ctx, s, n, a)
NE.METHODS["ADOPTED"] = lambda ctx, s, n, a: generate(ctx.cname, ctx, s, n, a)


def evaluate():
    use_adopted_pools()
    suffix = "heldout" if (E.SPLIT == "channel" or NE.SPLIT == "channel") else "default"
    E.run(list(ESA), ["ADOPTED"], f"adopted_{suffix}")
    NE.run(list(NASA), ["ADOPTED"], f"adopted_{suffix}")


def cnn():
    import exp5_xai as X
    use_adopted_pools()
    path = os.path.join(RES, "adopted_cnn.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    X.OUT = os.path.join(HERE, "saliency")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in CONFIG:
        if cname in res:
            continue
        X.CUR = cname
        if cname in ESA:
            ctx = E.Ctx(cname)
            iv_real = np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
            split = lambda s: NZ.default_split(ctx, s)
        else:
            ctx = NE.NCtx(cname)
            iv_real = N7.class_intervals(cname)
            split = lambda s: NE.split_sets(ctx, s)
        rows = []
        for s in X.CNN_SEEDS:
            pick, allowed = split(s)
            synth, iv_s = generate(cname, ctx, s, len(pick), allowed, return_iv=True)
            r = X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)
            r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
            rows.append(r)
        res[cname] = rows
        json.dump(res, open(path, "w"), indent=1)
        d = [r["disc"] for r in rows]
        print(f"[CNN] {cname:17s} {np.mean(d):.3f}+-{np.std(d):.3f}", flush=True)


def step_report():
    """Median level step at the interval ends (relative to the range), real and adopted, seed 0, default split."""
    use_adopted_pools()
    res = {}
    for cname in ESA:
        ctx = E.Ctx(cname)
        pick, allowed = NZ.default_split(ctx, 0)
        lohi = ctx.bank[["lo", "hi"]].values.astype(int)
        real = np.concatenate([X22.steps(ctx.real[p].astype(float), *lohi[p]) for p in pick])
        w, iv = generate(cname, ctx, 0, len(pick), allowed, return_iv=True)
        syn = np.concatenate([X22.steps(w[i].astype(float), *iv[i]) for i in range(len(w))])
        res[cname] = dict(real=float(np.median(real)), adopted=float(np.median(syn)))
        print(f"{cname:12s} step real {res[cname]['real']:.4f} adopted {res[cname]['adopted']:.4f}", flush=True)
    json.dump(res, open(os.path.join(RES, "adopted_steps.json"), "w"), indent=1)


# ----------------------------------------------------------------------------------------- Simulink check

def simexport(cname, n=60):
    """Inputs of run_tc_chain (seed 0, first n reference windows) with the adopted stretch and anchoring."""
    import scipy.io as sio
    use_adopted_pools()
    ctx = E.Ctx(cname)
    pick, allowed = NZ.default_split(ctx, 0)
    T.segment_slow = X22.segment_slow_sp
    S.sat_slow = X22.anchored_sat_slow(X22.real_jumps(cname, ctx.real, ctx.bank))
    try:
        parts, rng = NZ.window_parts(ctx, 0, len(pick), allowed, *NZ.MODES["TCSn"])
    finally:
        T.segment_slow, S.sat_slow = X22._orig, X22._sat_slow
    slow, imp, par, ptp, py, iv = [], [], [], [], [], []
    for i, (y, tex, noise, b) in enumerate(parts[:n]):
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
        py.append(E.normalize(T.apply_texture(y + drive, base, rng), b))
    tag = f"adopted_{cname}"
    sim = os.path.join(B.HERE, "simulink")
    sio.savemat(os.path.join(sim, f"io_{tag}.mat"),
                dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), ptp=np.array(ptp)[:, None]))
    np.save(os.path.join(sim, f"py_{tag}.npy"), np.array(py, dtype=np.float32))
    np.save(os.path.join(sim, f"iv_{tag}.npy"), np.array(iv))
    print("exported", tag, len(slow), "windows", flush=True)


def simcompare(cname):
    """Agreement of the Python and Simulink chain outputs and their level steps at the interval ends."""
    import scipy.io as sio
    sim = os.path.join(B.HERE, "simulink")
    tag = f"adopted_{cname}"
    py = np.load(os.path.join(sim, f"py_{tag}.npy")).astype(float)
    sl = sio.loadmat(os.path.join(sim, f"out_{tag}.mat"))["out"].astype(float)
    iv = np.load(os.path.join(sim, f"iv_{tag}.npy"))
    st = {k: np.concatenate([X22.steps(w[i], *iv[i]) for i in range(len(w))]) for k, w in (("python", py), ("simulink", sl))}
    fp, fs = B.cu.extract_features(py.astype(np.float32)), B.cu.extract_features(sl.astype(np.float32))
    res = dict(step_q50_python=float(np.median(st["python"])), step_q50_simulink=float(np.median(st["simulink"])),
               std_rel_diff=float(np.median(np.abs(fp[:, 1] - fs[:, 1]) / np.maximum(fp[:, 1], 1e-9))),
               lag1_abs_diff=float(np.median(np.abs(fp[:, 5] - fs[:, 5]))),
               corr=float(np.median([np.corrcoef(a, b)[0, 1] for a, b in zip(py, sl)])))
    print(tag, {k: round(v, 4) for k, v in res.items()}, flush=True)
    json.dump(res, open(os.path.join(RES, f"adopted_simulink_{cname}.json"), "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("simexport", "simcompare"):
        (simexport if cmd == "simexport" else simcompare)(sys.argv[2])
    else:
        {"pools": copy_pools, "eval": evaluate, "cnn": cnn, "steps": step_report}[cmd]()
