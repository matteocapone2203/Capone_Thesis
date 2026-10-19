"""
Acquisition-chain generator of ESA fault windows (segment + bank -> window).

Every generated 250-sample segment is paired with a real window of the bank of
its class (drawn among the K_FRAC share of bank windows closest in the segment
descriptors), its slow part is stretched on the anomalous interval of that
window, the linear side fits of that window fill the rest, the acquisition
chain adds the texture fitted on that window, and the composite is mapped to
the value range of that window.

Usage:
  python tc_generate.py <class> <segments.npy> <out_prefix> [--n N] [--seed S] [--simulink]
Writes <out_prefix>.npy (windows x 10000) and <out_prefix>_pairs.csv (bank row
used for every window). With --simulink it also writes <out_prefix>_io.mat, the
input of simulink/run_tc_chain.m, which replays the chain in tc_chain.slx.
"""
import argparse

import numpy as np
import scipy.io as sio

import bs_common as B
import ConditionalDiffusionUNet_Unified as U
import tc_core as T
import tc_eval as E


def generate(cname, pool, n, seed=0, bank_mask=None, simulink=False):
    ctx = E.Ctx(cname)
    rng = np.random.default_rng(seed)
    # Same segment preparation as the evaluation: share of constant segments matched to the class, constant segments snapped.
    segs = U.snap_constant_segments(U.match_constant_fraction(pool, n, ctx.share, rng)).astype(np.float64)
    cand = np.flatnonzero(np.ones(len(ctx.bank), dtype=bool) if bank_mask is None else bank_mask)
    fz = (E.pair_features(segs) - ctx.f_mu) / ctx.f_sd
    k = E.k_pairing(len(cand))
    out = np.empty((len(segs), B.L), dtype=np.float32)
    pairs, slow, imp, par = [], [], [], []
    for i, seg in enumerate(segs):
        d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
        j = cand[rng.choice(np.argsort(d)[:k])]
        b = ctx.bank.iloc[j]
        y = T.compose_slow(seg, int(b.lo), int(b.hi), (b.l_level, b.l_slope, b.r_level, b.r_slope), B.L)
        tex = {key: float(b[key]) for key in T.TEX_KEYS + T.IMP_KEYS}
        pairs.append(j)
        if simulink:
            im = T.impulses(B.L, tex, rng)
            phase, qoff = rng.uniform(0, 2 * np.pi), rng.random() * tex["q"]
            slow.append(y)
            imp.append(im)
            par.append([tex["sigma"], tex["phi"], tex["per_a"], tex["per_p"], phase,
                        tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                        tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                        tex["q"], qoff, 1000 + 10 * i])
            # The impulse train exported to Simulink is also the one of the Python window.
            out[i] = E.normalize(T.apply_texture(y + im, {key: tex[key] for key in T.TEX_KEYS}, rng), b)
        else:
            out[i] = E.normalize(T.apply_texture(y, tex, rng), b)
    io = None
    if simulink:
        io = dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), ptp=ctx.bank.ptp.values[pairs][:, None])
    return out, ctx.bank.iloc[pairs].assign(window=np.arange(len(segs))), io


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cls")
    ap.add_argument("segments")
    ap.add_argument("out_prefix")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--simulink", action="store_true")
    a = ap.parse_args()
    pool = np.load(a.segments).astype(np.float32)
    w, pairs, io = generate(a.cls, pool.reshape(len(pool), -1), a.n, a.seed, simulink=a.simulink)
    np.save(a.out_prefix + ".npy", w)
    pairs.to_csv(a.out_prefix + "_pairs.csv", index=False)
    if io is not None:
        sio.savemat(a.out_prefix + "_io.mat", io)
    print(f"{len(w)} windows written to {a.out_prefix}.npy")
