"""
Shares of constant, stepwise and oscillating windows produced by a composition
of tc_eval.py / tc_sat.py, against those of the reference windows. CPU only:
the metrics are not computed.

Usage: python tc_modes.py <class> <methods> [channel]
"""
import sys

import numpy as np

import bs_common as B
import ConditionalDiffusionUNet_Unified as U
import tc_eval as E
import tc_sat  # noqa: F401  (registers TCS and TCS0)


def shares(x):
    return np.bincount(U.segment_modes(x, plateau_tol=1e-3), minlength=3) / len(x)


def run(cname, methods, split):
    ctx = E.Ctx(cname)
    N = len(ctx.real)
    for mname in methods:
        syn, ref = [], []
        for s in B.SEEDS:
            if split == "channel":
                ch = np.unique(ctx.meta.channel.values)
                rs = np.random.default_rng(s)
                half = set(rs.choice(ch, len(ch) // 2, replace=False))
                in_ref = np.array([c in half for c in ctx.meta.channel.values])
                pick = np.flatnonzero(in_ref)
                if len(pick) > B.N_MAX:
                    pick = np.sort(rs.choice(pick, B.N_MAX, replace=False))
                allowed = ~in_ref
            else:
                n = min(N, B.N_MAX)
                pick = np.sort(np.random.default_rng(s).choice(N, n, replace=False)) if N > n else np.arange(N)
                allowed = np.ones(N, dtype=bool)
                allowed[pick] = False
            syn.append(shares(E.METHODS[mname](ctx, s, len(pick), allowed)))
            ref.append(shares(ctx.real[pick]))
        a, r = np.mean(syn, axis=0), np.mean(ref, axis=0)
        print(f"{cname} {mname} {split or 'default'}  synth {a.round(3).tolist()}  real {r.round(3).tolist()}", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2].split(","), sys.argv[3] if len(sys.argv) > 3 else "")
