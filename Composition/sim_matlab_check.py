"""
Check of the MATLAB-only path (simulink/tc_prepare.m + run_tc_chain.m).

export: writes simulink/seg_<cls>.mat (generated segments of seed 0) and the
0-based indices of the seed-0 reference subset, to be excluded from pairing.
MATLAB then runs, in simulink/:
  tc_prepare('../cache/bank_<cls>_v5.csv', 'seg_<cls>.mat', 'mio_<cls>.mat', n, 0, ex)
  run_tc_chain('mio_<cls>.mat', 'mout_<cls>.mat')
compare: evaluates mout_<cls>.mat against the reference subset.
"""
import os
import sys

import numpy as np
import scipy.io as sio

import bs_common as B
import tc_eval as E

cname, step = sys.argv[1], sys.argv[2]
seed = 0
ctx = E.Ctx(cname)
N = len(ctx.real)
n = min(N, B.N_MAX)
pick = np.sort(np.random.default_rng(seed).choice(N, n, replace=False)) if N > n else np.arange(N)
sim = os.path.join(B.HERE, "simulink")
if step == "export":
    pool = np.load(os.path.join(E.MB_POOLS, f"pool_{cname}_{seed}.npy")).astype(np.float64)
    sio.savemat(os.path.join(sim, f"seg_{cname}.mat"), dict(segs=pool.reshape(len(pool), -1), exclude=pick[:, None].astype(float), n=float(n)))
    print("exported", n)
else:
    w = sio.loadmat(os.path.join(sim, f"mout_{cname}.mat"))["out"].astype(np.float32)
    m = B.metrics(ctx.real[pick], w, seed)
    print(f"{cname} MATLAB path Fr {m[0]:.4f} ACF {m[1]:.3f} Disc {m[2]:.3f} TSTR {m[3]:.4f}")
