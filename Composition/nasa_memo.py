"""
Memorization check of the native NASA model.

For every generated window the Euclidean distance to the nearest training
window (native resolution) is compared with the leave-one-out nearest-neighbour
distance among the real windows of the class. A generator that copies its
training set shows ratios close to zero; ratios around one indicate novel
windows as close to the data as the real windows are to each other.

Usage: python nasa_memo.py <tag> [gs]
"""
import sys

import numpy as np

import nasa_native_train as N

tag = sys.argv[1]
gs = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
x, y = N.load_native("all")
for k, c in enumerate(N.CLASSES):
    real = x[y == k]
    gen = np.load(f"{N.CACHE}/pool_{tag}_g{gs:g}_{c}_0.npy")[:400]
    d_rr = np.sqrt(((real[:, None] - real[None]) ** 2).sum(-1))
    np.fill_diagonal(d_rr, np.inf)
    nn_real = d_rr.min(1)
    nn_gen = np.sqrt(((gen[:, None] - real[None]) ** 2).sum(-1)).min(1)
    print(f"{c:17s} median NN real-real {np.median(nn_real):.3f}  gen-real {np.median(nn_gen):.3f}  "
          f"ratio {np.median(nn_gen) / np.median(nn_real):.2f}  share gen below 5th pct real "
          f"{(nn_gen < np.percentile(nn_real, 5)).mean():.2f}")
