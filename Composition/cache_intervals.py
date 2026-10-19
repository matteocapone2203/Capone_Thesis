"""Detected anomaly interval and 250-sample segment of every pooled real window, as extracted by the official pipeline."""
import os

import numpy as np

import bs_common as B
import common_utils_V3 as cu3

data, meta = B.pool()
iv = np.empty((len(meta), 2), dtype=np.int64)
seg = np.empty((len(meta), 250), dtype=np.float32)
for i in range(len(meta)):
    w = np.asarray(data[i], dtype=np.float32)
    lo, hi = cu3.detect_anomaly_segment(w, meta.cls[i])
    iv[i] = lo, hi
    seg[i] = np.interp(np.linspace(0, 1, 250), np.linspace(0, 1, hi - lo + 1), w[lo:hi + 1])
np.save(os.path.join(B.HERE, "cache", "intervals.npy"), iv)
np.save(os.path.join(B.HERE, "cache", "segments.npy"), seg)
frac = (iv[:, 1] - iv[:, 0] + 1) / B.L
for c in B.CLASSES:
    f = frac[meta.cls.values == c]
    print(f"{c:17s} interval fraction p10={np.percentile(f, 10):.2f} median={np.median(f):.2f} p90={np.percentile(f, 90):.2f} "
          f"whole={np.mean(f > 0.99):.2f}")
