"""
Distribution distance between real and placed interval durations on the fitting half.

Reads duration_check_intervals.npz (synced variant) and
duration_check_beta_intervals.npz (beta copula variant) and compares, per
seed and incident type, the base-10 logarithm of the interval durations:
  ks         two-sample Kolmogorov-Smirnov statistic
  w1         Wasserstein distance between the log10 durations (decades)
  median     ratio of the generated median to the real median
Only the fitting half is involved. Output: results/duration_distance.csv
Usage: python duration_distance.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FILES = {"synced": "duration_check_intervals.npz", "beta copula": "duration_check_beta_intervals.npz",
         "beta distribution": "duration_check_betad_intervals.npz"}


def main():
    """Distribution distances between real and placed durations for every variant."""
    rows = []
    for variant, f in FILES.items():
        if not os.path.exists(os.path.join(OUT, f)):
            continue
        z = np.load(os.path.join(OUT, f))
        keys = sorted({k.rsplit("__", 1)[0] for k in z.keys()})
        for key in keys:
            seed, typ = key.split("__")
            r, g = z[f"{key}__real"], z.get(f"{key}__placed")
            if g is None:
                continue
            r, g = r[r > 0], g[g > 0]
            if len(r) == 0 or len(g) == 0:
                continue
            lr, lg = np.log10(r), np.log10(g)
            rows.append(dict(variant=variant, seed=int(seed), type=typ, real=len(r), generated=len(g),
                             ks=float(stats.ks_2samp(lr, lg).statistic),
                             w1=float(stats.wasserstein_distance(lr, lg)),
                             median=float(np.median(g) / np.median(r))))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "duration_distance.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 200)
    print(d.groupby(["type", "variant"])[["ks", "w1", "median"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
