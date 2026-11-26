"""
Clean fitting-half downstream test (fitting_clean_test.py, arrangements "all" and
"clean") on the day-3 composed windows of the distance-gain variants without range
saturation, which were not composed for day 3 when fitting_clean_screen.py ran.

Outputs (new names, improve_data/results/fitclean): fitclean_day3_rows.csv

Usage: python fitting_clean_day3.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitting_clean_test as FC  # noqa: E402

FD, W = FC.FD, FC.W
NAMES = ("n050f010s3", "n100f010s3")


def main():
    """Run the clean fitting-half downstream test on the third day."""
    import bs_common as B
    cu = B.cu
    fit = FD.fitting_channels()
    mp = pd.read_csv(os.path.join(FC.R, "fitdown", "fitdown_mapping.csv"))
    fold = mp.set_index("channel").fold
    Xr, yr, rows_r = W.real_windows(fit, "fitting")
    Fr = cu.extract_features(Xr)
    rfold = np.array([fold[q["channel"]] for q in rows_r])
    rows = []
    for name in NAMES:
        p = os.path.join(FC.R, "distgain", f"distgain_windows_{name}_day3.npz")
        z = np.load(p, allow_pickle=True)
        X, y, ch = z["x"].astype(np.float32), z["label"].astype(int), z["channel"].astype(str)
        F = cu.extract_features(X)
        gfold = np.array([fold[c] for c in ch])
        base = dict(folder="distgain", variant=name, day=3)
        FC.downstream(F, y, Fr, yr, rows, dict(base, arrangement="all", fold=-1))
        for f in (0, 1):
            g, t = gfold == f, rfold == f
            FC.downstream(F[g], y[g], Fr[t], yr[t], rows, dict(base, arrangement="clean", fold=f))
        print(name, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(FC.OUT, "fitclean_day3_rows.csv"), index=False, encoding="utf-8", lineterminator="\n")
    print(df.groupby(["measure", "arrangement", "variant"]).value.mean().round(3).to_string())


if __name__ == "__main__":
    main()
