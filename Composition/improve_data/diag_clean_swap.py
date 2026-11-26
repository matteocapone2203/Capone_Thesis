"""
Diagnostic: which part of the composed training set limits the clean downstream test.

Clean arrangement of fitting_clean_test.py (test on the real windows of fold f, no
overlap with the background sources). Training sets, each for fold f:
  composed            all composed windows of fold f (the clean test itself)
  real                real windows of the other fold (reference ceiling, other channels)
  composed nominal    composed nominal windows of fold f + real labeled windows of the
                      other fold
  composed labeled    composed labeled windows of fold f + real nominal windows of the
                      other fold
The real windows of the other fold are never part of the test set, so that no
training window is a test window. Real windows are used here only as a diagnostic
reference, not as a background source.

Composed windows: in use (slow-part gain 0.5) and no gain, results/fitdown, three days.

Outputs (new names, improve_data/results/fitclean): diag_clean_swap_rows.csv,
diag_clean_swap_rows_limiter.csv (second run)

Usage: python diag_clean_swap.py [limiter]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitting_clean_test as FC  # noqa: E402

FD, W = FC.FD, FC.W
SOURCES = {
    "in use (gain 0.5)": FC.SOURCES["in use (gain 0.5)"],
    "no gain": FC.SOURCES["no gain"],
}
# Second run (argument "limiter"): limiter and the distance gain with range saturation.
SOURCES_2 = {
    "limiter 0.01": FC.SOURCES["limiter 0.01"],
    "distance gain and range saturation": FC.SOURCES["distance gain and range saturation"],
}


def main(second=False):
    """Swap parts of the composed training set and measure the clean downstream test."""
    import bs_common as B
    sources = SOURCES_2 if second else SOURCES
    suffix = "_limiter" if second else ""
    cu = B.cu
    fit = FD.fitting_channels()
    mp = pd.read_csv(os.path.join(FC.R, "fitdown", "fitdown_mapping.csv"))
    fold = mp.set_index("channel").fold
    Xr, yr, rows_r = W.real_windows(fit, "fitting")
    Fr = cu.extract_features(Xr)
    rfold = np.array([fold[q["channel"]] for q in rows_r])
    rows = []
    for f in (0, 1):
        t, o = rfold == f, rfold != f
        FC.downstream(Fr[o], yr[o], Fr[t], yr[t], rows, dict(variant="real", day=0, training="real", fold=f))
    for name, pat in sources.items():
        for d in (1, 2, 3):
            z = np.load(pat.format(d=d), allow_pickle=True)
            X, y, ch = z["x"].astype(np.float32), z["label"].astype(int), z["channel"].astype(str)
            F = cu.extract_features(X)
            gfold = np.array([fold[c] for c in ch])
            base = dict(variant=name, day=d)
            for f in (0, 1):
                g, t, o = gfold == f, rfold == f, rfold != f
                FC.downstream(F[g], y[g], Fr[t], yr[t], rows, dict(base, training="composed", fold=f))
                gn, rl = g & (y == 0), o & (yr == 1)
                FC.downstream(np.vstack([F[gn], Fr[rl]]), np.r_[y[gn], yr[rl]], Fr[t], yr[t], rows,
                              dict(base, training="composed nominal", fold=f))
                gl, rn = g & (y == 1), o & (yr == 0)
                FC.downstream(np.vstack([F[gl], Fr[rn]]), np.r_[y[gl], yr[rn]], Fr[t], yr[t], rows,
                              dict(base, training="composed labeled", fold=f))
            print(name, d, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(FC.OUT, f"diag_clean_swap_rows{suffix}.csv"), index=False, encoding="utf-8",
              lineterminator="\n")
    m = df.groupby(["measure", "variant", "training", "day"]).value.mean().unstack("day")
    pd.set_option("display.width", 200)
    print(m.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:2] == ["limiter"])
