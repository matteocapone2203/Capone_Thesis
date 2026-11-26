"""
Clean fitting-half downstream test (fitting_clean_test.py, arrangements "all" and
"clean") and labeled-against-nominal contrast (diag_clean_contrast.measures) for the
whole-signal saturation variants of chain_total_clip.py, with the composition in use
(slow-part gain 0.5) of the same day as reference.

Outputs (new names, improve_data/results/fitclean):
  fitclean_totalclip_day<d>_rows.csv, fitclean_totalclip_day<d>_contrast.csv

Usage: python fitting_clean_totalclip.py <day>
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitting_clean_test as FC  # noqa: E402
import diag_clean_contrast as DC  # noqa: E402

FD, W = FC.FD, FC.W


def sources(day):
    """Window files of the configuration in use and of the total saturation variants."""
    out = {"in use (gain 0.5)": FC.SOURCES["in use (gain 0.5)"].format(d=day)}
    pat = os.path.join(FC.R, "totalclip", f"totalclip_windows_*_day{day}.npz")
    for p in sorted(glob.glob(pat)):
        name = os.path.basename(p)[len("totalclip_windows_"):-len(f"_day{day}.npz")]
        out[name] = p
    return out


def main(day):
    """Run the clean downstream test and the label contrast of the total saturation variants."""
    import bs_common as B
    from sklearn.metrics import roc_auc_score
    cu = B.cu
    fit = FD.fitting_channels()
    mp = pd.read_csv(os.path.join(FC.R, "fitdown", "fitdown_mapping.csv"))
    fold = mp.set_index("channel").fold
    Xr, yr, rows_r = W.real_windows(fit, "fitting")
    Fr = cu.extract_features(Xr)
    rfold = np.array([fold[q["channel"]] for q in rows_r])
    rows, crow = [], []
    sets = {"real": (Xr, yr)}
    for name, p in sources(day).items():
        z = np.load(p, allow_pickle=True)
        X, y, ch = z["x"].astype(np.float32), z["label"].astype(int), z["channel"].astype(str)
        sets[name] = (X, y)
        F = cu.extract_features(X)
        gfold = np.array([fold[c] for c in ch])
        base = dict(variant=name, day=day)
        FC.downstream(F, y, Fr, yr, rows, dict(base, arrangement="all", fold=-1))
        for f in (0, 1):
            g, t = gfold == f, rfold == f
            FC.downstream(F[g], y[g], Fr[t], yr[t], rows, dict(base, arrangement="clean", fold=f))
        print(name, "done", flush=True)
    for name, (X, y) in sets.items():
        M = DC.measures(X)
        for k in M.columns:
            crow.append(dict(set=name, measure=k, contrast=roc_auc_score(y, M[k].values),
                             median_labeled=float(np.median(M[k].values[y == 1])),
                             median_nominal=float(np.median(M[k].values[y == 0]))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(FC.OUT, f"fitclean_totalclip_day{day}_rows.csv"), index=False, encoding="utf-8",
              lineterminator="\n")
    cf = pd.DataFrame(crow)
    cf.to_csv(os.path.join(FC.OUT, f"fitclean_totalclip_day{day}_contrast.csv"), index=False, encoding="utf-8",
              lineterminator="\n")
    pd.set_option("display.width", 220)
    print(df.groupby(["measure", "arrangement", "variant"]).value.mean().unstack("variant").round(3).to_string())
    print(cf.pivot(index="measure", columns="set", values="contrast").round(3).to_string())
    print(cf.round(3).to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]))
