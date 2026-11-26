"""
Separation of the nominal-window gap of the fitting-half downstream test into a
chain part and a pairing part.

Each composed channel c takes its background bank from its partner p (the
channel whose intervals it receives). Per channel, on nominal windows:
  chain gap    composed c against real p (same source bank: error of the chain)
  pairing gap  real c against real p (different channel: error of the pairing)
  total gap    composed c against real c
for the median std, lag1 and mean of the normalized windows, plus the forest
score on nominal windows when the real reference is the partner set (the real
windows of every p, repeated as many times as p is used) instead of the real
channel set.

Outputs (improve_data/results/fitdown): diag_chainpair_channels_<kind>_day<d>.csv,
diag_chainpair_forest_<kind>_day<d>.csv
Usage: python diag_chain_vs_pairing.py <day> [kind]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, BS)
import diag_nominal_gap as DG  # noqa: E402
import fitting_downstream as FD  # noqa: E402

W = FD.W


def main(day, kind):
    """Split the nominal-window gap of one day into chain and pairing parts."""
    import bs_common as B
    cu = B.cu
    fit = FD.fitting_channels()
    mp = pd.read_csv(os.path.join(FD.OUT, "fitdown_mapping.csv")).set_index("channel").source
    Xr, yr, rows = W.real_windows(fit, "fitting")
    rch = np.array([q["channel"] for q in rows])
    z = np.load(os.path.join(FD.OUT, f"fitdown_windows_{kind}_day{day}.npz"))
    Xg, yg, cg = z["x"].astype(np.float64), z["label"], z["channel"]
    Xr, rch = Xr[yr == 0].astype(np.float64), rch[yr == 0]
    Xg, cg = Xg[yg == 0], cg[yg == 0]
    Fr, Fg = cu.extract_features(Xr), cu.extract_features(Xg)
    feats = {"std": 1, "lag1": 5, "mean": 0}
    med = lambda F, m, i: float(np.median(F[m, i])) if m.any() else np.nan
    recs = []
    for c in fit:
        p = mp[c]
        r = dict(channel=c, partner=p, n_composed=int((cg == c).sum()), n_real=int((rch == c).sum()),
                 n_real_partner=int((rch == p).sum()))
        for n, i in feats.items():
            r[f"{n} composed"] = med(Fg, cg == c, i)
            r[f"{n} real"] = med(Fr, rch == c, i)
            r[f"{n} real partner"] = med(Fr, rch == p, i)
        recs.append(r)
    d = pd.DataFrame(recs)
    for n in feats:
        d[f"{n} chain gap"] = d[f"{n} composed"] - d[f"{n} real partner"]
        d[f"{n} pairing gap"] = d[f"{n} real"] - d[f"{n} real partner"]
    d.to_csv(os.path.join(FD.OUT, f"diag_chainpair_channels_{kind}_day{day}.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["channel", "partner", "n_composed", "n_real", "std composed", "std real partner", "std real",
            "lag1 composed", "lag1 real partner", "lag1 real"]
    print(d[cols].round(3).to_string())
    w = d.n_composed / d.n_composed.sum()
    for n in feats:
        a = d[f"{n} chain gap"].abs()
        b = d[f"{n} pairing gap"].abs()
        print(f"{n}: weighted mean |chain gap| {np.nansum(w * a):.3f}, |pairing gap| {np.nansum(w * b):.3f}, "
              f"signed chain {np.nansum(w * d[f'{n} chain gap']):.3f}")
    # Real reference with the partner composition: real windows of p for every composed window of c.
    rng = np.random.default_rng(0)
    idx = []
    for c in fit:
        n = int((cg == c).sum())
        pool = np.flatnonzero(rch == mp[c])
        if n and len(pool):
            idx += list(rng.choice(pool, n, replace=len(pool) < n))
    keep = np.isin(cg, [c for c in fit if (rch == mp[c]).any()])
    out = [dict(reference="real channel set", value=DG.forest(Fr, Fg, list(range(6)))),
           dict(reference="real partner set", value=DG.forest(Fr[idx], Fg[keep], list(range(6))))]
    for i, nme in enumerate(DG.NAMES):
        out.append(dict(reference=f"real partner set, without {nme}",
                        value=DG.forest(Fr[idx], Fg[keep], [k for k in range(6) if k != i])))
    o = pd.DataFrame(out)
    o.to_csv(os.path.join(FD.OUT, f"diag_chainpair_forest_{kind}_day{day}.csv"), index=False)
    print(o.round(3).to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), a[1] if len(a) > 1 else "gain")
