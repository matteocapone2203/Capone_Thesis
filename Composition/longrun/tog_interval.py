"""
Scores of the adopted ESA composition with the toggles of the acquisition
chain fitted separately inside and outside the fault interval (adopted.py,
ADOPTED_TOG).

tc_core.fit_texture fits one toggle rate on the whole window and
tc_core.toggles replays it uniformly, while in the real windows the toggle
samples are fewer on the sides than inside the interval (share of the toggle
samples on the sides relative to a uniform placement: Anomalies 0.49,
Rare_Events 0.87, Comm_Gaps 0.41). adopted.interval_toggle_fit splits the
toggle masks of the whole-window fit into the interval and the two sides, and
adopted.interval_toggles replays each part with its own rates.

  ADOPTEDsti    stationary background, impulses inside the interval, toggles over the whole window (imp_interval.py)
  ADOPTEDstit   the same, with toggle rates inside and outside the interval

Usage: python tog_interval.py rf      RF protocol (TC_SPLIT=channel for the held-out channels)
       python tog_interval.py cnn     CNN discriminator, default split
       python tog_interval.py shape   side kurtosis and peak of the windows (seed 0, as bg_stationary.py shape)
       python tog_interval.py where   share of the toggle samples on the sides relative to a uniform placement
The scores of ADOPTEDsti are results/longrun_imp_<split>.json and
longrun/results/imp_interval_cnn.json (same seeds).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import adopted as A  # noqa: E402
import bg_stationary as BG  # noqa: E402
import exp10_noise as NZ  # noqa: E402
import tc_core as T  # noqa: E402
import tc_eval as E  # noqa: E402

RES = os.path.join(HERE, "results")
# Set after the import of bg_stationary, which pins the configuration of its own study.
A.BACKGROUND, A.IMPULSES, A.TOGGLES = "stationary", "interval", "interval"
NAME = "ADOPTEDstit"
E.METHODS[NAME] = lambda ctx, s, n, a: A.generate(ctx.cname, ctx, s, n, a)


def rf():
    """Random forest scores of the composition with toggles in the interval."""
    A.use_adopted_pools()
    suffix = "heldout" if E.SPLIT == "channel" else "default"
    E.run(list(A.ESA), [NAME], f"longrun_tog_{suffix}", save_examples=False)


def cnn():
    """Convolutional classifier scores of the composition with toggles in the interval."""
    import exp5_xai as X
    A.use_adopted_pools()
    out = os.path.join(RES, "tog_interval_cnn.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    X.OUT = os.path.join(HERE, "cache", "xai_tog")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in A.ESA:
        key = f"{cname}|{NAME}"
        if key in res:
            continue
        ctx = E.Ctx(cname)
        iv_real = np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
        X.CUR = f"{cname}_{NAME}"
        rows = []
        for s in X.CNN_SEEDS:
            pick, allowed = NZ.default_split(ctx, s)
            synth, iv_s = A.generate(cname, ctx, s, len(pick), allowed, return_iv=True)
            r = X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)
            r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
            rows.append(r)
        res[key] = rows
        json.dump(res, open(out, "w"), indent=1)
        d = [r["disc"] for r in rows]
        print(f"[CNN] {cname:12s} {NAME:11s} {np.mean(d):.3f}+-{np.std(d):.3f}", flush=True)


def shape():
    """Shape statistics of the composition with toggles in the interval."""
    A.use_adopted_pools()
    rows = {}
    for cname in A.ESA:
        ctx = E.Ctx(cname)
        pick, allowed = NZ.default_split(ctx, 0)
        w, iv = A.generate(cname, ctx, 0, len(pick), allowed, return_iv=True)
        v = sum((BG.burst_stats(w[i], *iv[i]) for i in range(len(w))), [])
        rows[cname] = {NAME: dict(sides=len(v), kurtosis_q50=float(np.median([a for a, _ in v])),
                                  kurtosis_q90=float(np.quantile([a for a, _ in v], 0.9)),
                                  peak_q50=float(np.median([b for _, b in v])))}
        r = rows[cname][NAME]
        print(f"{cname:12s} {NAME:11s} sides {r['sides']:4d}  kurtosis q50 {r['kurtosis_q50']:6.1f} "
              f"q90 {r['kurtosis_q90']:6.1f}  peak q50 {r['peak_q50']:5.1f}", flush=True)
    json.dump(rows, open(os.path.join(RES, "tog_interval_shape.json"), "w"), indent=1)


def side_share(w, iv):
    """
    Toggle samples on the sides over the number a uniform placement would put
    there (1 = uniform), with the toggle masks of tc_core.fit_texture refitted
    on every window and only the sides (up, down) whose toggles the fit keeps;
    also the number of windows with toggle samples on the sides and the toggle
    samples per thousand samples on the sides and inside the intervals.
    """
    side, exp, windows, n_in, n_out, tog_in = 0, 0.0, 0, 0, 0, 0
    for x, (lo, hi) in zip(w, iv):
        x = np.asarray(x, dtype=np.float64)
        hi = min(int(hi), len(x) - 1)
        n_in += hi + 1 - lo
        n_out += len(x) - (hi + 1 - lo)
        tex, up, dn = T.fit_texture(x, T.slow_part(x), return_masks=True)
        m = (up if tex["rho_up"] > 0 else False) | (dn if tex["rho_dn"] > 0 else False)
        if not np.any(m):
            continue
        n_tog, n_side = int(m.sum()), int(m.sum() - m[lo:hi + 1].sum())
        side += n_side
        tog_in += n_tog - n_side
        exp += n_tog * (1.0 - (hi + 1 - lo) / len(x))
        windows += int(n_side > 0)
    return dict(ratio=side / max(exp, 1e-12), windows_with_side_toggles=windows,
                per_mille_sides=1000.0 * side / max(n_out, 1), per_mille_inside=1000.0 * tog_in / max(n_in, 1))


def where():
    """Share of the toggle samples on the sides, real windows and the two configurations (seed 0, default split)."""
    A.use_adopted_pools()
    res = {}
    for cname in A.ESA:
        ctx = E.Ctx(cname)
        pick, allowed = NZ.default_split(ctx, 0)
        lohi = ctx.bank[["lo", "hi"]].values.astype(int)
        res[cname] = {"real": side_share(ctx.real[pick], lohi[pick])}
        try:
            for mode in ("window", "interval"):
                A.TOGGLES = mode
                w, iv = A.generate(cname, ctx, 0, len(pick), allowed, return_iv=True)
                res[cname][mode] = side_share(w, iv)
        finally:
            A.TOGGLES = "interval"
        for k, v in res[cname].items():
            print(f"{cname:12s} {k:9s} " + "  ".join(f"{a} {b:.3f}" for a, b in v.items()), flush=True)
    json.dump(res, open(os.path.join(RES, "tog_interval_where.json"), "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    {"rf": rf, "cnn": cnn, "shape": shape, "where": where}[sys.argv[1]]()
