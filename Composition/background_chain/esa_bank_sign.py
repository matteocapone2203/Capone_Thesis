"""
Sign of the relative down toggles in the ESA texture banks of the generator in use.

tc_core.fit_texture stores amp_dn as sgn * median(r[dn]) with sgn = -1 on
residuals below -thr, hence as a positive number, and the acquisition chain
(tc_core.apply_texture, adopted.interval_texture and the Gain of tc_chain.slx)
adds amp_dn * toggles: relative down toggles are replayed upward. Absolute
toggles (abs_dn = 1) replace the value with lvl_dn and are not affected.

The banks bank_<class>_v5.csv are kept; the corrected banks are written as
bank_<class>_v6.csv with amp_dn = -|amp_dn| for the ESA classes. The NASA banks
are copied unchanged (the composition in use for the NASA classes does not
pass through the acquisition chain), so that tc_core.BANK_TAG = "_v6" can be set
for the whole process. adopted.toggle_bank refits toggles_interval_<class>_v6.csv
from the v6 banks and checks the whole-window rates against them; the refit
must equal the v5 table, since only the amplitudes change.

Usage: python esa_bank_sign.py banks           write the v6 banks, count the affected rows, refit and compare the toggle tables
       python esa_bank_sign.py rf              RF protocol of the ESA classes, v5 and v6 banks (TC_SPLIT=channel for held-out channels)
       python esa_bank_sign.py cnn [_v5]       CNN discriminator of the ESA classes with the v6 banks, or with the v5 banks as reference (GPU)
       python esa_bank_sign.py sign            direction of the down toggles in the Simulink outputs, v5 (27 October) against v6
       python esa_bank_sign.py simexport <class>   Simulink inputs with the v6 banks (longrun/simcheck_toggles.export)
       python esa_bank_sign.py simcompare <class>  comparison after run_tc_chain_iv with model tc_chain_bg
Outputs: BaselineStudy/cache/bank_<class>_v6.csv, toggles_interval_<class>_v6.csv,
         background_chain/results/bank_sign_*.json, background_chain/sim/bank_sign/
"""
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, BS)
sys.path.insert(0, os.path.join(BS, "longrun"))
import adopted as A  # noqa: E402
import bs_common as B  # noqa: E402
import tc_core as T  # noqa: E402
import tc_eval as E  # noqa: E402

CACHE = os.path.join(BS, "cache")
RES = os.path.join(HERE, "results")
SIM = os.path.join(HERE, "sim", "bank_sign")
OLD, NEW = "_v5", "_v6"
NAME = "ADOPTEDstit"


def bank_file(cname, tag):
    """Path of the texture bank of one class with a given version tag."""
    return os.path.join(CACHE, f"bank_{cname}{tag}.csv")


def banks():
    """Writes the v6 banks (never over an existing file) and reports the affected rows per ESA class."""
    rep = {}
    for cname in B.CLASSES:
        src, dst = bank_file(cname, OLD), bank_file(cname, NEW)
        if cname not in A.ESA:
            if not os.path.exists(dst):
                shutil.copyfile(src, dst)
            continue
        b = pd.read_csv(src)
        rel = (b.rho_dn > 0) & (b.amp_dn != 0) & (b.abs_dn == 0)
        rep[cname] = dict(rows=int(len(b)), relative_down=int(rel.sum()), share=float(rel.mean()),
                          absolute_down=int(((b.rho_dn > 0) & (b.abs_dn > 0)).sum()),
                          negative_before=int((b.amp_dn < 0).sum()),
                          amp_dn_rel_q50=float(np.median(b.amp_dn[rel] / np.maximum(b.ptp[rel], 1e-12))) if rel.any() else None)
        if not os.path.exists(dst):
            c = b.copy()
            c["amp_dn"] = -np.abs(c["amp_dn"].values)
            c.to_csv(dst, index=False)
        c = pd.read_csv(dst)
        same = [k for k in b.columns if k != "amp_dn"]
        assert np.allclose(c[same].select_dtypes("number").values, b[same].select_dtypes("number").values, equal_nan=True)
        assert (c.amp_dn <= 0).all() and np.allclose(np.abs(c.amp_dn), np.abs(b.amp_dn))
        print(cname, rep[cname], flush=True)
    # Toggle tables refitted from the v6 banks (adopted.toggle_bank checks the rates against the bank).
    T.BANK_TAG = NEW
    for cname in A.ESA:
        new = A.toggle_bank(cname)
        old = pd.read_csv(os.path.join(CACHE, f"toggles_interval_{cname}{OLD}.csv"))
        rep[cname]["toggle_table_max_diff"] = float(np.abs(new.values - old.values).max())
        print(cname, "toggle table max diff", rep[cname]["toggle_table_max_diff"], flush=True)
    os.makedirs(RES, exist_ok=True)
    json.dump(rep, open(os.path.join(RES, "bank_sign_rows.json"), "w", encoding="utf-8", newline="\n"), indent=1)


def _configure():
    """Set the configuration in use and register it in the ESA evaluation loop."""
    A.BACKGROUND, A.IMPULSES, A.TOGGLES = "stationary", "interval", "interval"
    E.METHODS[NAME] = lambda ctx, s, n, a: A.generate(ctx.cname, ctx, s, n, a)
    A.use_adopted_pools()


def rf():
    """RF protocol of the ESA classes with the v5 banks (reference) and the v6 banks, same seeds."""
    _configure()
    suffix = "heldout" if E.SPLIT == "channel" else "default"
    for tag in (OLD, NEW):
        T.BANK_TAG = tag
        A._toggle_bank.clear()
        E.run(list(A.ESA), [NAME], os.path.join("..", "background_chain", "results", f"bank_sign_rf{tag}_{suffix}"),
              save_examples=False)


def cnn(tag=NEW):
    """CNN discriminator of the ESA classes with the given banks (same seeds as longrun/tog_interval.py cnn)."""
    import exp10_noise as NZ
    import exp5_xai as X
    _configure()
    T.BANK_TAG = tag
    out = os.path.join(RES, f"bank_sign_cnn{tag}.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    X.OUT = os.path.join(HERE, "cache", "xai_bank_sign")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in A.ESA:
        key = f"{cname}|{NAME}"
        if key in res:
            continue
        ctx = E.Ctx(cname)
        iv_real = np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
        X.CUR = f"{cname}_{NAME}{tag}"
        rows = []
        for s in X.CNN_SEEDS:
            pick, allowed = NZ.default_split(ctx, s)
            synth, iv_s = A.generate(cname, ctx, s, len(pick), allowed, return_iv=True)
            r = X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)
            r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
            rows.append(r)
        res[key] = rows
        json.dump(res, open(out, "w", encoding="utf-8", newline="\n"), indent=1)
        d = [r["disc"] for r in rows]
        print(f"[CNN] {cname:12s} {tag} {np.mean(d):.3f}+-{np.std(d):.3f}", flush=True)


def _simcheck():
    """Run the Python-Simulink check of the toggle stage with the corrected banks."""
    import simcheck_toggles as ST
    ST.SIM, ST.RES = SIM, os.path.join(RES, "bank_sign_simcheck")
    os.makedirs(ST.SIM, exist_ok=True)
    T.BANK_TAG = NEW
    return ST


def down_shift(io_dir, cname):
    """Median Simulink value during down toggles minus the median with no toggle, per window with relative down toggles."""
    import scipy.io as sio
    tag = f"chk_stit_{cname}"
    I = sio.loadmat(os.path.join(io_dir, f"io_{tag}.mat"))
    O = sio.loadmat(os.path.join(io_dir, f"out_{tag}.mat"))
    par, out = I["par"], O["out"].astype(float)
    on_up, on_dn = O["on_up"].astype(bool), O["on_dn"].astype(bool)
    rel = (par[:, 10] > 0) & (par[:, 11] != 0) & (par[:, 13] == 0)
    shifts = []
    for w in np.flatnonzero(rel):
        dn, rest = on_dn[w], ~on_dn[w] & ~on_up[w]
        if dn.sum() >= 20 and rest.sum() >= 20:
            shifts.append(float(np.median(out[w][dn]) - np.median(out[w][rest])))
    s = np.array(shifts)
    return dict(windows_relative_down=int(rel.sum()), windows_with_20_samples=int(len(s)),
                amp_dn_negative=int((par[rel, 11] < 0).sum()),
                shift_negative=int((s < 0).sum()), shift_positive=int((s > 0).sum()),
                shift_median=float(np.median(s)) if len(s) else None)


def sign():
    """Direction of the down toggles in Simulink: banks of 27 October (v5) against the corrected banks (v6)."""
    old_dir = os.path.join(BS, "simulink")
    rep = {}
    for cname in A.ESA:
        rep[cname] = {"v5": down_shift(old_dir, cname), "v6": down_shift(SIM, cname)}
        print(cname, rep[cname], flush=True)
    json.dump(rep, open(os.path.join(RES, "bank_sign_simulink_direction.json"), "w", encoding="utf-8", newline="\n"),
              indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "simexport":
        _simcheck().export(sys.argv[2])
    elif cmd == "simcompare":
        _simcheck().compare(sys.argv[2])
    elif cmd == "sign":
        sign()
    elif cmd == "cnn" and len(sys.argv) > 2:
        cnn(sys.argv[2])
    else:
        {"banks": banks, "rf": rf, "cnn": cnn}[cmd]()
