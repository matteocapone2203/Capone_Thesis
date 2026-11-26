"""
Simulink check of the NASA segments of the model retrained with the other domains.

The telemetry-only injection of exp29_nasa_injection.py is repeated with the
pools of that model (cross_domain_retrain/pools_xd0): the first window of
seed 0 of every NASA class is exported for simulink/run_nasa_injection_set.m,
which injects the unit shape into the measured angular rate of
sat_model/provapertesi_injm.slx. The comparison reports, per window, the
largest difference between the Simulink faulted rate and the Python one
(relative to the nominal rate range) and between the dataset windows built
from them.

Usage: python simcheck_xd0.py export [m]
       (MATLAB) run_nasa_injection_set('xd0_<class>') for every class
       python simcheck_xd0.py compare
"""
import json
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, BS)
import adopted as A  # noqa: E402
import exp20_injection as I  # noqa: E402
import exp29_nasa_injection as N29  # noqa: E402
import nasa_eval as NE  # noqa: E402

TAG = "xd0"
POOLS = os.path.join(BS, "cross_domain_retrain", f"pools_{TAG}")
OUT = os.path.join(BS, "cross_domain_retrain", "results")
CLASSES = ("Bias", "Drifting", "Erratic_Behavior", "Spikes")
UP = N29.UP


def use_pools():
    """Point the composition to the pools of the model retrained with the other domains."""
    A.pool_path = lambda cname, seed: os.path.join(POOLS, f"pool_{cname}_{seed}.npy")
    A.use_adopted_pools()


def export(m):
    """Export the NASA injection windows of the retrained pools for the Simulink check."""
    use_pools()
    wm, _ = I.nominal()
    for cname in CLASSES:
        ctx = NE.NCtx(cname)
        pick, allowed = NE.split_sets(ctx, 0)
        parts = N29.window_parts(ctx, 0, len(pick), allowed)[:m]
        rng = np.random.default_rng(307)
        py = [N29.to_dataset(N29.injected(wm[:, p["ax"]], p["shape"], int(p["b"].lo), int(p["b"].hi), p["amp"]),
                             p["b"], "", rng) for p in parts]
        name = f"{TAG}_{cname}"
        sio.savemat(os.path.join(N29.SIM, f"io_ninj_{name}.mat"),
                    dict(shape=np.array([p["shape"] for p in parts]),
                         lo=np.array([[int(p["b"].lo) * UP] for p in parts], dtype=float),
                         hi=np.array([[int(p["b"].hi) * UP + UP - 1] for p in parts], dtype=float),
                         amp=np.array([[p["amp"]] for p in parts]),
                         axis=np.array([[p["ax"] + 1] for p in parts], dtype=float),
                         mn=np.array([[p["b"].mn] for p in parts]), ptp=np.array([[p["b"].ptp] for p in parts])))
        np.save(os.path.join(N29.SIM, f"py_ninj_{name}.npy"), np.array(py, dtype=np.float32))
        print("exported", name, len(parts), "windows", flush=True)


def compare():
    """Compare the Python and Simulink injection windows per class."""
    wm, r_nom = I.nominal()
    res = {}
    for cname in CLASSES:
        name = f"{TAG}_{cname}"
        path = os.path.join(N29.SIM, f"out_ninj_{name}.mat")
        if not os.path.exists(path):
            print("missing", path, flush=True)
            continue
        S = sio.loadmat(path)
        py = np.load(os.path.join(N29.SIM, f"py_ninj_{name}.npy")).astype(np.float64)
        io = sio.loadmat(os.path.join(N29.SIM, f"io_ninj_{name}.mat"))
        rows = []
        for i in range(len(py)):
            x = S["wm"][:, i].astype(np.float64)
            ax = int(io["axis"][i, 0]) - 1
            b = type("Row", (), dict(mn=float(io["mn"][i, 0]), ptp=float(io["ptp"][i, 0]), h=0.0, q=0.0))
            sl = N29.to_dataset(x, b, "", None).astype(np.float64)
            lo, hi = int(io["lo"][i, 0]), int(io["hi"][i, 0])
            x_py = N29.injected(wm[:, ax], io["shape"][i], lo // UP, (hi - UP + 1) // UP, float(io["amp"][i, 0]))
            rows.append(dict(axis=ax + 1, interval=[lo, hi],
                             rate_max_diff_rel=float(np.max(np.abs(x - x_py)) / r_nom[ax]),
                             window_max_diff=float(np.max(np.abs(py[i] - sl))),
                             window_range=float(np.ptp(py[i]))))
            print(cname, i, {k: v for k, v in rows[-1].items()}, flush=True)
        res[cname] = rows
    json.dump(res, open(os.path.join(OUT, f"simcheck_{TAG}.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    else:
        compare()
