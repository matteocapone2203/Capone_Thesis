"""
Fresh segment pools of the generator in use for the incident classes of the long streams.

The streams draw their fault shapes from six pre-sampled pools per class
(adopted/pools, copies of the official pools for Anomalies, Rare_Events and
Comm_Gaps). Many plan draws therefore reuse the same segments. This script samples
further pools from the same official model with the same sampler and guidance, with
seeds that the existing pools do not use. Existing pools are only read; new pools go
to frozen_generator/pools_fresh.

Modes:
  check    samples the first chunk of seed 0 of one class and compares it with the
           existing official pool, which tells whether the recipe reproduces it
  sample   samples the pools of the given seeds for the given classes

Usage: python fresh_pools.py check Comm_Gaps
       python fresh_pools.py sample --classes Anomalies Rare_Events Comm_Gaps --seeds 100 101 102
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, BS)

OUT = os.path.join(HERE, "pools_fresh")
RES = os.path.join(HERE, "results")
CLASSES = ("Anomalies", "Rare_Events", "Comm_Gaps")
USED_SEEDS = set(range(0, 6))


def keep_awake():
    """Prevent the system from sleeping during the run."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def model():
    """Load the segment model in use in evaluation mode."""
    import exp13_finetune as F
    net, ck = F.load_model(F.OFFICIAL)
    net.eval()
    return F, net, ck


def check(cname):
    """Compare a fresh pool of one class with the existing pool of the same model."""
    F, net, ck = model()
    ci = ck["class_names"].index(cname)
    ref = np.load(os.path.join(F.OFFICIAL_POOLS, f"pool_{cname}_0.npy"), mmap_mode="r")
    n = min(400, len(ref))
    t0 = time.time()
    x = F.gen(net, ci, n, 0, F.GUIDANCE[cname])
    sec = time.time() - t0
    d = np.abs(x - np.asarray(ref[:n], dtype=np.float32))
    out = dict(cls=cname, n=int(n), seg_len=int(x.shape[1]), pool_rows=int(len(ref)), seconds=round(sec, 1),
               max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()),
               reproduces=bool(d.max() < 1e-4))
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, f"fresh_pools_check_{cname}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out), flush=True)


def sample(classes, seeds):
    """Generate fresh pools for the given classes with seeds not used by the existing pools."""
    clash = sorted(set(seeds) & USED_SEEDS)
    if clash:
        raise ValueError(f"seeds already used by the existing pools: {clash}")
    keep_awake()
    F, net, ck = model()
    os.makedirs(OUT, exist_ok=True)
    log = []
    for cname in classes:
        ci = ck["class_names"].index(cname)
        n = len(np.load(os.path.join(F.OFFICIAL_POOLS, f"pool_{cname}_0.npy"), mmap_mode="r"))
        for s in seeds:
            path = os.path.join(OUT, f"pool_{cname}_{s}.npy")
            if os.path.exists(path):
                print("exists", path, flush=True)
                continue
            t0 = time.time()
            x = F.gen(net, ci, n, s, F.GUIDANCE[cname])
            np.save(path + ".tmp.npy", x)
            os.replace(path + ".tmp.npy", path)
            log.append(dict(cls=cname, seed=s, rows=int(n), seconds=round(time.time() - t0, 1)))
            print(json.dumps(log[-1]), flush=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(RES, f"fresh_pools_log_{stamp}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(log, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "sample"])
    ap.add_argument("cname", nargs="?", default="Comm_Gaps")
    ap.add_argument("--classes", nargs="+", default=list(CLASSES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[])
    a = ap.parse_args()
    if a.mode == "check":
        check(a.cname)
    else:
        sample(a.classes, a.seeds)
