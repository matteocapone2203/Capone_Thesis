"""
Evaluation through the registry, with an explicit configuration and a cache
of the synthetic windows per class, method, protocol and seed.

The synthetic windows of one (configuration, class, method, seed) are saved
to cache/synth/<config key>/<class>/<method>_<seed>.npy together with the
reference indices they were drawn for; a later call with the same reference
reuses them, so adding a metric or a figure does not regenerate the sets.
Metrics are those of bs_common.metrics. Results are written to
results/<tag>.json with the layout of tc_eval.run ("<class>|<method>": mean,
std over the seeds).

Usage: python bs_run.py <classes> <methods> <tag> [--split channel] [--nocache]
"""
import argparse
import json
import os
import time

import numpy as np

import bs_common as B
import bs_config as C
import bs_registry as R

CACHE = os.path.join(B.HERE, "cache", "synth")


def synth(method, ctx, cfg, seed, pick, allowed, use_cache=True):
    path = os.path.join(CACHE, cfg.key(), ctx.cname, f"{method.name}_{seed}.npy")
    ipath = path[:-4] + "_pick.npy"
    if use_cache and os.path.exists(path) and os.path.exists(ipath) and np.array_equal(np.load(ipath), pick):
        return np.load(path)
    w = method.fn()(ctx, seed, len(pick), allowed)
    if use_cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, w)
        np.save(ipath, pick)
    return w


def evaluate(classes, methods, cfg, tag=None, use_cache=True, verbose=True):
    res_path = os.path.join(B.HERE, "results", f"{tag}.json") if tag else None
    res = json.load(open(res_path)) if res_path and os.path.exists(res_path) else {}
    with C.applied(cfg):
        for cname in classes:
            ctx = R.context(cname)
            for name in methods:
                m = R.REGISTRY[name]
                if m.source != B.SOURCE[cname]:
                    continue
                key = f"{cname}|{name}"
                if key in res:
                    continue
                t0, vals = time.time(), []
                for s in cfg.seeds:
                    pick, allowed = R.split(ctx, s, cfg)
                    vals.append(B.metrics(ctx.real[pick], synth(m, ctx, cfg, s, pick, allowed, use_cache), s))
                v = np.array(vals, dtype=float)
                res[key] = dict(mean=np.nanmean(v, axis=0).tolist(), std=np.nanstd(v, axis=0).tolist())
                if res_path:
                    json.dump(res, open(res_path, "w"), indent=1)
                if verbose:
                    mu = res[key]["mean"]
                    print(f"{cname:17s} {name:28s} Fr {mu[0]:.4f} ACF {mu[1]:.3f} Disc {mu[2]:.3f} TSTR {mu[3]:.4f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("classes")
    ap.add_argument("methods")
    ap.add_argument("tag")
    ap.add_argument("--split", default="window", choices=["window", "channel"])
    ap.add_argument("--nocache", action="store_true")
    a = ap.parse_args()
    evaluate(a.classes.split(","), a.methods.split(","), C.Config(split=a.split), a.tag, not a.nocache)
