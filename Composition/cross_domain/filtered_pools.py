"""
Generated segments with the fine noise removed by a running median, and their evaluation.

The NASA segments of both models trained on the split-0 half (the model of split 0,
cache/retrain/pools_ch0, and the model with the other-domain segments added,
cross_domain_retrain/pools_xd0) carry a sample-to-sample jitter that the real
segments do not have (cross_domain/denoise_probe.py). Here a running median of
width MEDIAN is applied after generation to the classes in FILTERED; the other
classes are copied unchanged, since their real segments are as rough as the
generated ones. The source pools are only read; the filtered pools go to new
folders.

The evaluation repeats the split-0 protocol of exp44_heldout_generator.py with the
filtered pools, so that every score is directly comparable with the unfiltered one:

  rf, cnn     discriminators on the excluded half, FILTERED classes only
  downstream  NASA detector with the channel split fixed to 0
  nearest     copying and diversity against the NASA real halves
  report      filtered against unfiltered, per seed

The tags ending in "be" filter Bias and Erratic_Behavior only and keep Spikes
unfiltered; for them only the downstream detector is new, since the other scores
of Bias, Erratic_Behavior and Spikes coincide with existing runs.

Usage: python filtered_pools.py make
       python filtered_pools.py rf|cnn|nearest|downstream <tag>
       python filtered_pools.py report
with <tag> one of TAGS.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, BS)
import bs_common as B  # noqa: E402
import exp18_retrain as R18  # noqa: E402
import exp44_heldout_generator as H  # noqa: E402

ROOT = os.path.join(BS, "cross_domain_retrain")
RES_LOCAL = os.path.join(ROOT, "results")
RES = os.path.join(BS, "results")
MEDIAN = 5
FILTERED = ("Bias", "Erratic_Behavior", "Spikes")
# tag: (source pools, filtered pools, unfiltered discriminator and nearest files, unfiltered downstream file)
TAGS = {
    "xd0_med5": (os.path.join(ROOT, "pools_xd0"), os.path.join(ROOT, "pools_xd0_med5"),
                 os.path.join(RES_LOCAL, "heldout_generator_{kind}_xd0.json"),
                 os.path.join(RES, "cross_domain_downstream_NASA_xd0.json")),
    "ch0_med5": (os.path.join(BS, "cache", "retrain", "pools_ch0"), os.path.join(ROOT, "pools_ch0_med5"),
                 os.path.join(RES, "heldout_generator_{kind}_ch0.json"),
                 os.path.join(RES, "heldout_generator_downstream_NASA_ch0_retrained.json")),
}
# Variants that leave Spikes unfiltered: the running median truncates the narrow generated peaks.
TAGS["xd0_med5be"] = (TAGS["xd0_med5"][0], os.path.join(ROOT, "pools_xd0_med5be")) + TAGS["xd0_med5"][2:]
TAGS["ch0_med5be"] = (TAGS["ch0_med5"][0], os.path.join(ROOT, "pools_ch0_med5be")) + TAGS["ch0_med5"][2:]
FILTERED_BY_TAG = {"xd0_med5be": ("Bias", "Erratic_Behavior"), "ch0_med5be": ("Bias", "Erratic_Behavior")}
LABEL = {"xd0_med5": "other domains added", "ch0_med5": "NASA and ESA segments only",
         "xd0_med5be": "other domains added, Spikes unfiltered", "ch0_med5be": "NASA and ESA segments only, Spikes unfiltered"}

H.ROOT = ROOT
H.RES = RES_LOCAL
H.pool_folder = lambda tag: TAGS[tag][1]
H.sources_of = lambda cname: ("retrained",)
_excluded = R18.excluded
# Both models exclude the channels of split 0; the filter does not change the reference half.
R18.excluded = lambda cname, tag: _excluded(cname, "ch0")


def smooth(x):
    """Running median along time; the output stays inside the range of the input values."""
    return median_filter(x, size=(1, MEDIAN), mode="nearest").astype(x.dtype)


def make():
    """Write the median-filtered copies of the generated pools into new folders."""
    for tag, (src, dst, _, _) in TAGS.items():
        if os.path.abspath(src) == os.path.abspath(dst):
            raise RuntimeError("source and filtered folders coincide")
        os.makedirs(dst, exist_ok=True)
        classes = FILTERED_BY_TAG.get(tag, FILTERED)
        for c in B.CLASSES:
            for s in B.SEEDS:
                out = os.path.join(dst, f"pool_{c}_{s}.npy")
                if os.path.exists(out):
                    continue
                x = np.load(os.path.join(src, f"pool_{c}_{s}.npy"))
                y = smooth(x) if c in classes else x
                np.save(out + ".tmp.npy", y)
                os.replace(out + ".tmp.npy", out)
            print(tag, c, "filtered" if c in classes else "copied", flush=True)


def discriminators(tag, kind):
    """exp44_heldout_generator.discriminators restricted to the filtered classes."""
    import adopted as A

    H.keep_awake()
    path = os.path.join(RES_LOCAL, f"heldout_generator_{kind}_{tag}.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    if kind == "cnn":
        import exp5_xai as X
        X.OUT = os.path.join(ROOT, "saliency")
        os.makedirs(X.OUT, exist_ok=True)
    for cname in FILTERED:
        key = f"{cname}|retrained"
        if key in res:
            continue
        ex = R18.excluded(cname, tag)
        ctx = H.context(cname)
        iv_real = H.real_intervals(cname, ctx)
        t0 = time.time()
        H.use_source("retrained", tag)
        rows = []
        for s in B.SEEDS:
            pick = H.reference(ex, s)
            synth, iv_s = A.generate(cname, ctx, s, len(pick), ~ex, return_iv=True)
            if kind == "rf":
                rows.append(H.rf_disc(ctx.real[pick], synth, s))
            else:
                X.CUR = f"{tag}_retrained_{cname}"
                rows.append(X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)["disc"])
        res[key] = dict(rows=rows, mean=float(np.mean(rows)), std=float(np.std(rows)), n_ref=int(len(pick)))
        json.dump(res, open(path, "w"), indent=1)
        print(f"[{kind} {tag}] {cname:17s} n {len(pick):4d}  {np.mean(rows):.3f}+-{np.std(rows):.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)


def downstream(tag):
    """NASA downstream detector of exp44_heldout_generator.downstream with split 0 and its own output name."""
    import adopted as A  # noqa: F401  (registers ADOPTED in the evaluation loops)
    import exp14_downstream as D

    H.keep_awake()
    workers = int(os.environ.get("EXP44_WORKERS", 4))
    forest, split = D.RandomForestClassifier, D.channel_split
    D.RandomForestClassifier = lambda n, n_jobs, random_state, class_weight: forest(
        n, n_jobs=workers, random_state=random_state, class_weight=class_weight)
    D.channel_split = lambda channels, s, cap=B.N_MAX: split(channels, 0, cap)
    for c in D.CLASSES["NASA"]:
        test, _, allowed = D.channel_split(B.real_class(c)[1].channel.values, 0)
        ex = R18.excluded(c, tag)
        if not ex[test].all() or (allowed & ex).any():
            raise RuntimeError(f"{c}: the downstream split differs from the excluded half of split 0")
    H.use_source("retrained", tag)
    D.run("NASA", H.DOWNSTREAM_SETS["retrained"], tag=f"filtered_downstream_NASA_{tag}")


def load(path):
    """Load a JSON file, or None when it does not exist."""
    return json.load(open(path)) if os.path.exists(path) else None


def report():
    """Summary of the discriminator, downstream and nearest-neighbour results of the filtered pools."""
    out = {}
    for tag, (_, _, disc_ref, down_ref) in TAGS.items():
        row = dict(model=LABEL[tag], discriminators={}, downstream={}, nearest={})
        for kind in ("rf", "cnn"):
            new = load(os.path.join(RES_LOCAL, f"heldout_generator_{kind}_{tag}.json")) or {}
            old = load(disc_ref.format(kind=kind)) or {}
            for c in FILTERED:
                k = f"{c}|retrained"
                if k not in new or k not in old:
                    continue
                diff = np.array(new[k]["rows"]) - np.array(old[k]["rows"])
                row["discriminators"][f"{c}|{kind}"] = dict(
                    filtered=new[k]["mean"], unfiltered=old[k]["mean"], filtered_rows=new[k]["rows"],
                    unfiltered_rows=old[k]["rows"], difference=float(diff.mean()), seeds_better=int((diff < 0).sum()),
                    seeds=int(len(diff)))
                print(f"{tag} {kind:3s} {c:17s} filtered {new[k]['mean']:.3f} unfiltered {old[k]['mean']:.3f} "
                      f"difference {diff.mean():+.3f} (better in {(diff < 0).sum()} of {len(diff)})", flush=True)
        new = load(os.path.join(RES, f"filtered_downstream_NASA_{tag}.json"))
        old = load(down_ref)
        if new and old:
            for st in ("ADOPTED", "REAL+ADOPTED"):
                f_new = np.array([x["f1"] for x in new[st]])
                f_old = np.array([x["f1"] for x in old[st]])
                row["downstream"][st] = dict(filtered=float(f_new.mean()), unfiltered=float(f_old.mean()),
                                             difference=float((f_new - f_old).mean()),
                                             seeds_better=int((f_new > f_old).sum()), seeds=int(len(f_new)))
                print(f"{tag} downstream {st:13s} F1 filtered {f_new.mean():.3f} unfiltered {f_old.mean():.3f}",
                      flush=True)
        new = load(os.path.join(RES_LOCAL, f"heldout_generator_nearest_{tag}.json")) or {}
        old = load(disc_ref.format(kind="nearest")) or {}
        keys = ("copy_of_train", "copy_of_excluded", "closer_to_train", "precision", "recall")
        for c in FILTERED:
            if "retrained" in new.get(c, {}) and "retrained" in old.get(c, {}):
                row["nearest"][c] = dict(filtered={k: new[c]["retrained"][k] for k in keys},
                                         unfiltered={k: old[c]["retrained"][k] for k in keys})
                print(f"{tag} nearest {c:17s} " + "  ".join(
                    f"{k} {new[c]['retrained'][k]:.3f} vs {old[c]['retrained'][k]:.3f}" for k in keys), flush=True)
        out[tag] = row
    json.dump(out, open(os.path.join(RES_LOCAL, "filtered_summary_all.json"), "w"), indent=1)


if __name__ == "__main__":
    mode = sys.argv[1]
    os.makedirs(RES_LOCAL, exist_ok=True)
    if mode == "make":
        make()
    elif mode == "report":
        report()
    else:
        tag = sys.argv[2]
        if tag not in TAGS:
            raise ValueError(tag)
        if mode in ("rf", "cnn"):
            discriminators(tag, mode)
        elif mode == "nearest":
            H.nearest(tag)
        elif mode == "downstream":
            downstream(tag)
        else:
            raise ValueError(mode)
