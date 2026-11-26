"""
Generated NASA segments of the two retrained models next to real segments of the
excluded half of split 0.

Rows per class: real segments of the excluded channels, segments of the model
trained on the split-0 half only, segments of the model trained with the
other-domain segments added. Segments are drawn at random with a fixed seed.
Also prints the per-seed discriminator scores of both models.

Usage: python fig_generated_examples.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, BS)
import bs_common as B  # noqa: E402
import exp18_retrain as R18  # noqa: E402

CLASSES = ("Bias", "Drifting", "Erratic_Behavior", "Spikes")
POOLS_OLD = os.path.join(BS, "cache", "retrain", "pools_ch0")
POOLS_NEW = os.path.join(BS, "cross_domain_retrain", "pools_xd0")
OUT = os.path.join(HERE, "figures", "fig_generated_examples_comparison.png")
NCOL = 6
ROWS = (("real, excluded channels", "#333333"), ("NASA and ESA segments only", "#2a6db0"),
        ("other-domain segments added", "#d4691e"))


def pool(folder, cname):
    """All generated segments of one class over the seeds."""
    return np.concatenate([np.load(os.path.join(folder, f"pool_{cname}_{s}.npy")) for s in B.SEEDS])


def figure():
    """Figure of generated segments of the two retrained models next to real segments."""
    _, meta = B.pool()
    seg = np.load(os.path.join(BS, "cache", "segments.npy"))
    fig, axes = plt.subplots(len(CLASSES) * 3, NCOL, figsize=(15, 2.0 * 3 * len(CLASSES)), sharey=True)
    rng = np.random.default_rng(11)
    for ci, cname in enumerate(CLASSES):
        idx = np.flatnonzero(meta.cls.values == cname)
        real = seg[idx[R18.excluded(cname, "ch0")]]
        sets = (real, pool(POOLS_OLD, cname), pool(POOLS_NEW, cname))
        for ri, (data, (label, color)) in enumerate(zip(sets, ROWS)):
            pick = rng.choice(len(data), min(NCOL, len(data)), replace=False)
            for j in range(NCOL):
                ax = axes[3 * ci + ri, j]
                if j < len(pick):
                    ax.plot(data[pick[j]], color=color, lw=1)
                ax.set_ylim(-0.05, 1.05)
                ax.tick_params(labelsize=6)
                if j == 0:
                    ax.set_title(f"{cname}: {label}", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(OUT, dpi=120)
    print("saved", OUT)


def scores():
    """Print the discriminator scores of the two retrained models."""
    for kind in ("rf", "cnn"):
        new = json.load(open(os.path.join(BS, "cross_domain_retrain", "results", f"heldout_generator_{kind}_xd0.json")))
        old = json.load(open(os.path.join(BS, "results", f"heldout_generator_{kind}_ch0.json")))
        for c in B.CLASSES:
            k = f"{c}|retrained"
            if k in new and k in old:
                print(kind, c, "old", [round(x, 3) for x in old[k]["rows"]], "new", [round(x, 3) for x in new[k]["rows"]],
                      "in use", round(old.get(f"{c}|adopted", {}).get("mean", float("nan")), 3))


if __name__ == "__main__":
    figure()
    scores()
