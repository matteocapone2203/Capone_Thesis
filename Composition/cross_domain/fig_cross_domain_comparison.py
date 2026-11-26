"""
Comparison figure of the segment model retrained with the other domains against the
model retrained on split 0 alone.

Left: distance from chance, |accuracy - 0.5|, of the CNN and random-forest
discriminators that separate generated windows from the real windows of the excluded
half (0 is the ideal value, 0.5 means perfectly separable).
Right: downstream F1 on the excluded channels, for generated data alone and for real
plus generated data. Reads cross_domain_retrain/results/cross_domain_summary_xd0.json.

Usage: python fig_cross_domain_comparison.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
SUMMARY = os.path.join(BS, "cross_domain_retrain", "results", "cross_domain_summary_xd0.json")
OUT = os.path.join(HERE, "figures", "fig_cross_domain_comparison.png")
OLD, NEW = "#2a6db0", "#d4691e"
LABEL = {"Erratic_Behavior": "Erratic", "Rare_Events": "Rare Events", "Comm_Gaps": "Comm Gaps"}


def bars(ax, names, old, new, ylabel, title, ref=None):
    """Grouped bars of the scores before and after adding the other-domain segments."""
    x = np.arange(len(names))
    ax.bar(x - 0.19, old, 0.36, color=OLD, label="trained on NASA and ESA segments only")
    ax.bar(x + 0.19, new, 0.36, color=NEW, label="trained with other-domain segments added")
    if ref is not None:
        ax.axhline(ref, color="#888888", lw=1, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


def main():
    """Draw the comparison figure of the cross-domain retraining."""
    s = json.load(open(SUMMARY))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[3, 3, 2.3]))
    for ax, kind, title in ((axes[0], "cnn", "CNN discriminator"), (axes[1], "rf", "Random-forest discriminator")):
        keys = [k for k in s["discriminators"] if k.endswith("|" + kind)]
        names = [LABEL.get(k.split("|")[0], k.split("|")[0]) for k in keys]
        bars(ax, names, [s["discriminators"][k]["without"] for k in keys],
             [s["discriminators"][k]["with_new_domains"] for k in keys],
             "|accuracy - 0.5|  (0 = indistinguishable)", title)
        ax.set_ylim(0, 0.5)
    keys = list(s["downstream"])
    names = [k.replace("|ADOPTED", "\nsynthetic").replace("|REAL+ADOPTED", "\nreal+synth.") for k in keys]
    bars(axes[2], names, [s["downstream"][k]["without"]["f1"] for k in keys],
         [s["downstream"][k]["with_new_domains"]["f1"] for k in keys], "F1 on excluded channels", "Downstream detection")
    axes[2].set_ylim(0, 1)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=9, frameon=False, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT, dpi=150)
    print("saved", OUT)


if __name__ == "__main__":
    main()
