"""
Figures of the final configuration.

    fig_improve_junction.png   level steps at the interval ends, Anomalies and Rare_Events
    fig_improve_erratic.png    Erratic_Behavior segments of the official and window-level fine-tuned models
    fig_improve_finetune2.png  window-level fine-tuning: selection scores per class and checkpoint
    fig_improve_final.png      base composition against the final configuration, three discriminators

The figures are written to figs/final under the names above.

Usage: python figures_final.py
"""
import json
import os
import shutil

import numpy as np
import matplotlib.pyplot as plt

import compare_new_vs_old as C
import exp7_nasa_outside as N7
import nasa_eval as NE

C.OUT = os.path.join(C.B.HERE, "figs", "final")
C.OLD_L, C.NEW_L = "linear stretch, not anchored", "edge-preserving stretch, anchored"
OFF_L, FT_L = "official model", "fine-tuned on windows"
LABEL = {c: c.replace("_", " ") for c in C.CLASSES}

# Base composition (chain with AR(1) noise for ESA, flat background for NASA):
# forest default, forest held-out, network default.
BASE = {"Anomalies": (0.166, 0.211, 0.349), "Rare_Events": (0.137, 0.228, 0.361), "Comm_Gaps": (0.068, 0.076, 0.060),
        "Bias": (0.296, 0.329, 0.368), "Drifting": (0.178, 0.236, 0.100), "Erratic_Behavior": (0.316, 0.350, 0.410),
        "Spikes": (0.336, 0.354, 0.442)}


def publish(name, target):
    src = os.path.join(C.OUT, name)
    dst = os.path.join(C.OUT, target)
    shutil.copyfile(src, dst)
    print("written", dst, flush=True)


def final_scores():
    d = C.load("adopted_default.json")
    h = C.load("adopted_heldout.json")
    n = C.load("adopted_cnn.json")
    return {c: (d[f"{c}|ADOPTED"]["mean"][2], h[f"{c}|ADOPTED"]["mean"][2],
                float(np.mean([r["disc"] for r in n[c]]))) for c in C.CLASSES}


def fig_final():
    fin = final_scores()
    titles = ("Forest, default protocol", "Forest, held-out channels", "Network, default protocol")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    x = np.arange(len(C.CLASSES))
    for k, (ax, title) in enumerate(zip(axes, titles)):
        for i, c in enumerate(C.CLASSES):
            for v, col, dx in ((BASE[c][k], C.OLD_C, -0.19), (fin[c][k], C.NEW_C, 0.19)):
                ax.bar(i + dx, v, 0.36, color=col)
                ax.text(i + dx, v + 0.006, f"{v:.2f}", ha="center", fontsize=6, color=C.INK, rotation=90)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(x, [LABEL[c].replace(" ", "\n") for c in C.CLASSES], fontsize=7.5)
        ax.yaxis.grid(True, color=C.GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("|accuracy - 0.5|  (lower is better)", fontsize=8.5)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=C.OLD_C), plt.Rectangle((0, 0), 1, 1, color=C.NEW_C)],
               ["base composition", "final configuration"], fontsize=8, frameon=False, ncol=2, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(C.OUT, "final.png"), dpi=200)
    plt.close(fig)


def fig_finetune():
    sel = C.load("exp19_select_winr.json")
    chosen = C.load("exp19_selection_winr.json")
    its = sorted({int(k.split("|")[1]) for k in sel})
    adv = ("Bias", "Spikes", "Rare_Events")
    cols = dict(zip(C.CLASSES, ["#2a6fb0", "#5aa0d8", "#7fb77e", "#c08a2a", "#9a6fb0", "#c0392b", "#555555"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, key, title in zip(axes, ("window", "segment"), ("composed windows", "segments")):
        for c in C.CLASSES:
            y = [np.mean(sel[f"{c}|{it}"][key]) for it in its]
            lw = 2.0 if c == "Erratic_Behavior" else 1.1
            ax.plot(its, y, color=cols[c], lw=lw, ls="-" if c in adv else "--", marker="o", ms=2.5, label=LABEL[c])
            j = its.index(chosen[c])
            ax.plot(its[j], y[j], "o", ms=8, mfc="none", mec=cols[c], mew=1.3)
        ax.set_title(f"score on the {title}, selection seeds", fontsize=9)
        ax.set_xlabel("iteration", fontsize=8.5)
        ax.grid(True, color=C.GRID, lw=0.6)
    axes[0].set_ylabel("|accuracy - 0.5|", fontsize=8.5)
    axes[1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(C.OUT, "finetune2.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_erratic(seed=0):
    cname = "Erratic_Behavior"
    _, meta = C.B.pool()
    real = np.load(os.path.join(C.B.HERE, "cache", "segments.npy"))[meta.cls.values == cname].astype(float)
    old = np.load(C.official_pool(cname, seed)).astype(float)
    new = np.load(C.finetuned_pool(cname, seed)).astype(float)
    sets = (("real segments", real, C.REAL_C), (OFF_L, old, C.OLD_C), (FT_L, new, C.NEW_C))
    ctx = NE.NCtx(cname)
    pick, allowed = NE.split_sets(ctx, seed)
    C.use_nasa_pools(C.official_pool)
    w_old, iv_o = N7.method(ctx, seed, len(pick), allowed, "paired", return_iv=True)
    C.use_nasa_pools(C.finetuned_pool)
    w_new, iv_n = N7.method(ctx, seed, len(pick), allowed, "paired", return_iv=True)

    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), gridspec_kw=dict(hspace=0.5, wspace=0.25))
    rng = np.random.default_rng(1)
    for k, (lab, x, col) in enumerate(sets):
        ax = axes[0, k]
        for i in rng.choice(len(x), 2, replace=False):
            ax.plot(x[i], color=col, lw=0.8)
        ax.set_yticks([])
        ax.tick_params(labelsize=6.5)
        ax.set_title(f"{lab}, two examples", fontsize=8.5)
    ax = axes[1, 0]
    bins = np.linspace(0, max(np.quantile(C.roughness(x), 0.99) for _, x, _ in sets), 30)
    for lab, x, col in sets:
        ax.hist(C.roughness(x), bins=bins, density=True, histtype="step", color=col, lw=1.4,
                label=f"{lab} (median {np.median(C.roughness(x)):.3f})")
    ax.set_title("roughness: mean |difference| / range", fontsize=8.5)
    ax.set_yticks([])
    ax.legend(fontsize=6.5, frameon=False)
    ax = axes[1, 1]
    for lab, x, col in sets:
        ax.plot(np.arange(41), C.acf(x), color=col, lw=1.4, label=lab)
    ax.set_title("autocorrelation of the segments", fontsize=8.5)
    ax.set_xlabel("lag", fontsize=8)
    ax.grid(True, color=C.GRID, lw=0.6)
    ax = axes[1, 2]
    i = int(np.flatnonzero((np.asarray(iv_o) == np.asarray(iv_n)).all(axis=1))[0])
    lo, hi = np.asarray(iv_o)[i]
    ax.plot(w_old[i], color=C.OLD_C, lw=0.7)
    ax.plot(w_new[i], color=C.NEW_C, lw=0.6)
    ax.axvspan(lo, hi, color="#f3e3c3", zorder=-1)
    ax.set_xlim(max(lo - 600, 0), min(hi + 600, w_old.shape[1]))
    ax.set_yticks([])
    ax.tick_params(labelsize=6.5)
    ax.set_title("composed window, segments of both models", fontsize=8.5)
    fig.savefig(os.path.join(C.OUT, "erratic.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(C.OUT, exist_ok=True)
    fig_final()
    fig_finetune()
    fig_erratic()
    data = {c: C.esa_windows(c) for c in ("Anomalies", "Rare_Events")}
    C.fig_steps(data)
    for src, dst in (("final.png", "fig_improve_final.png"), ("finetune2.png", "fig_improve_finetune2.png"),
                     ("erratic.png", "fig_improve_erratic.png"), ("cmp_steps.png", "fig_improve_junction.png")):
        publish(src, dst)
