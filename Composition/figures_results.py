"""
Figures of the results: peephole diagnosis, fine-tuned Erratic_Behavior model and final examples.

    fig_peephole_base.png        peephole diagnosis of the base composition, one panel
    fig_improve_erratic2.png     Erratic_Behavior segments of the previous and fine-tuned models, roughness
    fig_examples_v2_<class>.png  real windows against windows of the final configuration, one per class

The figures are written to figs/final under the names above.

Usage: python figures_results.py [peephole|erratic|examples]
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import adopted as A
import compare_new_vs_old as C
import exp10_noise as NZ
import exp7_nasa_outside as N7
import nasa_eval as NE
import tc_eval as E
import figures_final as T0

OUT = C.OUT = T0.C.OUT = os.path.join(C.B.HERE, "figs", "final")
PREV_L, FT_L = "previous model", "fine-tuned model"


# ------------------------------------------------------------------------------------------- peephole

TAGS = ["real", "flat_bg", "busy_bg", "step", "smooth", "noise", "spread", "spikes"]
TAG_LAB = ["clean", "flat background", "busy background", "junction step", "smoothed interval", "white noise",
           "amplitude spread", "impulses"]
PH_CLASSES = ["Bias", "Drifting", "Erratic_Behavior", "Spikes", "Anomalies", "Rare_Events", "Comm_Gaps"]
VMAX = 0.35
CMAP = LinearSegmentedColormap.from_list("div", ["#2166ac", "#f2f2f2", "#b2182b"])


def fig_peephole():
    res = json.load(open(os.path.join(C.RES, "exp8_peephole.json")))

    def delta(key):
        rows = res[key]
        return np.nanmean([r["p_synth"] for r in rows], axis=0) - np.nanmean([r["p_real"] for r in rows], axis=0)

    D = np.array([delta(f"{c}|cur") for c in PH_CLASSES])
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    im = ax.imshow(D, cmap=CMAP, vmin=-VMAX, vmax=VMAX, aspect="auto")
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            v = D[i, j]
            ax.text(j, i, f"{v:+.2f}".replace("+0.00", "0.00").replace("-0.00", "0.00"), ha="center", va="center",
                    fontsize=7.5, color="white" if abs(v) > 0.6 * VMAX else C.INK)
    ax.set_xticks(range(len(TAGS)), TAG_LAB, fontsize=7.5, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(PH_CLASSES)), [c.replace("_", " ") + (" *" if c == "Drifting" else "")
                                           for c in PH_CLASSES], color=C.INK)
    ax.axhline(3.5, color="white", lw=3)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("synthetic minus real", color=C.INK, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    fig.savefig(os.path.join(OUT, "peephole_base.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------------------------------- Erratic segments

def fig_erratic(seed=0):
    cname = "Erratic_Behavior"
    _, meta = C.B.pool()
    real = np.load(os.path.join(C.B.HERE, "cache", "segments.npy"))[meta.cls.values == cname].astype(float)
    old = np.load(C.official_pool(cname, seed)).astype(float)
    new = np.load(C.finetuned_pool(cname, seed)).astype(float)
    sets = (("real segments", real, C.REAL_C), (PREV_L, old, C.OLD_C), (FT_L, new, C.NEW_C))
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.9), gridspec_kw=dict(wspace=0.25, width_ratios=(1, 1, 1, 1.25)))
    rng = np.random.default_rng(1)
    for ax, (lab, x, col) in zip(axes[:3], sets):
        for i in rng.choice(len(x), 2, replace=False):
            ax.plot(x[i], color=col, lw=0.8)
        ax.set_yticks([])
        ax.tick_params(labelsize=6.5)
        ax.set_xlabel("sample of the segment", fontsize=7.5)
        ax.set_title(lab, fontsize=9)
    ax = axes[3]
    bins = np.linspace(0, max(np.quantile(C.roughness(x), 0.99) for _, x, _ in sets), 30)
    for lab, x, col in sets:
        ax.hist(C.roughness(x), bins=bins, density=True, histtype="step", color=col, lw=1.4,
                label=f"{lab} (median {np.median(C.roughness(x)):.3f})")
    ax.set_title("roughness", fontsize=9)
    ax.set_xlabel("mean |first difference| / range", fontsize=7.5)
    ax.set_yticks([])
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=6.5, frameon=False)
    fig.savefig(os.path.join(OUT, "erratic2.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- examples

REAL_COL, GEN_COL, IV_COL = "#2c3e50", "#c0392b", "#e67e22"
ROWS = 4


def zoom_span(w, width=600):
    c = int(np.argmax(np.abs(w - np.median(w))))
    s = int(np.clip(c - width // 2, 0, len(w) - width))
    return s, s + width


def final_windows(cname, seed=0, n=60):
    """Real windows of the class with their intervals, and n windows of the final configuration."""
    A.use_adopted_pools()
    if cname in A.ESA:
        ctx = E.Ctx(cname)
        pick, allowed = NZ.default_split(ctx, seed)
        real_iv = ctx.bank[["lo", "hi"]].values.astype(int)
    else:
        ctx = NE.NCtx(cname)
        pick, allowed = NE.split_sets(ctx, seed)
        real_iv = N7.class_intervals(cname)
    gen, gen_iv = A.generate(cname, ctx, seed, n, allowed, return_iv=True)
    return ctx.real.astype(float), np.asarray(real_iv), np.asarray(gen, dtype=float), np.asarray(gen_iv)


def fig_examples(cname):
    real, real_iv, gen, gen_iv = final_windows(cname)
    rng = np.random.default_rng(3)
    # Flat windows (range below 0.05) are left out of the display only.
    ri = rng.choice(np.flatnonzero(np.ptp(real, axis=1) > 0.05), ROWS, replace=False)
    gi = rng.choice(np.flatnonzero(np.ptp(gen, axis=1) > 0.05), ROWS, replace=False)
    fig, axes = plt.subplots(ROWS, 4, figsize=(16, 8.8))
    for r in range(ROWS):
        cols = [(real[ri[r]], real_iv[ri[r]], "Real", REAL_COL), (gen[gi[r]], gen_iv[gi[r]], "Synthetic", GEN_COL)]
        for c, (w, (lo, hi), name, col) in enumerate(cols):
            ax, az = axes[r, 2 * c], axes[r, 2 * c + 1]
            a, b = zoom_span(w)
            for x in (ax, az):
                x.axvspan(lo, hi, color=IV_COL, alpha=0.18, lw=0)
                x.tick_params(labelsize=7)
            ax.plot(w, lw=0.4, color=col)
            for v in (a, b):
                ax.axvline(v, color="#7f8c8d", lw=0.8, ls="--")
            az.plot(np.arange(a, b), w[a:b], lw=0.6, color=col, marker=".", ms=1.5)
            az.set_xlim(a, b)
            if r == 0:
                ax.set_title(name, fontsize=11)
                az.set_title("zoom (600 samples)", fontsize=9)
    handles = [Patch(color=IV_COL, alpha=0.35, label="anomalous interval"),
               Line2D([], [], color="#7f8c8d", lw=0.8, ls="--", label="zoom region")]
    fig.legend(handles=handles, loc="upper right", fontsize=9, frameon=False, ncol=2)
    fig.suptitle(cname.replace("_", " "), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(OUT, f"examples_{cname}.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "peephole"):
        fig_peephole()
        T0.publish("peephole_base.png", "fig_peephole_base.png")
    if what in ("all", "erratic"):
        fig_erratic()
        T0.publish("erratic2.png", "fig_improve_erratic2.png")
    if what in ("all", "examples"):
        for c in C.CLASSES:
            fig_examples(c)
            T0.publish(f"examples_{c}.png", f"fig_examples_v2_{c.lower()}.png")
            print(c, "done", flush=True)
