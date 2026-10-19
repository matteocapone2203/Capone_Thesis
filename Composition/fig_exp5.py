"""Figures and summary table of exp5_xai.py."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bs_common as B

R = json.load(open(os.path.join(B.HERE, "results", "exp5_xai.json")))
OUT = os.path.join(B.HERE, "exp5_xai")
FEATS = ["mean", "std", "min", "max", "range", "lag-1"]
NAMES = {c: c.replace("_", " ") for c in B.CLASSES}
CLS = [c for c in B.CLASSES if f"A|{c}" in R]
INK, MUTED, REAL_C, SYN_C, ATT_C = "#222222", "#6b6b6b", "#7a7a7a", "#c0392b", "#2471a3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def mean_of(part, cname, key):
    return np.mean([r[key] for r in R[f"{part}|{cname}"]], axis=0)


# ----------------------------------------------------------------------------- A: feature attribution
perm = np.array([mean_of("A", c, "perm") for c in CLS])
single = np.array([mean_of("A", c, "single") for c in CLS])
smd = np.array([mean_of("A", c, "smd") for c in CLS])
disc = np.array([mean_of("A", c, "disc") for c in CLS])
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3))
for ax, M, title, cmap, sym in ((axes[0], perm, "Permutation importance (accuracy drop)", "Blues", False),
                                (axes[1], single, "Score of a forest on one feature", "Blues", False),
                                (axes[2], smd, "Standardized difference, synthetic - real", "RdBu_r", True)):
    v = np.abs(M).max()
    im = ax.imshow(M, cmap=cmap, vmin=-v if sym else 0, vmax=v, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(M[i, j]) > 0.6 * v else INK)
    ax.set_xticks(range(6), FEATS)
    ax.set_yticks(range(len(CLS)), [NAMES[c] for c in CLS] if ax is axes[0] else [])
    ax.set_title(title, fontsize=9.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_xai_features.png"), dpi=200)
plt.close(fig)

# ----------------------------------------------------------------------------- B: saliency relative to the interval
CB = [c for c in CLS if f"B|{c}" in R]
# Pairs of adjacent bins are merged (30 bins over the three parts) to reduce the variance of the profiles.
u = (np.arange(30) + 0.5) / 30 * 3 - 1
fig, axes = plt.subplots(2, 4, figsize=(12.5, 4.6), sharex=True)
for k, c in enumerate(CB):
    ax = axes.flat[k]
    for name, col, lab in (("real", REAL_C, "real"), ("synth", SYN_C, "synthetic")):
        a = np.sum([r[f"prof_{name}"] for r in R[f"B|{c}"]], axis=0).reshape(30, 2).sum(axis=1)
        n = np.sum([r[f"cnt_{name}"] for r in R[f"B|{c}"]], axis=0).reshape(30, 2).sum(axis=1)
        m = n >= 5
        ax.plot(u[m], a[m] / n[m], color=col, lw=1.6, label=lab)
    ax.axvspan(0, 1, color="#f4d03f", alpha=0.18, lw=0)
    ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    d = mean_of("B", c, "disc")
    ax.set_title(f"{NAMES[c]}  (CNN score {d:.2f})", fontsize=9)
    ax.set_xticks([-0.5, 0.5, 1.5], ["before", "interval", "after"])
    if k % 4 == 0:
        ax.set_ylabel("saliency density")
axes.flat[0].legend(frameon=False, fontsize=8)
for ax in axes.flat[len(CB):]:
    ax.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_xai_saliency.png"), dpi=200)
plt.close(fig)

# ----------------------------------------------------------------------------- B: examples with saliency
fig, axes = plt.subplots(2, 2, figsize=(12.5, 3.8))
for row, c in enumerate([x for x in ("Bias", "Anomalies") if x in CB]):
    z = np.load(os.path.join(OUT, f"sal_{c}.npz"))
    for col, lab in enumerate((1, 0)):
        idx = np.flatnonzero(z["y"] == lab)
        # The window with the largest range among the first ones of each label, for display only.
        i = idx[np.argmax([np.ptp(z["x"][j]) for j in idx[:20]])]
        ax = axes[row, col]
        lo, hi = z["iv"][i]
        ax.axvspan(lo, hi, color="#f4d03f", alpha=0.25, lw=0)
        ax.plot(z["x"][i], color=INK, lw=0.6)
        s = np.convolve(z["sal"][i], np.ones(50) / 50, mode="same")
        ax2 = ax.twinx()
        ax2.fill_between(np.arange(B.L), 0, s / s.max(), color=SYN_C, alpha=0.35, lw=0)
        ax2.set_ylim(0, 3)
        ax2.set_yticks([])
        ax2.spines["right"].set_visible(False)
        ax.set_xlim(0, B.L)
        ax.set_title(f"{NAMES[c]}, {'real' if lab else 'synthetic'}", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_xai_examples.png"), dpi=200)
plt.close(fig)

# ----------------------------------------------------------------------------- C: U-Net
if "C" in R:
    C = R["C"]
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 4.6), sharex=True)
    for k, c in enumerate([x for x in B.CLASSES if x in C]):
        ax = axes.flat[k]
        eff = np.array(C[c]["eff_250"])
        att = np.array(C[c]["att_250"])
        sl = np.array(C[c]["absdiff"])
        x = np.linspace(0, 1, len(eff))
        ax.plot(x, eff / eff.mean(), color=SYN_C, lw=1.4, label="class effect")
        ax.step(np.linspace(0, 1, len(att)), att / att.mean(), where="mid", color=ATT_C, lw=1.4, label="attention received")
        ax.plot(np.linspace(0, 1, len(sl)), sl / sl.mean(), color=REAL_C, lw=0.8, alpha=0.8, label="mean |slope| of real segments")
        ax.axhline(1, color=MUTED, lw=0.6, ls=":")
        ax.set_title(NAMES[c], fontsize=9)
        if k % 4 == 0:
            ax.set_ylabel("relative to uniform")
        if k >= 3:
            ax.set_xlabel("position in the segment")
    axes.flat[0].legend(frameon=False, fontsize=7.5)
    for ax in axes.flat[len(C):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_xai_unet.png"), dpi=200)
    plt.close(fig)

# ----------------------------------------------------------------------------- summary
print(f"{'class':17s} disc  " + " ".join(f"{f:>6s}" for f in FEATS))
for c, d, p, s1, sm in zip(CLS, disc, perm, single, smd):
    print(f"{c:17s} {d:.3f} perm " + " ".join(f"{v:6.3f}" for v in p))
    print(f"{'':17s}       one  " + " ".join(f"{v:6.3f}" for v in s1))
    print(f"{'':17s}       smd  " + " ".join(f"{v:6.2f}" for v in sm))
for c in CB:
    rb = R[f"B|{c}"]
    ms, ls = np.mean([r["mass_synth"] for r in rb], axis=0), np.mean([r["len_synth"] for r in rb], axis=0)
    mr, lr = np.mean([r["mass_real"] for r in rb], axis=0), np.mean([r["len_real"] for r in rb], axis=0)
    print(f"{c:17s} CNN disc {np.mean([r['disc'] for r in rb]):.3f}±{np.std([r['disc'] for r in rb]):.3f} train "
          f"{np.mean([r['acc_train'] for r in rb]):.2f} | enrichment synth out/border/in "
          + " ".join(f"{a / max(b, 1e-9):.2f}" for a, b in zip(ms, ls)) + " | real "
          + " ".join(f"{a / max(b, 1e-9):.2f}" for a, b in zip(mr, lr)) + f" | len synth {np.round(ls, 3)}")
if "C" in R:
    for c, r in R["C"].items():
        print(f"{c:17s} " + " ".join(f"t{t}: eff/err {r[f'effrel_{t}']:.3f} corr {r[f'effslope_{t}']:.2f}" for t in (100, 250, 400)))
