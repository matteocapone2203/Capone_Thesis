"""
Side-by-side comparison of the previous configuration and the proposed one.

Previous configuration: adopted composition for every class with the official pools.
Proposed configuration: edge-preserving stretch with side anchoring for Anomalies and Rare_Events,
segments of the fine-tuned model (window discriminator on hard classes) for Erratic_Behavior,
every other class unchanged.

Scores are read from the saved results; the example windows, the edge steps and the segment
statistics are recomputed on the CPU with seed 0 and the default split. The CNN score of the
fine-tuned Erratic_Behavior pools is the only new evaluation (step "cnn").

Usage: python compare_new_vs_old.py [cnn|figs]
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bs_common as B
import exp13_finetune as F13
import exp22_edges as X22
import exp7_nasa_outside as N7
import exp10_noise as NZ
import nasa_eval as NE
import tc_eval as E

RES = os.path.join(B.HERE, "results")
OUT = os.path.join(B.HERE, "figs")
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
OLD_C, NEW_C, REAL_C = "#9a9a9a", "#2a6fb0", INK
OLD_L, NEW_L = "previous version", "new version"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

CLASSES = ["Anomalies", "Rare_Events", "Comm_Gaps", "Bias", "Drifting", "Erratic_Behavior", "Spikes"]
ESA = ("Anomalies", "Rare_Events", "Comm_Gaps")
CHANGED = {"Anomalies": "side anchoring", "Rare_Events": "side anchoring", "Erratic_Behavior": "fine-tuned segments"}
FT_POOLS = os.path.join(B.HERE, "cache", "ft19pools", "winr")
CNN_PATH = os.path.join(RES, "cmp_erratic_cnn.json")


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def official_pool(c, s):
    return os.path.join(F13.OFFICIAL_POOLS, f"pool_{c}_{s}.npy")


def finetuned_pool(c, s):
    return os.path.join(FT_POOLS, f"pool_{c}_{s}.npy")


def use_nasa_pools(path_fn):
    NE.gen_pool = lambda cname, seed: np.load(path_fn(cname, seed))


# ------------------------------------------------------------------------------------------------ scores

def rf(cname, version, protocol):
    """(mean, std) of the RF score of one class in one version, or None."""
    if cname in ESA:
        key = "TCSna" if (version == "new" and CHANGED.get(cname)) else "TCSn"
        v = load(f"exp22_edges_{protocol}.json").get(f"{cname}|{key}")
    elif version == "ft" or (version == "new" and CHANGED.get(cname)):
        v = load(f"exp19_winr_{protocol}_nasa.json").get(f"{cname}|N3p")
    else:
        v = load(f"exp7_nasa_outside_{protocol}.json").get(f"{cname}|N3p")
    return (v["mean"][2], v["std"][2]) if v else None


def cnn(cname, version):
    if cname in ESA:
        key = "TCSna" if (version == "new" and CHANGED.get(cname)) else "TCSn"
        rows = load("exp22_edges_cnn.json").get(f"{cname}|{key}")
    elif version == "ft" or (version == "new" and CHANGED.get(cname)):
        rows = load("cmp_erratic_cnn.json").get(f"{cname}|N3p")
    else:
        rows = load("exp7_nasa_outside_cnn.json").get(f"{cname}|N3p")
    if not rows:
        return None
    d = [r["disc"] for r in rows]
    return float(np.mean(d)), float(np.std(d))


def cnn_finetuned(classes=("Erratic_Behavior", "Drifting", "Spikes")):
    """CNN score of the composed NASA windows built on the fine-tuned pools."""
    import exp5_xai as X
    res = load("cmp_erratic_cnn.json")
    use_nasa_pools(finetuned_pool)
    X.OUT = os.path.join(B.HERE, "compare_new_vs_old")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in classes:
        if f"{cname}|N3p" in res:
            continue
        X.CUR = f"{cname}_finetuned"
        ctx, iv_class = NE.NCtx(cname), N7.class_intervals(cname)
        rows = []
        for s in X.CNN_SEEDS:
            pick, allowed = NE.split_sets(ctx, s)
            synth, iv_s = N7.method(ctx, s, len(pick), allowed, "paired", return_iv=True)
            r = X.cnn_explain(ctx.real[pick], iv_class[pick], synth, iv_s, s)
            r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
            rows.append(r)
        res[f"{cname}|N3p"] = rows
        json.dump(res, open(CNN_PATH, "w"), indent=1)
        print(f"[CNN] {cname} fine-tuned {np.mean([r['disc'] for r in rows]):.3f}", flush=True)


def fig_scores():
    panels = [("RF discriminator, default protocol", lambda c, v: rf(c, v, "default")),
              ("RF discriminator, held-out channels", lambda c, v: rf(c, v, "heldout")),
              ("CNN discriminator, default protocol", cnn)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    x = np.arange(len(CLASSES))
    lines = []
    for ax, (title, fn) in zip(axes, panels):
        for k, (version, col, dx) in enumerate((("old", OLD_C, -0.19), ("new", NEW_C, 0.19))):
            for i, c in enumerate(CLASSES):
                v = fn(c, version)
                if v is None:
                    continue
                if version == "new" and not CHANGED.get(c):
                    ax.bar(i + dx, v[0], 0.36, color="white", edgecolor=NEW_C, lw=0.8, hatch="////")
                else:
                    ax.bar(i + dx, v[0], 0.36, yerr=v[1], color=col, error_kw=dict(lw=0.6, ecolor=MUTED, capsize=1.5))
                ax.text(i + dx, v[0] + v[1] + 0.006, f"{v[0]:.2f}", ha="center", fontsize=6, color=INK, rotation=90)
                if version == "new" and CHANGED.get(c):
                    old = fn(c, "old")
                    if old is not None:
                        lines.append(f"{title[:3]} {title.split(', ')[1]:20s} {c:17s} {old[0]:.3f} -> {v[0]:.3f}")
        ax.set_title(title, fontsize=9)
        ax.set_xticks(x, [c.replace("_", "\n") + ("\n*" if CHANGED.get(c) else "") for c in CLASSES], fontsize=7.5)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for i, c in enumerate(CLASSES):
            if CHANGED.get(c):
                ax.axvspan(i - 0.45, i + 0.45, color="#eef4fa", zorder=-1)
    axes[0].set_ylabel("|accuracy - 0.5|  (lower is better)", fontsize=8.5)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=OLD_C), plt.Rectangle((0, 0), 1, 1, color=NEW_C),
                plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=NEW_C, hatch="////")],
               [OLD_L, f"{NEW_L} (changed class, marked *)", f"{NEW_L}, class left unchanged"],
               fontsize=8, frameon=False, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(OUT, "cmp_scores.png"), dpi=200)
    plt.close(fig)
    print("\n".join(lines))


# ---------------------------------------------------------------------------------------- ESA windows

def esa_windows(cname, seed=0):
    ctx = E.Ctx(cname)
    pick, allowed = NZ.default_split(ctx, seed)
    old, iv_o = X22.METHODS["TCSn"](ctx, seed, len(pick), allowed, return_iv=True)
    new, iv_n = X22.METHODS["TCSna"](ctx, seed, len(pick), allowed, return_iv=True)
    lohi = ctx.bank[["lo", "hi"]].values.astype(int)
    return ctx.real[pick].astype(float), lohi[pick], old.astype(float), np.asarray(iv_o), new.astype(float), np.asarray(iv_n)


def mean_step(x, lo, hi):
    s = X22.steps(x, lo, hi)
    return float(np.mean(s)) if s else np.nan


def fig_esa_windows(data):
    """For each class: a real window, then the same synthetic window in both versions, full and zoomed at the ends."""
    n_ex = 2
    fig, axes = plt.subplots(2 * n_ex, 4, figsize=(14, 2.1 * 2 * n_ex), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1, 1]))
    r = 0
    for cname, (real, iv_r, old, iv_o, new, iv_n) in data.items():
        st_old = np.array([mean_step(old[i], *iv_o[i]) for i in range(len(old))])
        st_real = np.array([mean_step(real[i], *iv_r[i]) for i in range(len(real))])
        same = np.flatnonzero((iv_o == iv_n).all(axis=1) & np.isfinite(st_old))
        # Examples: the windows whose previous-version step is closest to that version's median, not the worst ones.
        order = same[np.argsort(np.abs(st_old[same] - np.nanmedian(st_old)))]
        real_order = np.argsort(np.abs(st_real - np.nanmedian(st_real)))
        for e in range(n_ex):
            i, j = order[e], real_order[e]
            lo, hi = iv_o[i]
            ax = axes[r, 0]
            ax.plot(real[j], color=REAL_C, lw=0.6)
            ax.axvspan(*iv_r[j], color="#f3e3c3", zorder=-1)
            ax.set_title(f"{cname.replace('_', ' ')} - real window (edge step {st_real[j]:.3f})", fontsize=8)
            ax = axes[r, 1]
            ax.plot(old[i], color=OLD_C, lw=0.7, label=OLD_L)
            ax.plot(new[i], color=NEW_C, lw=0.6, label=NEW_L)
            ax.axvspan(lo, hi, color="#f3e3c3", zorder=-1)
            ax.set_title(f"synthetic window, both versions (step {st_old[i]:.3f} -> {mean_step(new[i], lo, hi):.3f})",
                         fontsize=8)
            for k, (edge, name) in enumerate(((lo, "start"), (hi, "end"))):
                ax = axes[r, 2 + k]
                a, b = max(edge - 250, 0), min(edge + 250, old.shape[1])
                t = np.arange(a, b)
                ax.plot(t, old[i, a:b], color=OLD_C, lw=0.9)
                ax.plot(t, new[i, a:b], color=NEW_C, lw=0.8)
                ax.axvline(edge, color="#c08a2a", lw=0.8, ls="--")
                ax.set_title(f"zoom at the interval {name}", fontsize=8)
            for ax in axes[r]:
                ax.set_yticks([])
                ax.tick_params(labelsize=6.5)
            r += 1
    fig.legend([plt.Line2D([], [], color=REAL_C), plt.Line2D([], [], color=OLD_C), plt.Line2D([], [], color=NEW_C),
                plt.Rectangle((0, 0), 1, 1, color="#f3e3c3")],
               ["real window", OLD_L, NEW_L, "fault interval"], fontsize=8, frameon=False, ncol=4, loc="lower center")
    fig.supxlabel("sample", fontsize=8, y=0.045)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(OUT, "cmp_windows_esa.png"), dpi=200)
    plt.close(fig)


def fig_steps(data):
    fig, axes = plt.subplots(1, len(data), figsize=(5.2 * len(data), 3.6))
    for ax, (cname, (real, iv_r, old, iv_o, new, iv_n)) in zip(np.atleast_1d(axes), data.items()):
        for x, iv, col, lab in ((real, iv_r, REAL_C, "real windows"), (old, iv_o, OLD_C, OLD_L), (new, iv_n, NEW_C, NEW_L)):
            v = np.sort(np.concatenate([X22.steps(x[i], *iv[i]) for i in range(len(x))]))
            v = np.maximum(v, 1e-4)
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=1.6,
                    label=f"{lab} (median {np.median(v):.3f})")
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 1.2)
        ax.set_title(cname.replace("_", " "), fontsize=9)
        ax.set_xlabel("step at the interval ends / window range", fontsize=8.5)
        ax.grid(True, color=GRID, lw=0.6)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    np.atleast_1d(axes)[0].set_ylabel("cumulative fraction of interval ends", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cmp_steps.png"), dpi=200)
    plt.close(fig)


# -------------------------------------------------------------------------------------- Erratic_Behavior

def acf(x, lags=40):
    x = (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-9)
    n = x.shape[1]
    return np.array([np.mean(np.sum(x[:, :n - k] * x[:, k:], axis=1) / n) for k in range(lags + 1)])


def psd(x):
    x = (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-9)
    return np.mean(np.abs(np.fft.rfft(x, axis=1)) ** 2, axis=0) / x.shape[1]


def roughness(x):
    """Mean absolute first difference relative to the segment range."""
    return np.mean(np.abs(np.diff(x, axis=1)), axis=1) / np.maximum(np.ptp(x, axis=1), 1e-9)


def fig_erratic(seed=0):
    cname = "Erratic_Behavior"
    _, meta = B.pool()
    real = np.load(os.path.join(B.HERE, "cache", "segments.npy"))[meta.cls.values == cname].astype(float)
    old = np.load(official_pool(cname, seed)).astype(float)
    new = np.load(finetuned_pool(cname, seed)).astype(float)
    sets = (("real segments", real, REAL_C), (OLD_L, old, OLD_C), (NEW_L, new, NEW_C))

    ctx = NE.NCtx(cname)
    pick, allowed = NE.split_sets(ctx, seed)
    iv_class = N7.class_intervals(cname).astype(int)
    use_nasa_pools(official_pool)
    w_old, iv_o = N7.method(ctx, seed, len(pick), allowed, "paired", return_iv=True)
    use_nasa_pools(finetuned_pool)
    w_new, iv_n = N7.method(ctx, seed, len(pick), allowed, "paired", return_iv=True)

    fig = plt.figure(figsize=(14, 9.6))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 1.25], hspace=0.55, wspace=0.25)
    rng = np.random.default_rng(1)
    for r, (lab, x, col) in enumerate(sets):
        idx = rng.choice(len(x), 4, replace=False)
        for k, i in enumerate(idx):
            ax = fig.add_subplot(gs[r, k])
            ax.plot(x[i], color=col, lw=0.8)
            ax.set_yticks([])
            ax.tick_params(labelsize=6)
            if k == 0:
                ax.set_title(f"{lab} - random examples", fontsize=8.5, loc="left")
    ax = fig.add_subplot(gs[3, 0])
    lags = np.arange(41)
    for lab, x, col in sets:
        ax.plot(lags, acf(x), color=col, lw=1.4, label=lab)
    ax.set_title("autocorrelation of the segments", fontsize=8.5)
    ax.set_xlabel("lag", fontsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.legend(fontsize=7, frameon=False)
    ax = fig.add_subplot(gs[3, 1])
    for lab, x, col in sets:
        p = psd(x)
        ax.loglog(np.arange(1, len(p)), p[1:], color=col, lw=1.2, label=lab)
    ax.set_title("power spectrum of the segments", fontsize=8.5)
    ax.set_xlabel("frequency bin", fontsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax = fig.add_subplot(gs[3, 2])
    bins = np.linspace(0, max(np.quantile(roughness(x), 0.99) for _, x, _ in sets), 30)
    for lab, x, col in sets:
        ax.hist(roughness(x), bins=bins, density=True, histtype="step", color=col, lw=1.4, label=lab)
    ax.set_title("roughness: mean |diff| / range", fontsize=8.5)
    ax.grid(True, color=GRID, lw=0.6)
    ax = fig.add_subplot(gs[3, 3])
    i = int(np.flatnonzero((np.asarray(iv_o) == np.asarray(iv_n)).all(axis=1))[0])
    lo, hi = np.asarray(iv_o)[i]
    ax.plot(w_old[i], color=OLD_C, lw=0.7, label=OLD_L)
    ax.plot(w_new[i], color=NEW_C, lw=0.6, label=NEW_L)
    ax.axvspan(lo, hi, color="#f3e3c3", zorder=-1)
    ax.set_xlim(max(lo - 600, 0), min(hi + 600, w_old.shape[1]))
    ax.set_yticks([])
    ax.set_title("composed window, both versions", fontsize=8.5)
    ax.tick_params(labelsize=6)
    fig.savefig(os.path.join(OUT, "cmp_erratic.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    for lab, x, _ in sets:
        print(f"{lab:18s} n={len(x):4d} acf1 {acf(x, 1)[1]:.3f} roughness median {np.median(roughness(x)):.4f}")


# ------------------------------------------------------------------------------------------- NASA classes

NASA = ["Bias", "Drifting", "Erratic_Behavior", "Spikes"]
FT_C, FT_L = "#d07a1f", "fine-tuned model, not adopted"
SAME_POOL = {"Bias"}  # the selection kept the official checkpoint, so the fine-tuned pool equals the official one


def fig_nasa_scores():
    panels = [("RF discriminator, default protocol", lambda c, v: rf(c, v, "default")),
              ("RF discriminator, held-out channels", lambda c, v: rf(c, v, "heldout")),
              ("CNN discriminator, default protocol", cnn)]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=True)
    lines = []
    for ax, (title, fn) in zip(axes, panels):
        for i, c in enumerate(NASA):
            bars = [("old", OLD_C, None)]
            bars.append(("new", NEW_C, None) if CHANGED.get(c) else ("new", "white", "////"))
            if not CHANGED.get(c) and c not in SAME_POOL:
                bars.append(("ft", FT_C, None))
            w = 0.8 / len(bars)
            for k, (version, col, hatch) in enumerate(bars):
                v = fn(c, version)
                if v is None:
                    continue
                xk = i - 0.4 + w * (k + 0.5)
                if hatch:
                    ax.bar(xk, v[0], w * 0.92, color="white", edgecolor=NEW_C, lw=0.8, hatch=hatch)
                else:
                    ax.bar(xk, v[0], w * 0.92, yerr=v[1], color=col, error_kw=dict(lw=0.6, ecolor=MUTED, capsize=1.5))
                ax.text(xk, v[0] + v[1] + 0.006, f"{v[0]:.2f}", ha="center", fontsize=6, color=INK, rotation=90)
                if version == "ft" or (version == "new" and CHANGED.get(c)):
                    lines.append(f"{title[:3]} {title.split(', ')[1]:20s} {c:17s} {version} {fn(c, 'old')[0]:.3f} -> {v[0]:.3f}")
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(len(NASA)), [c.replace("_", "\n") + ("\n*" if CHANGED.get(c) else "")
                                         + ("\n(no fine-tuned checkpoint\nselected)" if c in SAME_POOL else "")
                                         for c in NASA], fontsize=7.5)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for i, c in enumerate(NASA):
            if CHANGED.get(c):
                ax.axvspan(i - 0.45, i + 0.45, color="#eef4fa", zorder=-1)
    axes[0].set_ylabel("|accuracy - 0.5|  (lower is better)", fontsize=8.5)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=OLD_C), plt.Rectangle((0, 0), 1, 1, color=NEW_C),
                plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=NEW_C, hatch="////"),
                plt.Rectangle((0, 0), 1, 1, color=FT_C)],
               [OLD_L, f"{NEW_L} (changed class, marked *)", f"{NEW_L}, class left unchanged", FT_L],
               fontsize=8, frameon=False, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(OUT, "cmp_nasa_scores.png"), dpi=200)
    plt.close(fig)
    print("\n".join(lines))


def fig_nasa_detail(seed=0):
    """Per class: a real segment, a previous and a fine-tuned segment, segment statistics and a composed window."""
    _, meta = B.pool()
    seg_all = np.load(os.path.join(B.HERE, "cache", "segments.npy"))
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(len(NASA), 7, width_ratios=[1, 1, 1, 0.9, 0.9, 1.3, 1.3], hspace=0.6, wspace=0.28)
    rng = np.random.default_rng(1)
    for r, c in enumerate(NASA):
        changed = bool(CHANGED.get(c))
        ft_lab, ft_col = (NEW_L, NEW_C) if changed else (FT_L, FT_C)
        real = seg_all[meta.cls.values == c].astype(float)
        old = np.load(official_pool(c, seed)).astype(float)
        ft = np.load(finetuned_pool(c, seed)).astype(float)
        sets = [("real segments", real, REAL_C), (OLD_L, old, OLD_C)]
        if c not in SAME_POOL:
            sets.append((ft_lab, ft, ft_col))
        for k, (lab, x, col) in enumerate(sets):
            ax = fig.add_subplot(gs[r, k])
            ax.plot(x[rng.integers(len(x))], color=col, lw=0.8)
            ax.set_yticks([])
            ax.tick_params(labelsize=6)
            ax.set_title(f"{c.replace('_', ' ')} - {lab}" if k == 0 else lab, fontsize=8, loc="left")
        if c in SAME_POOL:
            ax = fig.add_subplot(gs[r, 2])
            ax.axis("off")
            ax.text(0.5, 0.5, "fine-tuned model not selected:\nsegments identical to the\nprevious version", ha="center",
                    va="center", fontsize=8, color=MUTED, transform=ax.transAxes)
        ax = fig.add_subplot(gs[r, 3])
        for lab, x, col in sets:
            ax.plot(np.arange(41), acf(x), color=col, lw=1.3, label=lab)
        ax.set_title("autocorrelation", fontsize=8)
        ax.grid(True, color=GRID, lw=0.6)
        ax.tick_params(labelsize=6)
        ax = fig.add_subplot(gs[r, 4])
        bins = np.linspace(0, max(np.quantile(roughness(x), 0.99) for _, x, _ in sets), 25)
        for lab, x, col in sets:
            ax.hist(roughness(x), bins=bins, density=True, histtype="step", color=col, lw=1.3)
        ax.set_title("roughness", fontsize=8)
        ax.set_yticks([])
        ax.tick_params(labelsize=6)

        ctx = NE.NCtx(c)
        pick, allowed = NE.split_sets(ctx, seed)
        iv_class = N7.class_intervals(c).astype(int)
        use_nasa_pools(official_pool)
        w_old, iv_o = N7.method(ctx, seed, len(pick), allowed, "paired", return_iv=True)
        use_nasa_pools(finetuned_pool)
        w_ft, iv_f = N7.method(ctx, seed, len(pick), allowed, "paired", return_iv=True)
        iv_o, iv_f = np.asarray(iv_o).astype(int), np.asarray(iv_f).astype(int)
        j = pick[0]
        lo, hi = iv_class[j]
        ax = fig.add_subplot(gs[r, 5])
        ax.plot(ctx.real[j], color=REAL_C, lw=0.6)
        ax.axvspan(lo, hi, color="#f3e3c3", zorder=-1)
        ax.set_xlim(max(lo - 1500, 0), min(hi + 1500, ctx.real.shape[1]))
        ax.set_title("real window", fontsize=8)
        ax.set_yticks([])
        ax.tick_params(labelsize=6)
        ax = fig.add_subplot(gs[r, 6])
        diff = np.array([not np.allclose(w_old[q], w_ft[q]) for q in range(len(w_old))])
        same = np.flatnonzero((iv_o == iv_f).all(axis=1) & (diff if diff.any() else True))
        i = int(same[0]) if len(same) else 0
        print(f"{c:17s} composed windows that differ between the pools: {diff.mean():.0%}")
        lo, hi = iv_o[i]
        ax.plot(w_old[i], color=OLD_C, lw=0.8)
        if c not in SAME_POOL:
            ax.plot(w_ft[i], color=ft_col, lw=0.6)
        ax.axvspan(lo, hi, color="#f3e3c3", zorder=-1)
        ax.set_xlim(max(lo - 1500, 0), min(hi + 1500, w_old.shape[1]))
        ax.set_title("composed window" + (", both pools" if c not in SAME_POOL else ""), fontsize=8)
        ax.set_yticks([])
        ax.tick_params(labelsize=6)
        rq = lambda x: np.median(roughness(x))
        st = lambda w, iv: np.median(np.concatenate([X22.steps(w[q].astype(float), *iv[q]) for q in range(len(w))]))
        print(f"{c:17s} roughness real {rq(real):.4f} prev {rq(old):.4f} ft {rq(ft):.4f} | edge step real "
              f"{st(ctx.real[pick], iv_class[pick]):.4f} prev {st(w_old, iv_o):.4f} ft {st(w_ft, iv_f):.4f}")
    fig.legend([plt.Line2D([], [], color=REAL_C), plt.Line2D([], [], color=OLD_C), plt.Line2D([], [], color=NEW_C),
                plt.Line2D([], [], color=FT_C), plt.Rectangle((0, 0), 1, 1, color="#f3e3c3")],
               ["real", OLD_L, f"{NEW_L} (changed class)", FT_L, "fault interval"], fontsize=8.5, frameon=False,
               ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.035))
    fig.savefig(os.path.join(OUT, "cmp_nasa_detail.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "figs"
    if step == "cnn":
        cnn_finetuned()
    elif step == "nasa":
        os.makedirs(OUT, exist_ok=True)
        fig_nasa_scores()
        fig_nasa_detail()
    else:
        os.makedirs(OUT, exist_ok=True)
        fig_scores()
        data = {c: esa_windows(c) for c in ("Anomalies", "Rare_Events")}
        fig_esa_windows(data)
        fig_steps(data)
        fig_erratic()
