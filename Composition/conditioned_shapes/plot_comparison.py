"""
Comparison figures between real data and the plan-conditioned shape generator.

Figure 1 (shape level): for every class, held-out real canvases next to the
canvas generated with the same plan (event mask, class, domain, part and
resolution); the event span is shaded.

Figure 2 (stream level): real labeled windows of the held-out channel half next
to windows of the streams built with the conditioned shapes and of the control
streams (shapes in use rescaled to the source amplitude). The two generated
columns show the same window of the same channel: timing, background, jumps and
amplitude coincide, only the event waveform differs.

Usage: python plot_comparison.py <model tag>
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG = os.path.join(HERE, "figures")
STREAMS = os.path.join(HERE, "results", "streams")

REAL = "#3b3b3b"
NEW = "#2a6fdb"
CONTROL = "#c8641e"
SHADE = "#d9d9d9"
CLASSES = ["Anomalies", "Rare_Events", "Comm_Gaps", "Bias", "Drifting", "Erratic_Behavior", "Spikes"]
STREAM_CLASSES = [(0, "Anomalies"), (1, "Rare_Events"), (2, "Comm_Gaps")]
PER_CLASS = 3
PER_STREAM_CLASS = 2


def style(ax):
    """Light axis style shared by the figures."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7, colors="#555555")
    ax.grid(axis="y", color="#eeeeee", linewidth=0.6)


def save(fig, name):
    """Save a figure under a new name; existing files are never overwritten."""
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, name)
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", path, flush=True)


def shapes_figure(tag):
    """Figure of real and generated shapes per class."""
    meta = pd.read_csv(os.path.join(DATA, "canvases_meta.csv"))
    x = np.load(os.path.join(DATA, "canvases.npy"))
    ev = np.load(os.path.join(DATA, "event_mask.npy"))
    va = np.load(os.path.join(DATA, "valid_mask.npy"))
    g = np.load(os.path.join(HERE, "generated", f"{tag}.npz"))
    gen, rows, mode = g["canvases"], g["row"], g["mode"]
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(len(CLASSES), PER_CLASS, figsize=(12, 2.0 * len(CLASSES)), sharey=True)
    for i, cls in enumerate(CLASSES):
        held = np.flatnonzero((mode == "heldout") & (meta.cls.to_numpy()[rows] == cls))
        pool = held if len(held) else np.flatnonzero(meta.cls.to_numpy()[rows] == cls)
        # One plan per domain where possible, distinct incidents.
        picks, seen = [], set()
        doms = meta.domain.to_numpy()[rows[pool]]
        for d in rng.permutation(np.unique(doms)):
            cand = [j for j in pool[doms == d] if meta.incident.iloc[rows[j]] not in seen]
            if cand:
                j = int(rng.choice(cand))
                picks.append(j)
                seen.add(meta.incident.iloc[rows[j]])
        rest = [j for j in rng.permutation(pool) if meta.incident.iloc[rows[j]] not in seen]
        for j in rest:
            if len(picks) >= PER_CLASS:
                break
            picks.append(int(j))
            seen.add(meta.incident.iloc[rows[j]])
        for k in range(PER_CLASS):
            ax = axes[i, k]
            style(ax)
            if k >= len(picks):
                ax.axis("off")
                continue
            j = picks[k]
            r = rows[j]
            pts = np.flatnonzero(ev[r])
            ax.axvspan(pts[0], pts[-1], color=SHADE, linewidth=0, zorder=0)
            real = np.where(va[r] > 0, x[r], np.nan)
            ax.plot(real, color=REAL, linewidth=1.0, label="real (held-out incident)" if j in held else "real (training)")
            ax.plot(gen[j], color=NEW, linewidth=1.0, label="generated, same plan")
            m = meta.iloc[r]
            ax.set_title(f"{cls}, {m.domain}, part: {m.part}", fontsize=8, loc="left")
            if i == 0 and k == 0:
                ax.legend(fontsize=7, frameon=False, loc="upper right")
        axes[i, 0].set_ylabel("normalized", fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("canvas point", fontsize=7)
    fig.suptitle("Real events and events generated with the same plan (shaded: event span)", fontsize=10, x=0.01,
                 ha="left")
    fig.tight_layout()
    save(fig, f"fig_shapes_real_vs_generated_{tag}.png")


def stream_figure(tag):
    """Figure of stream windows: conditioned generator against the generator in use."""
    zc = np.load(os.path.join(STREAMS, f"hybrid_stream_windows_conditioned_{tag}.npz"))
    zp = np.load(os.path.join(STREAMS, "hybrid_stream_windows_pool_amplitude.npz"))
    idx = pd.read_csv(os.path.join(HERE, "results", f"window_eval_{tag}", "window_eval_real_index.csv"))
    idx["folder"] = idx.file.map(lambda f: os.path.basename(os.path.dirname(f)))
    idx = idx[idx.set == "held-out"]
    chans = sorted({k.split("__")[0] for k in zc.keys()})
    rng = np.random.default_rng(5)
    n = len(STREAM_CLASSES) * PER_STREAM_CLASS
    fig, axes = plt.subplots(n, 3, figsize=(13, 1.9 * n), sharey=True)
    row = 0
    for lab, cls in STREAM_CLASSES:
        ok = []
        for c in chans:
            assert np.array_equal(zc[f"{c}__index"], zp[f"{c}__index"])
            gl = np.flatnonzero(zc[f"{c}__label"] == lab)
            rl = idx[(idx.channel == c) & (idx.folder == cls)]
            if len(gl) and len(rl):
                ok.append((c, gl, rl))
        for e in rng.choice(len(ok), min(PER_STREAM_CLASS, len(ok)), replace=False):
            c, gl, rl = ok[e]
            rr = rl.iloc[int(rng.integers(len(rl)))]
            w = np.nan_to_num(np.load(rr.file).astype(np.float64).ravel())
            w = (w - w.min()) / max(float(np.ptp(w)), 1e-12)
            k = int(rng.choice(gl))
            series = [(w, REAL, f"real, {c}, window {int(rr.window)}"),
                      (zc[f"{c}__x"][k].astype(np.float32), NEW,
                       f"conditioned shapes, {c}, window {int(zc[f'{c}__index'][k])}"),
                      (zp[f"{c}__x"][k].astype(np.float32), CONTROL,
                       f"shapes in use at source amplitude, same window")]
            for col, (y, color, title) in enumerate(series):
                ax = axes[row, col]
                style(ax)
                ax.plot(y, color=color, linewidth=0.6)
                ax.set_title(f"{cls}: {title}", fontsize=8, loc="left")
            axes[row, 0].set_ylabel("normalized", fontsize=7)
            row += 1
    for ax in axes[-1]:
        ax.set_xlabel("sample in window", fontsize=7)
    fig.suptitle("Labeled stream windows: real (held-out channels), conditioned shapes, control", fontsize=10,
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, f"fig_stream_windows_real_vs_generated_{tag}.png")


if __name__ == "__main__":
    t = sys.argv[1]
    shapes_figure(t)
    stream_figure(t)
