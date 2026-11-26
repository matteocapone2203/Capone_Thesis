"""
Example windows of the long Mission 1 streams with generated incidents, next to
real windows of the same held-out channels.

Columns: real held-out windows, stream with generated incidents and the current
background, stream with generated incidents and the corrected background (down
toggles downward, channel grid, channel shaping filter). Rows: held-out
channels. One figure for windows with a fault, one for nominal windows. All
windows receive the same min-max normalization as in stream_eval_normfix.py.

Outputs (new names): background_chain/results/fig_stream_windows_fault.png,
background_chain/results/fig_stream_windows_nominal.png

Usage: python fig_stream_windows.py [day tag]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "hybrid"))
import window_eval as W  # noqa: E402

EP = W.EP
SOURCES = {"Generated incidents, current background": (os.path.join(BS, "generated_stream", "results"), "generated_marks_betad"),
           "Generated incidents, corrected background": (os.path.join(HERE, "results", "streams"), "generated_marks_betad_bgfix")}
N_CHANNELS = 5


def norm(X):
    """Min-max normalization of each window, with a floor on the range."""
    X = X.astype(np.float64)
    lo = X.min(axis=1, keepdims=True)
    return (X - lo) / np.maximum(np.ptp(X, axis=1, keepdims=True), W.FLOOR)


def stream(folder, layer):
    """Normalized windows and fault flags per channel of one generated stream."""
    z = np.load(os.path.join(folder, f"hybrid_stream_windows_{layer}.npz"))
    chans = sorted({k.split("__")[0] for k in z.keys()})
    return {c: (norm(z[f"{c}__x"]), z[f"{c}__label"] < EP.NOMINAL) for c in chans}


def real(chans):
    """Normalized held-out real windows of the given channels, grouped by channel."""
    X, y, rows = W.real_windows(chans, "held-out")
    ch = np.array([r["channel"] for r in rows])
    X = norm(X)
    return {c: (X[ch == c], y[ch == c].astype(bool)) for c in chans}


def figure(data, chans, fault, path):
    """Figure of example windows, real next to generated, for nominal or fault windows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(data)
    fig, ax = plt.subplots(len(chans), len(names), figsize=(4.2 * len(names), 1.9 * len(chans)), sharey=True)
    rng = np.random.default_rng(3)
    for i, c in enumerate(chans):
        for j, n in enumerate(names):
            X, y = data[n][c]
            idx = np.flatnonzero(y == fault)
            a = ax[i, j]
            if len(idx):
                for k in rng.choice(idx, min(2, len(idx)), replace=False):
                    a.plot(X[k], lw=0.8)
            else:
                a.text(0.5, 0.5, "no window", ha="center", va="center", transform=a.transAxes)
            a.set_ylim(-0.05, 1.05)
            a.tick_params(labelsize=7)
            if i == 0:
                a.set_title(n, fontsize=9)
            if j == 0:
                a.set_ylabel(c.replace("_", " "), fontsize=8)
    fig.suptitle(("Windows with a fault" if fault else "Nominal windows") + ", two random windows per panel", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    """Draw the example-window figures of the selected streams."""
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    gen = {n: stream(f, l + tag) for n, (f, l) in SOURCES.items()}
    common = sorted(set.intersection(*[set(g) for g in gen.values()]))
    rl = real(common)
    data = {"Real (held-out half)": rl, **gen}
    score = pd.Series({c: min(int(d[c][1].sum()) for d in data.values()) for c in common})
    score = score[score > 0].sort_values(ascending=False)
    chans = list(score.index[:N_CHANNELS])
    print("channels", chans, flush=True)
    out = os.path.join(HERE, "results")
    figure(data, chans, True, os.path.join(out, "fig_stream_windows_fault.png"))
    figure(data, chans, False, os.path.join(out, "fig_stream_windows_nominal.png"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
