"""
Figures of the long-stream comparison between the channel renewal event layer
and the hybrid incident-plan layer (ESA Mission 1, held-out channel half).

  fig_hybrid_stream_ratios.png  window-statistic distance to the real held-out
                                half, as a ratio to the distance of the real
                                fitting half (1 = as close as real data), for
                                every simulated day available
  fig_hybrid_window_disc.png    window discriminators (random forest on summary
                                features, convolutional network on raw
                                windows): |accuracy - 0.5| against real
                                held-out windows, by window group
  fig_hybrid_label_share.png    share of labeled windows per held-out channel,
                                incident plan with random and with matched
                                channel pairing against real

The incident-plan layer appears with random channel pairing
(hybrid_events.py) and with matched channel pairing (hybrid_events_matched.py).

Usage: python fig_hybrid_results.py
Outputs: hybrid/figures/fig_hybrid_stream_ratios.png,
         hybrid/figures/fig_hybrid_window_disc.png,
         hybrid/figures/fig_hybrid_label_share.png,
         hybrid/figures/hybrid_stream_ratios_days.csv
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
COL = {"renewal": "#2a6f97", "hybrid": "#c8553d", "hybrid_matched": "#d9a21b", "hybrid_samples": "#4c9a6a",
       "real": "#8a8a8a"}
MARK = {"renewal": "o", "hybrid": "s", "hybrid_matched": "^", "hybrid_samples": "v", "real": "D"}
NAMES = {"renewal": "Channel renewal layer", "hybrid": "Incident plan, random channel pairing",
         "hybrid_matched": "Incident plan, matched channel pairing",
         "hybrid_samples": "Incident plan, matched pairing, durations in samples"}
DAYS = {"": "day 1", "_day_seed2": "day 2", "_day_seed3": "day 3"}
FEATURE = {"mean": "Mean", "std": "Standard deviation", "range": "Range", "acf1": "Lag-1 autocorrelation",
           "acf100": "Lag-100 autocorrelation"}
GROUP = {"labeled": "labeled windows", "nominal": "nominal windows", "channel share": "variance share of the channel",
         "persistence": "persistence between windows"}


def label(stat):
    """Axis label of one stream statistic."""
    if stat == "overlap":
        return "Correlation of overlapping windows"
    f, g = stat.split(" ", 1)
    return f"{FEATURE[f]}, {GROUP[g]}"


def stream_ratios():
    """Ratios of the stream statistics to the real ones, per layer and day."""
    rows = []
    for layer in NAMES:
        for tag, day in DAYS.items():
            f = os.path.join(RES, f"hybrid_stream_table_{layer}{tag}.csv")
            if not os.path.exists(f):
                continue
            d = pd.read_csv(f)
            d = d[d.generator != "real (other half)"]
            rows.append(d.assign(layer=layer, day=day)[["layer", "day", "statistic", "ratio"]])
    t = pd.concat(rows, ignore_index=True)
    t.to_csv(os.path.join(FIG, "hybrid_stream_ratios_days.csv"), index=False)
    order = (t[t.layer == "renewal"].groupby("statistic").ratio.mean().sort_values().index.tolist())
    fig, ax = plt.subplots(figsize=(8, 9.5))
    y = np.arange(len(order))
    layers = [k for k in NAMES if (t.layer == k).any()]
    for j, layer in enumerate(layers):
        g = t[t.layer == layer]
        mean = g.groupby("statistic").ratio.mean().reindex(order)
        off = (j - (len(layers) - 1) / 2) * 0.2
        for day, gd in g.groupby("day"):
            v = gd.set_index("statistic").ratio.reindex(order)
            ax.scatter(v, y + off, s=12, color=COL[layer], marker=MARK[layer], alpha=0.35, zorder=2, linewidth=0)
        ax.scatter(mean, y + off, s=46, color=COL[layer], marker=MARK[layer], zorder=3, edgecolor="white",
                   linewidth=1.2, label=NAMES[layer])
    ax.axvline(1, color=COL["real"], lw=1, ls="--", zorder=1)
    ax.text(1.02, len(order) - 0.4, "real fitting half", color="#555555", fontsize=8, va="bottom")
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.set_yticks(y)
    ax.set_yticklabels([label(s) for s in order], fontsize=8.5)
    ax.set_xlabel("Distance to real held-out channels, relative to the real fitting half\n"
                  "(large dots: mean over simulated days; small dots: single days)", fontsize=9)
    ax.grid(axis="x", color="#eeeeee")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_hybrid_stream_ratios.png"), dpi=160)
    plt.close(fig)
    return t


def window_disc():
    """Window discriminator scores of the real and generated sources."""
    srcs = [("real (other half)", "Real fitting half", "real"),
            ("stream, channel renewal", NAMES["renewal"], "renewal"),
            ("stream, hybrid incident plan", NAMES["hybrid"], "hybrid"),
            ("stream, hybrid plan, matched pairing", NAMES["hybrid_matched"], "hybrid_matched"),
            ("stream, hybrid plan, matched pairing, durations in samples", NAMES["hybrid_samples"], "hybrid_samples")]
    panels = [(f, t) for f, t in (("window_eval_rf.csv", "Random forest on window summary features"),
                                   ("window_eval_cnn.csv", "Convolutional network on raw windows"))
              if os.path.exists(os.path.join(RES, f))]
    groups = ["labeled", "nominal", "all"]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, 3.8 * len(panels)), squeeze=False)
    for ax, (f, title) in zip(axes[:, 0], panels):
        d = pd.read_csv(os.path.join(RES, f))
        for sub in ("matched_eval", "samples_eval"):
            extra = os.path.join(RES, sub, f)
            if os.path.exists(extra):
                e = pd.read_csv(extra)
                d = pd.concat([d, e[e.source != "real (other half)"]], ignore_index=True)
        x = np.arange(len(groups))
        present = [s for s in srcs if (d.source == s[0]).any()]
        for j, (key, lab, k) in enumerate(present):
            g = d[d.source == key]
            m = g.groupby("group").disc.mean().reindex(groups)
            off = (j - (len(present) - 1) / 2) * 0.15
            for gi, grp in enumerate(groups):
                v = g[g.group == grp].disc.values
                ax.scatter(np.full(len(v), gi + off), v, s=10, color=COL[k], marker=MARK[k], alpha=0.4,
                           linewidth=0, zorder=2)
            ax.scatter(x + off, m.values, s=50, color=COL[k], marker=MARK[k], edgecolor="white", linewidth=1.2,
                       zorder=3, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels(["Labeled windows", "Nominal windows", "All windows"], fontsize=9)
        ax.set_ylim(0, 0.5)
        ax.set_ylabel("|accuracy - 0.5|\n(0 = indistinguishable)", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color="#eeeeee")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", frameon=False, fontsize=8.5, ncol=2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(os.path.join(FIG, "fig_hybrid_window_disc.png"), dpi=160)
    plt.close(fig)


def label_share():
    """Share of labeled windows per held-out channel: incident plan against real, random and matched pairing."""
    f = os.path.join(RES, "hybrid_matched_label_share.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    keys = [("incidents, full (random pairing)", "hybrid", "Random channel pairing"),
            ("incidents, full (matched pairing)", "hybrid_matched", "Matched channel pairing")]
    g = os.path.join(RES, "hybrid_samples_label_share.csv")
    if os.path.exists(g):
        e = pd.read_csv(g)
        d = pd.concat([d, e[e.source != "real (held-out half)"]], ignore_index=True)
        keys.append(("incidents, full (matched pairing, durations in samples)", "hybrid_samples",
                     "Matched pairing,\ndurations in samples"))
    real = d[d.source == "real (held-out half)"].set_index(["seed", "channel"]).share
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4.4), sharex=True, sharey=True)
    top = 0.0
    for ax, (src, k, title) in zip(axes, keys):
        x = d[d.source == src].set_index(["seed", "channel"]).share.reindex(real.index)
        top = max(top, float(np.nanmax(x.values)), float(real.max()))
        ax.scatter(real.values, x.values, s=14, color=COL[k], marker=MARK[k], alpha=0.6, linewidth=0)
        mad = float(np.nanmean(np.abs(x.values - real.values)))
        ax.set_title(f"{title}\nmean absolute difference {mad:.3f}", fontsize=10)
        ax.set_xlabel("Real share of labeled windows", fontsize=9)
        ax.grid(color="#eeeeee")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes:
        ax.plot([0, top * 1.05], [0, top * 1.05], color=COL["real"], lw=1, ls="--", zorder=1)
    axes[0].set_ylabel("Synthetic share of labeled windows", fontsize=9)
    fig.suptitle("Held-out channels, six channel splits, one simulated plan each", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_hybrid_label_share.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    t = stream_ratios()
    print(t.pivot_table(index="statistic", columns=["layer", "day"], values="ratio").round(2).to_string())
    window_disc()
    label_share()
