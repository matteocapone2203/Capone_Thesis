"""
Timing of three generated mission 1 datasets against the real data.

The three datasets are the draws 0, 1 and 2 of split 0 written by
frozen_generator/generate_frozen.py (output three_datasets_split0_draws3_day1):
draw 0 is the frozen plan, draws 1 and 2 are further samples of the same frozen
incident process. The plans are read without modification. Real references:
the real intervals of the same held-out channels, and the real intervals of the
other half of the channels (variability between real channels).

Positions in stream samples are converted to seconds through the window knots of
the receiving channel (timing_model/timing_metrics.knots), as in the timing
metrics of the frozen layer.

Per source and incident type:
  intervals, channels with at least one interval
  median duration (s), 90th percentile of the duration (s)
  median time between consecutive onsets on a channel (s)
  onsets per channel per 30 days
  labeled share of time (union of the intervals over the channel span)
  co-occurrence: share of onsets with an onset on another channel within 600 s and 3600 s
  channels touched within 3600 s of an onset (median and 90th percentile)

Figures (English text):
  fig_raster.png       intervals per channel over the mission, real and the three datasets
  fig_distributions.png  cumulative distributions of duration, time between onsets and
                         channels within one hour of an onset
  fig_monthly.png      onsets per 30 days over the mission

Outputs (three_datasets/results, three_datasets/figures)
Usage: python timing_three.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "timing_model"))
import timing_metrics as TM  # noqa: E402

EP = TM.EP
GEN = os.path.join(BS, "frozen_generator", "output", "three_datasets_split0_draws3_day1")
OUT = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
SPLIT = 0
DRAWS = (0, 1, 2)
TYPE_NAME = {"Anomaly": "Anomaly", "Rare_Event": "Rare Event", "Comm_Gap": "Communication Gap"}
TYPE_COLOR = {"Anomaly": "#0072B2", "Rare_Event": "#E69F00", "Comm_Gap": "#009E73"}
SOURCE_COLOR = {"real, same channels": "#1a1a1a", "real, other channels": "#8a8a8a",
                "dataset 1": "#C4572A", "dataset 2": "#2A7AB0", "dataset 3": "#7A4FA0"}
DAY = 86400.0
INK = "#333333"


def union_len(a, b):
    """Total length of the union of a set of intervals."""
    if len(a) == 0:
        return 0.0
    o = np.argsort(a)
    a, b = np.asarray(a, float)[o], np.asarray(b, float)[o]
    tot, s, e = 0.0, a[0], b[0]
    for x, y in zip(a[1:], b[1:]):
        if x > e:
            tot += e - s
            s, e = x, y
        else:
            e = max(e, y)
    return tot + e - s


def plan_events(path, chans):
    """Event times and categories of each channel in a generated plan."""
    p = pd.read_csv(path)
    idx = {t: k for k, t in enumerate(EP.CATS)}
    out = {}
    for c in chans:
        g = p[p.channel == c]
        out[c] = (g.cat.map(idx).to_numpy(int), g.u0.to_numpy(float), g.u1.to_numpy(float))
    return out


def spans(chans, K):
    """Time span of each channel from its knots."""
    return {c: float(K[c][1][-1] - K[c][1][0]) for c in chans}


def table(name, seq, span, typ):
    """Statistics of one type (or all types) of one source."""
    k_all = None if typ == "all" else EP.CATS.index(typ)
    dur, gaps, rate, share, t_on = [], [], [], [], {}
    lit, n = 0, 0
    for c, (t0, t1, k) in seq.items():
        m = np.ones(len(k), bool) if k_all is None else (k == k_all)
        a, b = t0[m], t1[m]
        n += len(a)
        lit += int(len(a) > 0)
        dur.extend(np.clip(b - a, 0, None))
        gaps.extend(np.diff(np.sort(a)))
        rate.append(len(a) / max(span[c], 1.0) * 30 * DAY)
        share.append(union_len(a, b) / max(span[c], 1.0))
        t_on[c] = (a, b, k[m])
    row = dict(source=name, type=TYPE_NAME.get(typ, "all types"), intervals=n, channels_with_intervals=lit,
               channels=len(seq),
               median_duration_s=float(np.median(dur)) if dur else np.nan,
               p90_duration_s=float(np.quantile(dur, 0.9)) if dur else np.nan,
               median_gap_s=float(np.median(gaps)) if gaps else np.nan,
               onsets_per_channel_30d=float(np.mean(rate)), labeled_share=float(np.mean(share)))
    for delta in TM.DELTAS:
        t_sub = {c: v for c, v in t_on.items() if len(v[0])}
        if len(t_sub) >= 2:
            co, nch = TM.cooccurrence(t_sub, delta)
            row[f"co-occurrence {delta:.0f} s"] = float(co.mean())
            if delta == 3600.0:
                row["channels within 3600 s, median"] = float(np.median(nch))
                row["channels within 3600 s, p90"] = float(np.quantile(nch, 0.9))
    return row, np.asarray(dur), np.asarray(gaps), t_on


def main():
    """Compare the timing of the three generated datasets with the real data and write the tables."""
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    logf = open(os.path.join(OUT, "timing_three_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")

    ch, starts, events = EP.load()
    K = TM.knots()
    names = np.unique(ch.index.values)
    half = set(np.random.default_rng(SPLIT).choice(names, len(names) // 2, replace=False))
    ref = [c for c in names if c in half]
    other = [c for c in names if c not in half]
    sources = {"real, same channels": (ref, {c: events[c] for c in ref}),
               "real, other channels": (other, {c: events[c] for c in other})}
    for i, d in enumerate(DRAWS):
        path = os.path.join(GEN, "plans", f"plan_split{SPLIT}_draw{d}.csv")
        if not set(pd.read_csv(path).channel) <= set(ref):
            raise RuntimeError(f"{path}: channels outside the held-out half")
        sources[f"dataset {i + 1}"] = (ref, plan_events(path, ref))
    rows, keep = [], {}
    for name, (chans, evs) in sources.items():
        seq = TM.sequences(chans, evs, K)
        sp = spans(chans, K)
        keep[name] = seq
        for typ in list(EP.CATS) + ["all"]:
            row, dur, gaps, _ = table(name, seq, sp, typ)
            rows.append(row)
            keep[(name, typ, "duration")] = dur
            keep[(name, typ, "gap")] = gaps
        t_all = {c: v for c, v in seq.items() if len(v[0])}
        keep[(name, "burst")] = TM.cooccurrence(t_all, 3600.0)[1]
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "timing_three_table.csv"), index=False, encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    log(t.round(3).to_string(index=False))
    t_lo = min(min(v[0].min() for v in keep[n].values() if len(v[0])) for n in sources)
    figure_raster(keep, ref, t_lo)
    figure_distributions(keep)
    figure_monthly(keep, sources, t_lo)
    log("figures written to " + FIG)
    logf.close()


def style(ax):
    """Light axis style shared by the panels."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def figure_raster(keep, ref, t_lo):
    """Raster figure of the events of the real data and of the three datasets."""
    names = ["real, same channels", "dataset 1", "dataset 2", "dataset 3"]
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 20), sharex=True)
    ref = sorted(ref, key=lambda c: int(c.split("_")[1]))
    order = {c: i for i, c in enumerate(ref)}
    for ax, name in zip(axes, names):
        seq = keep[name]
        for c, (t0, t1, k) in seq.items():
            y = order[c]
            for typ in EP.CATS:
                m = k == EP.CATS.index(typ)
                if m.any():
                    a = (t0[m] - t_lo) / DAY
                    w = np.maximum((t1[m] - t0[m]) / DAY, 0.4)
                    ax.broken_barh(list(zip(a, w)), (y - 0.38, 0.76), facecolors=TYPE_COLOR[typ], lw=0)
        ax.set_ylim(-1, len(ref))
        ax.set_yticks(range(len(ref)))
        ax.set_yticklabels([c.replace("channel_", "") for c in ref], fontsize=6.5)
        ax.invert_yaxis()
        ax.set_ylabel("channel", fontsize=8, color=INK)
        ax.set_title(name.capitalize(), fontsize=10, color=INK, loc="left")
        style(ax)
    axes[-1].set_xlabel("days from the first onset", fontsize=9, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TYPE_COLOR[t]) for t in EP.CATS]
    fig.legend(handles, [TYPE_NAME[t] for t in EP.CATS], loc="upper right", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Labeled intervals per channel over the mission (bars widened to at least 0.4 days to stay visible)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(FIG, "fig_raster.png"), dpi=170)
    plt.close(fig)


def ecdf(ax, x, color, label, ls="-"):
    """Empirical cumulative distribution of the positive finite values."""
    x = np.sort(np.asarray(x, float))
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) == 0:
        return
    ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, lw=1.6 if ls == "-" else 1.3,
            ls=ls, label=f"{label} ({len(x)})")


def figure_distributions(keep):
    """Figure of the distributions of gaps and durations per type."""
    types = list(EP.CATS) + ["all"]
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    for j, typ in enumerate(types):
        for i, what in enumerate(("duration", "gap")):
            ax = axes[i, j]
            for name, col in SOURCE_COLOR.items():
                ecdf(ax, keep[(name, typ, what)], col, name, "--" if name.startswith("real, other") else "-")
            ax.set_xscale("log")
            ax.set_title(f"{TYPE_NAME.get(typ, 'All types')}: "
                         f"{'duration' if what == 'duration' else 'time between onsets on a channel'}",
                         fontsize=9, color=INK, loc="left")
            ax.set_xlabel("seconds (log scale)", fontsize=8, color=INK)
            ax.set_ylabel("cumulative share", fontsize=8, color=INK)
            for d, lab in ((60, "1 min"), (3600, "1 h"), (DAY, "1 day"), (30 * DAY, "30 days")):
                ax.axvline(d, color="#dddddd", lw=0.6, zorder=0)
            style(ax)
            ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    for j in range(4):
        axes[2, j].axis("off")
    ax = fig.add_subplot(3, 2, 5)
    for name, col in SOURCE_COLOR.items():
        x = keep[(name, "burst")]
        v, c = np.unique(x, return_counts=True)
        ax.plot(v, np.cumsum(c) / c.sum(), marker="o", ms=3, color=col, lw=1.4,
                ls="--" if name.startswith("real, other") else "-", label=name)
    ax.set_title("Channels with an onset within one hour of an onset (all types)", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("channels", fontsize=8, color=INK)
    ax.set_ylabel("cumulative share", fontsize=8, color=INK)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_distributions.png"), dpi=160)
    plt.close(fig)


def figure_monthly(keep, sources, t_lo):
    """Figure of the monthly event counts."""
    t_hi = max(max(v[0].max() for v in keep[n].values() if len(v[0])) for n in sources)
    bins = np.arange(0, (t_hi - t_lo) / DAY + 30, 30)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    for ax, typ in zip(axes, EP.CATS):
        for name, col in SOURCE_COLOR.items():
            seq = keep[name]
            t0 = np.concatenate([v[0][v[2] == EP.CATS.index(typ)] for v in seq.values()])
            cnt = np.histogram((t0 - t_lo) / DAY, bins=bins)[0] / len(seq)
            ax.step(bins[:-1], cnt, where="post", color=col, lw=1.4,
                    ls="--" if name.startswith("real, other") else "-", label=name)
        ax.set_title(f"{TYPE_NAME[typ]}: onsets per channel in each 30-day block", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("days from the first onset", fontsize=8, color=INK)
        style(ax)
    axes[0].set_ylabel("onsets per channel", fontsize=8, color=INK)
    axes[-1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_monthly.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
