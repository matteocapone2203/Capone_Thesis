"""
Whole-mission view of the event timing, ESA mission 1, held-out channel half
of split 0.

Three sources on the same channels and the same mission time axis:
  real               the labeled intervals of the held-out channels
  current layer      channel renewal of longrun/event_process.py (first draw,
                     same random stream as hybrid_events.py)
  incident layer     first draw of the incident layer with matched pairing and
                     durations in samples (hybrid_plan_samples_seed0.csv)

Figures (hybrid/figures, new names):
  fig_whole_mission_timeline.png   every interval of every channel over the mission
  fig_whole_mission_zoom.png       the same three sources over a 20-day period
  fig_whole_mission_stats.png      incidents per 30 days, time between events,
                                   duration, channels reached within 10 minutes

Usage: python fig_whole_dataset.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import hybrid_events as HE  # noqa: E402

EP, TM = HE.EP, HE.TM
FIG = HE.FIG
SPLIT = 0
DAY = 86400.0
COLORS = {"Anomaly": "#0072B2", "Rare_Event": "#E69F00", "Comm_Gap": "#009E73"}
SOURCES = [("real", "Real (held-out channels)"),
           ("current", "Current event layer (each channel on its own)"),
           ("incident", "Incident layer (incident times + real channel sets)")]
CASCADE_S = 600.0
ZOOM_DAYS = 20.0


def save(fig, name):
    """Save a figure under a new name; existing files are never overwritten."""
    path = os.path.join(FIG, name)
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved", path, flush=True)


def to_rows(c, cat, u0, u1, K):
    """Interval rows of one channel converted to absolute times."""
    t0, t1 = TM.to_time(K, c, u0), TM.to_time(K, c, u1)
    return pd.DataFrame(dict(channel=c, cat=cat, t0=t0, t1=t1))


def load_sources():
    """Real, current-layer and incident-layer intervals of the held-out channels."""
    ch, starts, events = EP.load()
    K = TM.knots()
    names = np.unique(ch.index.values)
    rs = np.random.default_rng(SPLIT)
    half = set(rs.choice(names, len(names) // 2, replace=False))
    ref = [c for c in names if c in half]
    fit = [c for c in names if c not in half]
    real = pd.concat([to_rows(c, np.array(EP.CATS)[events[c][0]], events[c][1], events[c][2], K) for c in ref])
    gen = EP.Generators(fit, ch, events)
    rng = np.random.default_rng(1000 * SPLIT + EP.MODELS.index("channel renewal"))
    cur = []
    for c in ref:
        k, a, b = gen.draw("channel renewal", rng, starts[c][-1] + EP.WINDOW)
        cur.append(to_rows(c, np.array(EP.CATS)[k] if len(k) else np.array([], str), a, b, K))
    cur = pd.concat(cur)
    plan = pd.read_csv(os.path.join(HE.OUT, f"hybrid_plan_samples_seed{SPLIT}.csv"))
    inc = pd.concat([to_rows(c, g.cat.values, g.u0.values, g.u1.values, K) for c, g in plan.groupby("channel")])
    spans = {c: (K[c][1][0], K[c][1][-1]) for c in ref}
    T0 = min(K[c][1][0] for c in names)
    return ref, spans, T0, {"real": real, "current": cur, "incident": inc}


def raster(ax, d, order, T0, lo=None, hi=None, min_w=0.0):
    """Draw the intervals of each channel as horizontal bars."""
    y = d.channel.map({c: i for i, c in enumerate(order)}).values
    x0, x1 = (d.t0.values - T0) / DAY, (d.t1.values - T0) / DAY
    x1 = np.maximum(x1, x0 + min_w)
    for cat, col in COLORS.items():
        m = d.cat.values == cat
        ax.hlines(y[m], x0[m], x1[m], color=col, linewidth=2.2)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_yticks([])
    if lo is not None:
        ax.set_xlim(lo, hi)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7, colors="#555555")


def coverage(ax, order, spans, T0, lo=None, hi=None):
    """Grey background where the channel has data."""
    for i, c in enumerate(order):
        a, b = (spans[c][0] - T0) / DAY, (spans[c][1] - T0) / DAY
        ax.hlines(i, a, b, color="#eeeeee", linewidth=2.2, zorder=0)


def timeline(ref, spans, T0, src):
    """Whole-mission timeline of the real and generated intervals."""
    order = sorted(ref, key=lambda c: (spans[c][0], int(c.split("_")[1])))
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    width = 0.25
    for ax, (k, title) in zip(axes, SOURCES):
        coverage(ax, order, spans, T0)
        raster(ax, src[k], order, T0, min_w=width)
        n = len(src[k])
        ax.set_title(f"{title}: {n} intervals on {len(order)} channels", fontsize=9, loc="left")
        ax.set_ylabel("channel", fontsize=8)
    axes[-1].set_xlabel("mission day", fontsize=8)
    handles = [plt.Line2D([], [], color=c, lw=3) for c in COLORS.values()]
    handles.append(plt.Line2D([], [], color="#dddddd", lw=3))
    axes[0].legend(handles, ["Anomaly", "Rare Event", "Communication Gap", "channel has data"], fontsize=7,
                   frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.08))
    fig.suptitle("ESA mission 1, held-out channels: when faults happen, how long they last, which channels they reach",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_whole_mission_timeline.png")


def zoom(ref, spans, T0, src):
    """Zoom on a few days around the median real interval."""
    order = sorted(ref, key=lambda c: (spans[c][0], int(c.split("_")[1])))
    # The 20-day period around the median real onset, the same calendar period for every source.
    mid = np.median((src["real"].t0.values - T0) / DAY)
    lo, hi = mid - ZOOM_DAYS / 2, mid + ZOOM_DAYS / 2
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for ax, (k, title) in zip(axes, SOURCES):
        coverage(ax, order, spans, T0)
        raster(ax, src[k], order, T0, lo, hi, min_w=0.02)
        d = src[k]
        n = int((((d.t0 - T0) / DAY >= lo) & ((d.t0 - T0) / DAY <= hi)).sum())
        ax.set_title(f"{title}: {n} intervals in the period", fontsize=9, loc="left")
        ax.set_ylabel("channel", fontsize=8)
    axes[-1].set_xlabel("mission day", fontsize=8)
    fig.suptitle(f"Same channels, {ZOOM_DAYS:.0f}-day period: vertical stacks are incidents reaching several channels",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_whole_mission_zoom.png")


def cascade(d):
    """Number of distinct channels with an onset within CASCADE_S of every onset (the channel itself included)."""
    t = d.t0.values
    c = d.channel.values
    o = np.argsort(t)
    t, c = t[o], c[o]
    out = np.empty(len(t), int)
    for i in range(len(t)):
        a, b = np.searchsorted(t, t[i] - CASCADE_S), np.searchsorted(t, t[i] + CASCADE_S, "right")
        out[i] = len(set(c[a:b]))
    return out


def stats(ref, spans, T0, src):
    """Distribution figures of gaps, durations and co-occurrence."""
    style = {"real": ("#3b3b3b", "-"), "current": ("#c8641e", "--"), "incident": ("#2a6fdb", "-")}
    labels = {"real": "real", "current": "current layer", "incident": "incident layer"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    T1 = max(spans[c][1] for c in ref)
    edges = np.arange(0, (T1 - T0) / DAY + 30, 30)
    for k in labels:
        d = src[k]
        col, ls = style[k]
        x = (d.t0.values - T0) / DAY
        h = np.histogram(x, edges)[0]
        axes[0, 0].step(edges[:-1], h, where="post", color=col, ls=ls, lw=1.3, label=labels[k])
        gaps = np.concatenate([np.diff(np.sort(g.t0.values)) for _, g in d.groupby("channel") if len(g) > 1])
        g = np.sort(gaps / 3600.0)
        axes[0, 1].plot(g, np.arange(1, len(g) + 1) / len(g), color=col, ls=ls, lw=1.3, label=labels[k])
        dur = np.sort((d.t1.values - d.t0.values) / 60.0)
        axes[1, 0].plot(dur, np.arange(1, len(dur) + 1) / len(dur), color=col, ls=ls, lw=1.3, label=labels[k])
        cs = cascade(d)
        n = np.bincount(np.minimum(cs, 20), minlength=21)[1:] / len(cs)
        off = {"real": -0.27, "current": 0.0, "incident": 0.27}[k]
        axes[1, 1].bar(np.arange(1, 21) + off, n, width=0.27, color=col, label=labels[k])
    a = axes[0, 0]
    a.set_title("How often: interval onsets per 30 days", fontsize=9, loc="left")
    a.set_xlabel("mission day", fontsize=8)
    a = axes[0, 1]
    a.set_xscale("log")
    a.set_title("Time between consecutive faults on the same channel", fontsize=9, loc="left")
    a.set_xlabel("hours (log scale)", fontsize=8)
    a.set_ylabel("share of gaps up to this value", fontsize=8)
    a = axes[1, 0]
    a.set_xscale("log")
    a.set_title("How long: interval duration", fontsize=9, loc="left")
    a.set_xlabel("minutes (log scale)", fontsize=8)
    a.set_ylabel("share of intervals up to this value", fontsize=8)
    a = axes[1, 1]
    a.set_title("Chains: channels with an onset within 10 minutes of each onset", fontsize=9, loc="left")
    a.set_xlabel("channels (20 = 20 or more)", fontsize=8)
    a.set_ylabel("share of onsets", fontsize=8)
    a.set_xticks([1, 5, 10, 15, 20])
    for a in axes.ravel():
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(labelsize=7, colors="#555555")
        a.grid(color="#eeeeee", lw=0.6)
        a.legend(fontsize=7, frameon=False)
    fig.suptitle("ESA mission 1, held-out channels: timing statistics", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_whole_mission_stats.png")
    for k in labels:
        d = src[k]
        cs = cascade(d)
        print(f"{k}: intervals {len(d)}, median duration min {np.median((d.t1 - d.t0) / 60):.1f}, "
              f"onsets reaching >=2 channels {np.mean(cs >= 2):.3f}, median channels {np.median(cs):.0f}, "
              f"mean channels {cs.mean():.2f}", flush=True)


def zoom_incidents(ref, spans, T0, src, days=6.0, min_channels=5):
    """Every source on its own period, centred on an onset drawn at random among those reaching
    at least min_channels channels within CASCADE_S; the generated times are random, so a common
    calendar period would compare unrelated stretches."""
    order = sorted(ref, key=lambda c: (spans[c][0], int(c.split("_")[1])))
    rng = np.random.default_rng(11)
    fig, axes = plt.subplots(3, 1, figsize=(13, 9))
    for ax, (k, title) in zip(axes, SOURCES):
        d = src[k].sort_values("t0")
        cs = cascade(d)
        cand = np.flatnonzero(cs >= min_channels)
        coverage(ax, order, spans, T0)
        if len(cand) == 0:
            mid = np.median((d.t0.values - T0) / DAY)
            note = f"no onset reaches {min_channels} channels within 10 minutes"
        else:
            mid = (d.t0.values[int(rng.choice(cand))] - T0) / DAY
            note = f"period centred on a random onset reaching at least {min_channels} channels"
        lo, hi = mid - days / 4, mid + 3 * days / 4
        raster(ax, d, order, T0, lo, hi, min_w=0.005)
        ax.set_title(f"{title}: {note}", fontsize=9, loc="left")
        ax.set_ylabel("channel", fontsize=8)
        ax.set_xlabel("mission day", fontsize=8)
    fig.suptitle(f"{days:.0f}-day periods: vertical stacks are incidents reaching several channels",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_whole_mission_zoom_incidents.png")


if __name__ == "__main__":
    import sys
    os.makedirs(FIG, exist_ok=True)
    r, sp, t0, s = load_sources()
    if sys.argv[1:] == ["zoom_incidents"]:
        zoom_incidents(r, sp, t0, s)
    else:
        timeline(r, sp, t0, s)
        zoom(r, sp, t0, s)
        stats(r, sp, t0, s)
