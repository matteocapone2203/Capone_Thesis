"""Order and delay of the per-channel onsets inside one fault event (CATS, MetroPT-3, Marine, ALFA).

The datasets label one interval per event, not one per channel, so the onset of each channel is read
from the signal: the moving mean over k samples (k = one fiftieth of the window) is compared with the
window of the same length just before the labeled onset, and the channel onset is the first sample
from which the scaled deviation stays above Z for k consecutive samples. Onsets closer than k samples
are not separable and count as simultaneous. The same detector on the fault-free control intervals
gives the level of onsets and delays expected without a fault.
"""
import glob
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import cross_channel_new as cc  # noqa: E402
from new_common import EXT, FIGURES, write_table  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore", category=RuntimeWarning)
Z = 4.0
PARTS = 50
CAPTURED = []


def capture(name, X, chans, items, kind):
    """Replacement of cc.collect: keeps the signals and intervals instead of computing correlations."""
    CAPTURED.append((name, X, list(chans), items, kind))
    return []


def movmean(x, k):
    """Moving mean of width k with the first values padded."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = (c[k:] - c[:-k]) / k
    return np.concatenate([np.full(k - 1, out[0]), out])


def onsets(X, s, e, lo):
    """Per-channel onset offsets (samples after s, NaN when none) and the smoothing length k."""
    W = min(e - s + 1, s - lo)
    if W < cc.MIN_LEN:
        return None, 0, 0
    k = max(2, W // PARTS)
    seg = X[:, s - W:s + W]
    out = np.full(X.shape[0], np.nan)
    peak = np.zeros(X.shape[0])
    for i in range(X.shape[0]):
        m = movmean(seg[i], k)
        ref = m[k:W]
        sd = np.std(ref)
        if not np.isfinite(sd) or sd == 0:
            sd = np.std(seg[i, :W])
        if not np.isfinite(sd) or sd == 0:
            continue
        z = np.abs(m[W:] - np.mean(ref)) / sd
        above = z > Z
        run = np.convolve(above.astype(int), np.ones(k, dtype=int), mode="valid") == k
        hit = np.flatnonzero(run)
        if len(hit):
            out[i] = hit[0]
            peak[i] = float(np.max(z))
    return out, k, W


def steps():
    """Median sampling step in seconds of each dataset, read from the time columns."""
    from alfa_classify import ROOT as AROOT
    from marine_classify import ROOT as MROOT, read
    ts = pd.to_datetime(pd.read_csv(os.path.join(EXT, "MetroPT3", "extracted_metropt3",
                                                 "MetroPT3(AirCompressor).csv"), usecols=["timestamp"])["timestamp"])
    metro = float(np.median(np.diff(ts.values).astype("timedelta64[ms]").astype(float))) / 1000
    marine = []
    for f in sorted(glob.glob(os.path.join(MROOT, "*", "*.csv")))[:5]:
        tm = pd.to_numeric(read(f)["Time_rel"], errors="coerce").to_numpy()
        marine.append(np.nanmedian(np.diff(tm)))
    print("Marine Time_rel steps", marine, flush=True)
    marine = float(np.median(marine))
    alfa = []
    for g in sorted(glob.glob(os.path.join(AROOT, "*", "*mavros-nav_info-roll.csv")))[:10]:
        alfa.append(np.median(np.diff(pd.read_csv(g)["%time"].to_numpy(dtype=float))) / 1e9)
    return {"CATS": 1.0, "MetroPT-3": metro, "Marine Engine Fault": marine, "ALFA": float(np.median(alfa))}


def main():
    """Collect the per-channel onsets of every dataset and write the order and delay tables."""
    cc.collect = capture
    for fn in (cc.cats, cc.metropt, cc.marine, cc.alfa):
        fn()
        print(fn.__name__, "loaded", flush=True)
    dt = steps()
    print(dt, flush=True)
    rows, pairs, keep = [], [], []
    for name, X, chans, items, kind in CAPTURED:
        for ev, s, e, lo in items:
            on, k, W = onsets(X, s, e, lo)
            if on is None:
                continue
            got = np.flatnonzero(~np.isnan(on))
            spread = float(np.nanmax(on) - np.nanmin(on)) if len(got) >= 2 else np.nan
            rows.append({"Dataset": name, "Kind": kind, "Event": ev, "Channels": len(chans),
                         "Channels with onset": len(got), "k": k, "Window": W,
                         "Spread samples": spread, "Spread s": spread * dt[name] if spread == spread else np.nan,
                         "Simultaneous": bool(spread <= k) if spread == spread else np.nan})
            first = np.nanmin(on) if len(got) else np.nan
            for a in got:
                for b in got:
                    if a < b:
                        pairs.append({"Dataset": name, "Kind": kind, "Event": ev, "A": chans[a], "B": chans[b],
                                      "Lag B minus A": on[b] - on[a], "k": k})
            if kind == "event" and len(got) >= 2:
                keep.append((name, ev, X, chans, s, W, on, k, first))
    R = pd.DataFrame(rows)
    P = pd.DataFrame(pairs)
    R.to_csv(os.path.join(cc.CACHE, "onset_lags_events.csv"), index=False, lineterminator="\n")
    P.to_csv(os.path.join(cc.CACHE, "onset_lags_pairs.csv"), index=False, lineterminator="\n")

    summ = []
    for (ds, kind), g in R.groupby(["Dataset", "Kind"], sort=False):
        m = g[g["Channels with onset"] >= 2]
        st = m[~m["Simultaneous"].astype(bool)]
        summ.append({"Dataset": ds, "Intervals": kind, "Number": len(g),
                     "Median channels": int(g["Channels"].median()),
                     "Share with an onset in 1+ channel": float((g["Channels with onset"] >= 1).mean()),
                     "Share with onsets in 2+ channels": float((g["Channels with onset"] >= 2).mean()),
                     "Of these, share all within k": float(m["Simultaneous"].astype(bool).mean()) if len(m) else np.nan,
                     "Of these, share staggered": float(1 - m["Simultaneous"].astype(bool).mean()) if len(m) else np.nan,
                     "Staggered: median spread (s)": float(st["Spread s"].median()) if len(st) else np.nan,
                     "Staggered: median spread over window": float((st["Spread samples"] / st["Window"]).median())
                     if len(st) else np.nan,
                     "Step (s)": dt[ds]})
    S = pd.DataFrame(summ)
    write_table(S, "new_onset_lags", "Per-channel onsets inside one event: simultaneous or staggered",
                f"Channel onset: first sample after the labeled onset from which the moving mean over k samples "
                f"(k = window / {PARTS}) stays more than {Z:g} reference deviations away from the window before, "
                "for k samples. Staggered: the last channel starts more than k samples after the first. "
                "Control: the same detector on fault-free intervals, where every onset is false.")

    # Ordered pairs: does one channel consistently start before the other?
    E = P[(P["Kind"] == "event") & (P["Lag B minus A"].abs() > P["k"])]
    C = P[(P["Kind"] == "control") & (P["Lag B minus A"].abs() > P["k"])]
    cnt = {}
    for _, q in E.iterrows():
        a, b, lag = q["A"], q["B"], q["Lag B minus A"]
        lead, foll = (a, b) if lag > 0 else (b, a)
        key = (q["Dataset"],) + tuple(sorted((a, b)))
        d = cnt.setdefault(key, {"n": 0, "first": {}, "lags": []})
        d["n"] += 1
        d["first"][lead] = d["first"].get(lead, 0) + 1
        d["lags"].append(abs(lag) * dt[q["Dataset"]])
    ctl_n = C.groupby("Dataset").size()
    ordr = []
    for (ds, a, b), d in cnt.items():
        if d["n"] < 3:
            continue
        lead = max(d["first"], key=d["first"].get)
        ordr.append({"Dataset": ds, "Leader": lead, "Follower": b if lead == a else a,
                     "Staggered events": d["n"], "Share with the same leader": d["first"][lead] / d["n"],
                     "Median delay (s)": float(np.median(d["lags"]))})
    O = pd.DataFrame(ordr).sort_values(["Dataset", "Staggered events", "Share with the same leader"],
                                       ascending=[True, False, False])
    write_table(O.groupby("Dataset").head(8), "new_onset_order",
                "Channel pairs with staggered onsets: which channel starts first",
                "Pairs with staggered onsets (delay above k) in at least 3 events. Share with the same leader: "
                "fraction of these events in which the leader starts first; 0.5 means no fixed order. "
                "Staggered pairs on control intervals: " + ", ".join(f"{k} {v}" for k, v in ctl_n.items()) + ".")
    print(S.to_string())
    print(O.groupby("Dataset").head(8).to_string())
    figure(keep, dt)


def figure(keep, dt):
    """For each dataset the staggered event with the largest spread among clearly detected channels."""
    cev = pd.read_csv(os.path.join(cc.CACHE, "cats_events.csv")).drop_duplicates("Event").set_index("Event")
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for ax, ds in zip(axs.ravel(), ["CATS", "MetroPT-3", "Marine Engine Fault", "ALFA"]):
        cand = [c for c in keep if c[0] == ds and (np.nanmax(c[6]) - np.nanmin(c[6])) > 3 * c[7]]
        role = {}
        if ds == "CATS":
            # CATS: the root-cause channel and the affected channel of the event whose delay is closest
            # to the median delay among the events in which the affected channel starts later.
            pick = []
            for c in cand:
                ra, af = cev.loc[int(c[1]), "RootCause"], cev.loc[int(c[1]), "Affected"]
                if ra in c[3] and af in c[3]:
                    lag = c[6][c[3].index(af)] - c[6][c[3].index(ra)]
                    if lag > 3 * c[7]:
                        pick.append((lag, c, ra, af))
            if pick:
                med = np.median([p[0] for p in pick])
                lag, c, ra, af = min(pick, key=lambda p: abs(p[0] - med))
                cand = [c]
                role = {ra: " (root cause)", af: " (affected)"}
        if not cand:
            ax.set_title(f"{ds}: no staggered event", fontsize=9)
            continue
        name, ev, X, chans, s, W, on, k, first = max(
            cand, key=lambda c: (np.sum(~np.isnan(c[6])) >= 2) * (np.nanmax(c[6]) - np.nanmin(c[6])) / c[5])
        if role:
            idx = [chans.index(ch) for ch in role]
        else:
            idx = np.argsort(np.where(np.isnan(on), np.inf, on))[:4]
            idx = [i for i in idx if not np.isnan(on[i])]
        t = (np.arange(-W, W)) * dt[ds]
        shown = []
        for i in idx:
            x = X[i, s - W:s + W]
            ref = x[:W]
            sd = np.std(ref) if np.std(ref) > 0 else 1.0
            y = (x - np.mean(ref)) / sd
            shown.append(y)
            line, = ax.plot(t, y, lw=0.8, label=f"{chans[i]}{role.get(chans[i], '')}: +{on[i] * dt[ds]:.0f} s")
            ax.axvline(on[i] * dt[ds], color=line.get_color(), ls="--", lw=0.9)
        # Isolated single-sample excursions would otherwise flatten every other curve.
        lo_, hi_ = np.nanpercentile(np.concatenate(shown), [0.5, 99.5])
        pad = 0.1 * (hi_ - lo_)
        ax.set_ylim(lo_ - pad, hi_ + pad)
        ax.axvspan(0, W * dt[ds], color="#d62728", alpha=0.07, lw=0)
        lab = ev.replace("_", " ") if isinstance(ev, str) else f"event {ev}"
        ax.set_title(f"{ds}: {lab}", fontsize=9)
        ax.set_xlabel("seconds from the labeled onset", fontsize=8)
        ax.legend(fontsize=6, frameon=False, loc="upper left")
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("scaled on the window before", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_onset_lags_examples.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
