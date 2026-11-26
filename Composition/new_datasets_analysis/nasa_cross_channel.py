"""NASA SMAP/MSL: do the labeled anomalies of different channels occur together?

The test series carry no timestamps, so the first step rebuilds a common time axis. Every .npy
file holds, besides the telemetry value, one-hot columns of the commands sent or received in each
sample. Two channels recorded over the same period show commands in the same samples; the lag
that best superposes the command activity of two channels gives their relative offset.
A lag is accepted when the overlap of command activity (Jaccard index) at that lag is at least
MIN_JACCARD, and at least ORBIT_FACTOR times the best value one orbit away (the command schedule
repeats about every 98 samples, so a shift of one orbit already gives a partial match).
Accepted pairs form groups; within a group every channel receives an offset on a common axis.

On that axis the second step measures how often a labeled event of one channel overlaps a labeled
event of another channel of the same group. Control: each channel's label mask is shifted
circularly within its own series by a random amount (N_SHIFT draws); this keeps the number and
length of the events and removes any alignment between channels.
The third step compares the signal correlation of channel pairs inside shared incidents with the
same pairs on windows of the same length without labels.

Sources (read only): Datasets/data/test, Datasets/Scripts/labeled_anomalies.csv,
relabel/Dataset_SMAP_MSL_relabel/events.csv (class of each event).
"""
import ast
import os
import sys
from collections import defaultdict, deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402

from new_common import CACHE, FIGURES, HERE, write_table  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
DATASETS = os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets")
RELABEL = os.path.join(os.path.dirname(HERE), "relabel", "Dataset_SMAP_MSL_relabel")
MIN_OVERLAP = 1000
MIN_ACTIVE = 50
MIN_JACCARD = 0.5
ORBIT = (90, 110)
ORBIT_FACTOR = 1.5
TOL = 60
N_SHIFT = 1000
BLOCKS = 50
SEED = 0


def load():
    """NASA labels, corrected classes and test series of every channel."""
    lab = pd.read_csv(os.path.join(DATASETS, "Scripts", "labeled_anomalies.csv"))
    cls = pd.read_csv(os.path.join(RELABEL, "events.csv"))
    names = sorted(f[:-4] for f in os.listdir(os.path.join(DATASETS, "data", "test")) if f.endswith(".npy"))
    data, rows = {}, []
    for ch in names:
        te = np.load(os.path.join(DATASETS, "data", "test", f"{ch}.npy"))
        sc = {25: "SMAP", 55: "MSL"}[te.shape[1]]
        data[ch] = {"x": te[:, 0].astype(float), "act": te[:, 1:].sum(axis=1) > 0, "sc": sc}
        for _, r in lab[lab["chan_id"] == ch].iterrows():
            for a, b in ast.literal_eval(r["anomaly_sequences"]):
                c = cls[(cls["Channel"] == ch) & (cls["Start"] == a + 1)]
                rows.append({"Channel": ch, "Spacecraft": sc, "Start": int(a), "End": int(b),
                             "Class": c["Class"].iloc[0] if len(c) else "Unclassified",
                             "ClassOriginal": c["ClassOriginal"].iloc[0] if len(c) else ""})
    ev = pd.DataFrame(rows).drop_duplicates(["Channel", "Start", "End"]).reset_index(drop=True)
    return data, ev


def jaccard_all_lags(a, b):
    """Jaccard index of two boolean series for every lag k (b index = a index - k)."""
    a, b = a.astype(float), b.astype(float)
    inter = np.rint(fftconvolve(a, b[::-1])).astype(int)
    lags = np.arange(-(len(b) - 1), len(a))
    ca, cb = np.concatenate([[0], np.cumsum(a)]), np.concatenate([[0], np.cumsum(b)])
    i0 = np.maximum(0, lags)
    i1 = np.minimum(len(a), len(b) + lags)
    ov = i1 - i0
    ok = ov >= MIN_OVERLAP
    na = np.where(ok, ca[np.clip(i1, 0, len(a))] - ca[np.clip(i0, 0, len(a))], 0)
    nb = np.where(ok, cb[np.clip(i1 - lags, 0, len(b))] - cb[np.clip(i0 - lags, 0, len(b))], 0)
    union = na + nb - inter
    with np.errstate(all="ignore"):
        j = np.where(ok & (union > 0), inter / union, np.nan)
    return lags, j, na, nb


def pair_lags(data):
    """Onset lags between the anomalies of every pair of channels, with a shuffled control."""
    names = sorted(data)
    rows = []
    rng = np.random.default_rng(SEED)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if data[a]["sc"] != data[b]["sc"]:
                continue
            lags, j, na, nb = jaccard_all_lags(data[a]["act"], data[b]["act"])
            if np.all(np.isnan(j)):
                continue
            k = int(np.nanargmax(j))
            d = np.abs(lags - lags[k])
            near = j[(d >= ORBIT[0]) & (d <= ORBIT[1])]
            orbit_best = float(np.nanmax(near)) if len(near) and not np.all(np.isnan(near)) else 0.0
            valid = np.flatnonzero(~np.isnan(j))
            rand = float(np.nanmedian(j[rng.choice(valid, size=min(200, len(valid)), replace=False)]))
            ok = bool(j[k] >= MIN_JACCARD and na[k] >= MIN_ACTIVE and nb[k] >= MIN_ACTIVE
                      and j[k] >= ORBIT_FACTOR * orbit_best)
            rows.append({"A": a, "B": b, "Spacecraft": data[a]["sc"], "Lag": int(lags[k]),
                         "Jaccard at lag": float(j[k]), "Best one orbit away": orbit_best,
                         "Median at random lags": rand, "Active rows A": int(na[k]), "Active rows B": int(nb[k]),
                         "Accepted": ok})
    return pd.DataFrame(rows)


def groups_and_offsets(names, P):
    """Connected groups of accepted pairs; offset of each channel on its group's axis (time of
    sample i of channel c = i + offset[c]); largest disagreement of the accepted lags."""
    acc = P[P["Accepted"]]
    adj = defaultdict(list)
    for _, r in acc.iterrows():
        # a[i] matches b[i - lag]: b sample m sits at a sample m + lag.
        adj[r["A"]].append((r["B"], r["Lag"]))
        adj[r["B"]].append((r["A"], -r["Lag"]))
    off, grp, g = {}, {}, 0
    for c in names:
        if c in off:
            continue
        off[c], grp[c] = 0, g
        q = deque([c])
        while q:
            u = q.popleft()
            for v, lag in adj[u]:
                if v not in off:
                    off[v], grp[v] = off[u] + lag, g
                    q.append(v)
        g += 1
    resid = [abs(off[r["B"]] - off[r["A"]] - r["Lag"]) for _, r in acc.iterrows()]
    base = defaultdict(lambda: 10 ** 9)
    for c in names:
        base[grp[c]] = min(base[grp[c]], off[c])
    off = {c: off[c] - base[grp[c]] for c in names}
    return grp, off, (max(resid) if resid else 0)


def overlaps(ev, tol, gs=None):
    """For every event, whether an event of another channel of the same group overlaps it
    (intervals widened by tol samples on each side). gs: alternative axis starts (shifted control)."""
    s = ev["GStart"].to_numpy() if gs is None else gs
    e = s + (ev["End"] - ev["Start"]).to_numpy()
    ch, gr = ev["Channel"].to_numpy(), ev["Group"].to_numpy()
    hit = ((s[:, None] - tol <= e[None, :] + tol) & (s[None, :] - tol <= e[:, None] + tol)
           & (ch[:, None] != ch[None, :]) & (gr[:, None] == gr[None, :]))
    return hit.any(axis=1)


def onsets_close(ev, tol, gs=None):
    """For every event, whether an event of another channel of the same group starts within tol
    samples of its start."""
    s = ev["GStart"].to_numpy() if gs is None else gs
    ch, gr = ev["Channel"].to_numpy(), ev["Group"].to_numpy()
    hit = (np.abs(s[:, None] - s[None, :]) <= tol) & (ch[:, None] != ch[None, :]) & (gr[:, None] == gr[None, :])
    return hit.any(axis=1)


def shifted(ev, data, off, rng):
    """Axis starts of the events after a random circular shift of each channel within its own
    series; an event that wraps keeps its length."""
    codes, uniq = pd.factorize(ev["Channel"])
    n = np.array([len(data[c]["x"]) for c in uniq])
    d = rng.integers(0, n)
    o = np.array([off[c] for c in uniq])
    return (ev["Start"].to_numpy() + d[codes]) % n[codes] + o[codes]


def incidents(ev, tol):
    """Clusters of events of the same group whose onsets follow each other within tol samples."""
    lab = np.full(len(ev), -1)
    k = 0
    for _, g in ev.groupby("Group"):
        g = g.sort_values("GStart")
        prev = -10 ** 9
        for i, r in g.iterrows():
            if r["GStart"] - prev > tol:
                k += 1
            prev = r["GStart"]
            lab[ev.index.get_loc(i)] = k
    return lab


def blocks(a, nb):
    """Block means of each row, used to compare channels of different rates."""
    k = a.shape[1] // nb
    return a[:, :k * nb].reshape(a.shape[0], nb, k).mean(axis=2)


def abs_corr(X):
    """Absolute correlation matrix of the block means."""
    nb = min(BLOCKS, X.shape[1] // 2)
    with np.errstate(all="ignore"):
        c = np.corrcoef(blocks(X, nb))
    iu = np.triu_indices(X.shape[0], 1)
    return np.abs(c[iu])


def on_axis(data, off, ch, s, e):
    """Telemetry of channel ch over axis samples [s, e], or None if it does not cover them."""
    i0, i1 = s - off[ch], e - off[ch]
    if i0 < 0 or i1 >= len(data[ch]["x"]):
        return None
    return data[ch]["x"][i0:i1 + 1]


def correlation_check(ev, data, off, rng):
    """For every pair of events of different channels of one incident: |r| of block means of the two
    telemetry values over the samples both events cover, against the same two channels on windows of
    the same length where neither channel carries a label."""
    rows = []
    masks = {}
    for ch in ev["Channel"].unique():
        m = np.zeros(len(data[ch]["x"]), dtype=bool)
        for _, r in ev[ev["Channel"] == ch].iterrows():
            m[r["Start"]:r["End"] + 1] = True
        masks[ch] = m
    for inc, g in ev.groupby("Incident"):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g.loc[i], g.loc[j]
                if a["Channel"] == b["Channel"]:
                    continue
                s, e = int(max(a["GStart"], b["GStart"])), int(min(a["GEnd"], b["GEnd"]))
                W = e - s + 1
                if W < 20:
                    continue
                pair = [a["Channel"], b["Channel"]]
                inside = abs_corr(np.vstack([on_axis(data, off, c, s, e) for c in pair]))[0]
                lo = max(off[c] for c in pair)
                hi = min(off[c] + len(data[c]["x"]) for c in pair) - W
                ctrl = []
                for _ in range(300):
                    if hi <= lo or len(ctrl) >= 30:
                        break
                    t = int(rng.integers(lo, hi))
                    if any(masks[c][t - off[c]:t - off[c] + W].any() for c in pair):
                        continue
                    ctrl.append(abs_corr(np.vstack([on_axis(data, off, c, t, t + W - 1) for c in pair]))[0])
                rows.append({"Incident": int(inc), "Spacecraft": a["Spacecraft"], "Channel A": pair[0],
                             "Channel B": pair[1], "Class A": a["Class"], "Class B": b["Class"],
                             "Onset gap (samples)": int(abs(a["GStart"] - b["GStart"])), "Shared samples": W,
                             "|r| inside": float(inside),
                             "Median |r| on unlabeled windows": float(np.nanmedian(ctrl)) if ctrl else np.nan,
                             "Unlabeled windows": len(ctrl)})
    return pd.DataFrame(rows)


def main():
    """Measure co-occurrence and correlation of the NASA anomalies and write the tables."""
    data, ev = load()
    names = sorted(data)
    P = pair_lags(data)
    grp, off, resid = groups_and_offsets(names, P)
    ev["Group"] = ev["Channel"].map(grp)
    ev["GStart"] = ev["Start"] + ev["Channel"].map(off)
    ev["GEnd"] = ev["End"] + ev["Channel"].map(off)
    P.to_csv(os.path.join(CACHE, "nasa_cross_pair_lags.csv"), index=False, lineterminator="\n")
    write_table(P[P["Accepted"]].sort_values(["Spacecraft", "A", "B"]), "nasa_cross_aligned_pairs",
                "NASA SMAP/MSL: channel pairs recorded over the same period",
                f"Lag found from the command columns (b sample i - lag matches a sample i). Accepted: Jaccard at "
                f"least {MIN_JACCARD}, at least {MIN_ACTIVE} command rows per channel in the overlap, and at least "
                f"{ORBIT_FACTOR} times the best value one orbit ({ORBIT[0]} to {ORBIT[1]} samples) away. "
                f"Largest disagreement of the accepted lags inside a group: {resid} samples.")

    ch = pd.DataFrame({"Channel": names, "Spacecraft": [data[c]["sc"] for c in names],
                       "Group": [grp[c] for c in names], "Offset": [off[c] for c in names],
                       "Test samples": [len(data[c]["x"]) for c in names]})
    size = ch.groupby("Group")["Channel"].transform("size")
    ch["Group size"] = size
    ev["Group size"] = ev["Channel"].map(dict(zip(ch["Channel"], size)))
    write_table(ch.sort_values(["Group", "Offset"]), "nasa_cross_channel_offsets",
                "NASA SMAP/MSL: common time axis rebuilt from the command columns",
                "Channels in the same group share a time axis; offset = position of the first test sample on it.")

    rng = np.random.default_rng(SEED)
    in_grp = ev[ev["Group size"] > 1].copy()
    summary = []
    shifts = [shifted(in_grp, data, off, rng) for _ in range(N_SHIFT)]
    for measure, fn, tol in (("interval overlap", overlaps, 0), ("onset within 60 samples", onsets_close, TOL),
                             ("onset within 10 samples", onsets_close, 10)):
        obs = fn(in_grp, tol)
        draws = np.vstack([fn(in_grp, tol, gs) for gs in shifts])
        for sc in ("SMAP", "MSL", "All"):
            sel = (in_grp["Spacecraft"] == sc).to_numpy() if sc != "All" else np.ones(len(in_grp), bool)
            c_sc = draws[:, sel].mean(axis=1)
            summary.append({"Measure": measure, "Spacecraft": sc,
                            "Events in multichannel groups": int(sel.sum()),
                            "Observed share": float(obs[sel].mean()),
                            "Shifted control: mean share": float(c_sc.mean()),
                            "Shifted control: 99th percentile": float(np.quantile(c_sc, 0.99)),
                            "Draws above observed": float((c_sc >= obs[sel].mean()).mean())})
        in_grp[measure] = obs
    S = pd.DataFrame(summary)
    write_table(S, "nasa_cross_cooccurrence",
                "NASA SMAP/MSL: labeled events shared with another channel",
                "Only channels whose group (shared time axis) has two or more channels. Interval overlap: the "
                "event overlaps an event of another channel. Onset within n samples: an event of another "
                "channel starts within n samples (one sample is about one minute). Control: each channel's "
                f"labels shifted circularly within its own series, {N_SHIFT} draws; last column = share of "
                "draws at or above the observed share.")

    in_grp["Incident"] = incidents(in_grp, TOL)
    inc = in_grp.groupby("Incident").agg(Group=("Group", "first"), Spacecraft=("Spacecraft", "first"),
                                          Channels=("Channel", "nunique"), Events=("Channel", "size"),
                                          Start=("GStart", "min"), End=("GEnd", "max"),
                                          Channel_list=("Channel", lambda s: " ".join(sorted(set(s)))),
                                          Classes=("Class", lambda s: " ".join(sorted(set(s)))))
    inc = inc.rename(columns={"Channel_list": "Channel list"})
    write_table(inc[inc["Channels"] > 1].sort_values("Channels", ascending=False).reset_index(),
                "nasa_cross_incidents", "NASA SMAP/MSL: incidents seen on more than one channel",
                f"Incident: events of the same group whose onsets follow each other within {TOL} samples. "
                "Start and End on the common axis. Classes: corrected rule.")
    per_sc = []
    for sc, g in inc.groupby("Spacecraft"):
        per_sc.append({"Spacecraft": sc, "Incidents": len(g), "On one channel": int((g["Channels"] == 1).sum()),
                       "On two channels": int((g["Channels"] == 2).sum()),
                       "On three or more channels": int((g["Channels"] >= 3).sum()),
                       "Largest incident (channels)": int(g["Channels"].max()),
                       "Events in incidents with 2+ channels": int(g.loc[g["Channels"] > 1, "Events"].sum()),
                       "Events in groups": int(g["Events"].sum())})
    write_table(pd.DataFrame(per_sc), "nasa_cross_incident_sizes",
                "NASA SMAP/MSL: how many channels each incident touches",
                "Only channels whose group has two or more channels.")

    C = correlation_check(in_grp, data, off, rng)
    if len(C):
        write_table(C, "nasa_cross_incident_correlation",
                    "NASA SMAP/MSL: signal correlation of channel pairs inside shared incidents",
                    f"Absolute Pearson correlation of up to {BLOCKS} block means over the samples both events cover. "
                    "Unlabeled windows: same two channels, same length, no label on either; up to 30 windows.")
    in_grp.to_csv(os.path.join(CACHE, "nasa_cross_events.csv"), index=False, lineterminator="\n")
    print(S.to_string())
    print(pd.DataFrame(per_sc).to_string())
    print(inc[inc["Channels"] > 1].sort_values("Channels", ascending=False).head(20).to_string())
    print(C.to_string() if len(C) else "no correlation rows")
    figure(ch, ev, data, off)


def figure(ch, ev, data, off):
    """Labeled events of the largest groups on their rebuilt common axis."""
    big = ch[ch["Group size"] > 1].groupby("Group").size().sort_values(ascending=False)
    colors = {"Bias": "#2a78b5", "Drifting": "#d9822b", "Erratic_Behavior": "#3a9a5b",
              "Spikes": "#c2413b", "Unclassified": "#8a8a8a"}
    for k, gid in enumerate(big.index[:2]):
        cc = ch[ch["Group"] == gid].sort_values("Offset")
        fig, ax = plt.subplots(figsize=(10, 0.28 * len(cc) + 1.6))
        for y, (_, r) in enumerate(cc.iterrows()):
            ax.plot([r["Offset"], r["Offset"] + r["Test samples"]], [y, y], color="#d0d0d0", lw=3,
                    solid_capstyle="butt")
            for _, e in ev[ev["Channel"] == r["Channel"]].iterrows():
                ax.plot([e["GStart"], e["GEnd"] + 1], [y, y], color=colors.get(e["Class"], "#8a8a8a"), lw=6,
                        solid_capstyle="butt")
        ax.set_yticks(range(len(cc)), cc["Channel"], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("samples on the common axis (about one minute each)", fontsize=8)
        sc = cc["Spacecraft"].iloc[0]
        ax.set_title(f"{sc}: channels recorded over the same period, labeled anomalies by class", fontsize=9)
        for c, col in colors.items():
            ax.plot([], [], color=col, lw=6, label=c.replace("_", " "))
        ax.plot([], [], color="#d0d0d0", lw=3, label="test series")
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.3 / len(cc)),
                  ncol=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES, f"fig_nasa_common_axis_{sc.lower()}_{k + 1}.png"), dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
