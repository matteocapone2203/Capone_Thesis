"""Cross-channel structure of the faults in CATS, MetroPT-3, Marine and ALFA.

Two measures, each read against the fault-free control intervals of control_nominal.py:
1. Co-visibility: how often two channels both receive a class (corrected rule) in the same event.
2. Signal correlation: Pearson correlation of every channel pair inside the event window and in a
   window of the same length just before it. A fault that moves several channels together raises
   the correlation; the change on control intervals gives the level expected without a fault.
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
import scipy.io as sio  # noqa: E402

from new_common import CACHE, EXT, FIGURES, TABLES, contiguous, write_table  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore", category=RuntimeWarning)
TELEMETRY = ["bed1", "bed2", "bfo1", "bfo2", "bso1", "bso2", "bso3", "ced1", "cfo1", "cso1"]
MIN_LEN = 20
JUMP = 0.3
BLOCKS = 50


def blocks(a, nb):
    """Means of nb consecutive blocks along the time axis, so that slow joint movement is not hidden
    by sample-to-sample noise."""
    k = a.shape[1] // nb
    return a[:, :k * nb].reshape(a.shape[0], nb, k).mean(axis=2)


def pair_corr(X, s, e, lo):
    """Correlation matrices in [s, s+W-1] and [s-W, s-1], with W limited by lo and the event end."""
    W = min(e - s + 1, s - lo)
    if W < MIN_LEN:
        return None
    a = X[:, s:s + W]
    b = X[:, s - W:s]
    nb = min(BLOCKS, W // 2)
    with np.errstate(all="ignore"):
        return (np.corrcoef(a), np.corrcoef(b), np.corrcoef(blocks(a, nb)), np.corrcoef(blocks(b, nb)), W)


def collect(name, X, chans, items, kind):
    """One row per channel pair and interval: |r| inside and before, on samples and on block means."""
    rows = []
    iu = np.triu_indices(len(chans), 1)
    for ev, s, e, lo in items:
        r = pair_corr(X, s, e, lo)
        if r is None:
            continue
        ce, cb, se, sb, W = r
        for i, j in zip(*iu):
            if np.isnan(se[i, j]) or np.isnan(sb[i, j]):
                continue
            rows.append({"Dataset": name, "Kind": kind, "Event": ev, "A": chans[i], "B": chans[j],
                         "Window": W, "AbsInsideRaw": abs(ce[i, j]), "AbsBeforeRaw": abs(cb[i, j]),
                         "AbsInside": abs(se[i, j]), "AbsBefore": abs(sb[i, j])})
    return rows


def cats():
    """Cross-channel rows of the CATS events."""
    m = sio.loadmat(os.path.join(CACHE, "cats_data.mat"))
    names = [str(n[0]) if not isinstance(n, str) else n for n in m["numeric_names"].ravel()]
    X = pd.DataFrame(m["X"], columns=names)[TELEMETRY].to_numpy(dtype=float).T
    ev = pd.read_csv(os.path.join(CACHE, "cats_events.csv"))
    root = ev[ev["Role"] == "root cause"].sort_values("Start")
    ends = root["End"].to_numpy()
    items = []
    for k, (_, r) in enumerate(root.iterrows()):
        lo = int(ends[k - 1]) + 1 if k > 0 else 0
        items.append((int(r["Event"]), int(r["Start"]), int(r["End"]), lo))
    ctl = pd.read_csv(os.path.join(CACHE, "cats_control.csv")).drop_duplicates("Event")
    citems = [(int(r["Event"]), int(r["Start"]), int(r["End"]), 0) for _, r in ctl.iterrows()]
    vis = ev[["Event", "Channel", "Class"]]
    cvis = pd.read_csv(os.path.join(CACHE, "cats_control.csv"))[["Event", "Channel", "Class"]]
    return (collect("CATS", X, TELEMETRY, items, "event") + collect("CATS", X, TELEMETRY, citems, "control"),
            vis, cvis, {"X": X, "chans": TELEMETRY, "items": items})


def metropt():
    """Cross-channel rows of the MetroPT-3 leaks."""
    from metropt_classify import ANALOG, LEAKS
    p = os.path.join(EXT, "MetroPT3", "extracted_metropt3", "MetroPT3(AirCompressor).csv")
    df = pd.read_csv(p, usecols=["timestamp"] + ANALOG)
    ts = pd.to_datetime(df["timestamp"]).values
    X = df[ANALOG].to_numpy(dtype=float).T
    items, prev = [], 0
    for k, (a, b) in enumerate(LEAKS, 1):
        s = int(np.searchsorted(ts, np.datetime64(pd.Timestamp(a))))
        e = int(np.searchsorted(ts, np.datetime64(pd.Timestamp(b)), side="right")) - 1
        items.append((k, s, e, prev))
        prev = e + 1
    ctl = pd.read_csv(os.path.join(CACHE, "metropt_control.csv")).drop_duplicates("Event")
    citems = [(r["Event"], int(r["Start"]), int(r["End"]), 0) for _, r in ctl.iterrows()]
    # Recording gaps longer than 5 minutes: neither window may span one, otherwise a flat stretch
    # or a jump across the gap enters the correlation.
    gaps = np.flatnonzero(np.diff(ts).astype("timedelta64[s]").astype(float) > 300) + 1

    def cut(it):
        """Leak interval cut at the last gap before its start."""
        ev, s, e, lo = it
        before = gaps[gaps <= s]
        after = gaps[gaps > s]
        lo = max(lo, int(before[-1]) if len(before) else 0)
        e = min(e, int(after[0]) - 1 if len(after) else e)
        return ev, s, e, lo
    items, citems = [cut(i) for i in items], [cut(i) for i in citems]
    ev = pd.read_csv(os.path.join(CACHE, "metropt_events.csv"))
    cvis = pd.read_csv(os.path.join(CACHE, "metropt_control.csv"))
    return (collect("MetroPT-3", X, ANALOG, items, "event") + collect("MetroPT-3", X, ANALOG, citems, "control"),
            ev[["Event", "Channel", "Class"]], cvis[["Event", "Channel", "Class"]],
            {"X": X, "chans": ANALOG, "items": items})


def marine():
    """Cross-channel rows of the Marine faults."""
    from marine_classify import ROOT, TIME, read
    ev = pd.read_csv(os.path.join(CACHE, "marine_events.csv"))
    rows, keep = [], {}
    for f in sorted(glob.glob(os.path.join(ROOT, "*", "*.csv"))):
        name = os.path.splitext(os.path.basename(f))[0]
        chans = sorted(ev.loc[ev["Event"] == name, "Channel"].unique())
        if not chans:
            continue
        d = read(f)
        st = pd.to_numeric(d["Anomaly State"], errors="coerce").fillna(0).to_numpy() > 0
        s, n = int(np.argmax(st)), len(d)
        X = np.vstack([contiguous(pd.to_numeric(d[c], errors="coerce").to_numpy())[0] for c in chans])
        rows += collect("Marine Engine Fault", X, chans, [(name, s, n - 1, 0)], "event")
        h = s // 2
        rows += collect("Marine Engine Fault", X, chans, [(name, h, s - 1, 0)], "control")
        keep[name] = (X, chans, s, n - 1)
    cvis = pd.read_csv(os.path.join(CACHE, "marine_control.csv"))
    return rows, ev[["Event", "Channel", "Class"]], cvis[["Event", "Channel", "Class"]], {"runs": keep}


def alfa():
    """Cross-channel rows of the ALFA failures."""
    from alfa_classify import CHANNELS, ROOT
    fl = pd.read_csv(os.path.join(TABLES, "alfa_flights.csv"))
    pos = float((fl["Onset_s"] / fl["Duration_s"]).median())
    labels = [c[2] for c in CHANNELS]
    rows, keep = [], {}
    for _, f in fl.iterrows():
        if f["Failure"] == "no ground truth":
            continue
        topics = {}
        for name, col, label in CHANNELS:
            g = glob.glob(os.path.join(ROOT, f["Flight"], f"*mavros-{name}.csv"))[0]
            topics.setdefault(name, pd.read_csv(g))
        t = topics["nav_info-roll"]["%time"].to_numpy(dtype=float)
        X = []
        for name, col, label in CHANNELS:
            d = topics[name]
            tt = d["%time"].to_numpy(dtype=float)
            idx = np.clip(np.searchsorted(tt, t, side="right") - 1, 0, len(d) - 1)
            X.append(contiguous(d[col].to_numpy())[0][idx])
        X = np.vstack(X)
        n = X.shape[1]
        if np.isnan(f["Onset_s"]):
            s = int(round(pos * n))
            rows += collect("ALFA", X, labels, [(f["Flight"], s, n - 1, 0)], "control")
        else:
            on = int(np.searchsorted(t, t[0] + f["Onset_s"] * 1e9))
            rows += collect("ALFA", X, labels, [(f["Flight"], on, n - 1, 0)], "event")
            s = int(round(pos * on))
            rows += collect("ALFA", X, labels, [(f["Flight"], s, on - 1, 0)], "control")
            keep[f["Flight"]] = (X, labels, on, n - 1, f["Failure"])
    ev = pd.read_csv(os.path.join(CACHE, "alfa_events.csv"))
    cvis = pd.read_csv(os.path.join(CACHE, "alfa_control.csv"))
    return rows, ev[["Event", "Channel", "Class"]], cvis[["Event", "Channel", "Class"]], {"flights": keep}


def covis(vis):
    """Share of events in which both channels of a pair receive a class."""
    v = vis.assign(V=(vis["Class"] != "Unclassified").astype(float))
    M = v.pivot_table(index="Event", columns="Channel", values="V", aggfunc="max")
    out = {}
    cols = list(M.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = M[cols[i]], M[cols[j]]
            ok = a.notna() & b.notna()
            if ok.sum() == 0:
                continue
            out[(cols[i], cols[j])] = (float((a[ok] * b[ok]).mean()), int(ok.sum()))
    return out


def main():
    """Collect the cross-channel structure of every dataset and write the tables."""
    allrows, summary, pairtabs, extras = [], [], [], {}
    for key, fn in (("cats", cats), ("metropt", metropt), ("marine", marine), ("alfa", alfa)):
        rows, vis, cvis, extra = fn()
        extras[key] = extra
        r = pd.DataFrame(rows)
        r["Rise"] = r["AbsInside"] - r["AbsBefore"]
        allrows.append(r)
        ds = r["Dataset"].iloc[0]
        e, c = r[r["Kind"] == "event"], r[r["Kind"] == "control"]
        summary.append({
            "Dataset": ds, "Event intervals": e["Event"].nunique(), "Control intervals": c["Event"].nunique(),
            "Pairs per interval": int(e.groupby("Event").size().median()),
            "Median |r| before, events": e["AbsBefore"].median(), "Median |r| inside, events": e["AbsInside"].median(),
            "Median |r| before, control": c["AbsBefore"].median(), "Median |r| inside, control": c["AbsInside"].median(),
            f"Pairs with |r| rising over {JUMP}, events": float((e["Rise"] > JUMP).mean()),
            f"Pairs with |r| rising over {JUMP}, control": float((c["Rise"] > JUMP).mean()),
            "Median |r| on samples, before / inside, events":
                f"{e['AbsBeforeRaw'].median():.2f} / {e['AbsInsideRaw'].median():.2f}",
        })
        if key == "cats":
            # The root-cause and affected channel of each event, against the same pair on its control.
            cev = pd.read_csv(os.path.join(CACHE, "cats_events.csv")).drop_duplicates("Event")
            # Each control interval carries the number of the event it mirrors, hence the same pair.
            pairs = {int(q["Event"]): {q["RootCause"], q["Affected"]} for _, q in cev.iterrows()}
            sel = r.apply(lambda q: {q["A"], q["B"]} == pairs.get(int(q["Event"]), set()), axis=1)
            e2, c2 = r[sel & (r["Kind"] == "event")], r[sel & (r["Kind"] == "control")]
            summary.append({
                "Dataset": "CATS, root-cause and affected pair only", "Event intervals": len(e2),
                "Control intervals": len(c2), "Pairs per interval": 1,
                "Median |r| before, events": e2["AbsBefore"].median(), "Median |r| inside, events": e2["AbsInside"].median(),
                "Median |r| before, control": c2["AbsBefore"].median(), "Median |r| inside, control": c2["AbsInside"].median(),
                f"Pairs with |r| rising over {JUMP}, events": float((e2["Rise"] > JUMP).mean()),
                f"Pairs with |r| rising over {JUMP}, control": float((c2["Rise"] > JUMP).mean()),
                "Median |r| on samples, before / inside, events":
                    f"{e2['AbsBeforeRaw'].median():.2f} / {e2['AbsInsideRaw'].median():.2f}",
            })
        ce, cc = covis(vis), covis(cvis)
        pe = r[r["Kind"] == "event"].groupby(["A", "B"])["Rise"].mean()
        pc = r[r["Kind"] == "control"].groupby(["A", "B"])["Rise"].mean()
        for (a, b), (share, n) in ce.items():
            key2 = (a, b) if (a, b) in pe.index else (b, a)
            pairtabs.append({"Dataset": ds, "Channel A": a, "Channel B": b, "Events": n,
                             "Both with a class, events": share,
                             "Both with a class, control": cc.get((a, b), (np.nan, 0))[0],
                             "Mean |r| rise, events": pe.get(key2, np.nan),
                             "Mean |r| rise, control": pc.get(key2, np.nan)})
        print(key, "done", flush=True)
    R = pd.concat(allrows, ignore_index=True)
    R.to_csv(os.path.join(CACHE, "cross_channel_pairs.csv"), index=False, lineterminator="\n")
    S = pd.DataFrame(summary)
    write_table(S, "new_cross_corr_summary", "Channel-pair correlation inside the event and just before it",
                "Absolute Pearson correlation of every channel pair, inside the event window and in a window "
                "of the same length just before it. Control: the same on fault-free intervals. A rise well "
                "above the control means that the fault moves the channels together.")
    P = pd.DataFrame(pairtabs)
    P["Excess both with a class"] = P["Both with a class, events"] - P["Both with a class, control"]
    P["Excess |r| rise"] = P["Mean |r| rise, events"] - P["Mean |r| rise, control"]
    P = P.sort_values(["Dataset", "Excess both with a class"], ascending=[True, False])
    write_table(P, "new_cross_pairs", "Channel pairs: shown together by the fault and moved together by it",
                "Both with a class: share of events (or control intervals) in which both channels get a class "
                "from the corrected rule. Excess: events minus control.")
    print(S.to_string())
    figures(R, P, extras)


def heat(ax, P, ds, col, chans, title):
    """Heat map of one pairwise measure between the channels of one dataset."""
    n = len(chans)
    M = np.full((n, n), np.nan)
    q = P[P["Dataset"] == ds]
    ix = {c: i for i, c in enumerate(chans)}
    for _, r in q.iterrows():
        if r["Channel A"] in ix and r["Channel B"] in ix:
            i, j = ix[r["Channel A"]], ix[r["Channel B"]]
            M[i, j] = M[j, i] = r[col]
    im = ax.imshow(M, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
    ax.set_xticks(range(n), chans, rotation=90, fontsize=6)
    ax.set_yticks(range(n), chans, fontsize=6)
    ax.set_title(title, fontsize=9)
    return im


def figures(R, P, extras):
    """Draw the cross-channel figures."""
    marine_top = (P[P["Dataset"] == "Marine Engine Fault"]
                  .groupby("Channel A")["Excess |r| rise"].mean().abs().sort_values(ascending=False))
    mtop = sorted(marine_top.index[:14])
    specs = [("CATS", TELEMETRY), ("MetroPT-3", extras["metropt"]["chans"]),
             ("Marine Engine Fault", mtop), ("ALFA", extras["alfa"]["flights"][next(iter(extras["alfa"]["flights"]))][1])]
    for col, fname, lab in (("Excess |r| rise", "fig_cross_corr_rise.png",
                             "rise of |r| inside the event, events minus control"),
                            ("Excess both with a class", "fig_cross_covisibility.png",
                             "share of events with both channels classified, events minus control")):
        fig, axs = plt.subplots(2, 2, figsize=(11, 11), layout="constrained")
        for ax, (ds, ch) in zip(axs.ravel(), specs):
            im = heat(ax, P, ds, col, ch, ds)
        cb = fig.colorbar(im, ax=axs, fraction=0.03, pad=0.02, shrink=0.6)
        cb.set_label(lab, fontsize=8)
        fig.savefig(os.path.join(FIGURES, fname), dpi=200, bbox_inches="tight")
        plt.close(fig)

    # One event per dataset: the four channels whose correlation rises most, scaled on the window before.
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.5))
    ev = R[R["Kind"] == "event"]
    cases = []
    for ds in ["CATS", "MetroPT-3", "Marine Engine Fault", "ALFA"]:
        q = ev[ev["Dataset"] == ds]
        best = q.groupby("Event")["Rise"].mean().idxmax()
        cases.append((ds, best, q[q["Event"] == best].sort_values("Rise", ascending=False)))
    for ax, (ds, best, q) in zip(axs.ravel(), cases):
        chans = list(dict.fromkeys(list(q["A"].head(6)) + list(q["B"].head(6))))[:4]
        if ds == "CATS":
            X, allc = extras["cats"]["X"], TELEMETRY
            it = [i for i in extras["cats"]["items"] if i[0] == best][0]
            s, e, lo = it[1], it[2], it[3]
            label = f"event {best}"
        elif ds == "MetroPT-3":
            X, allc = extras["metropt"]["X"], extras["metropt"]["chans"]
            it = [i for i in extras["metropt"]["items"] if i[0] == best][0]
            s, e, lo = it[1], it[2], it[3]
            label = f"leak {best}"
        elif ds == "Marine Engine Fault":
            X, allc, s, e = extras["marine"]["runs"][best]
            lo, label = 0, best.replace("_", " ")
        else:
            X, allc, s, e, ft = extras["alfa"]["flights"][best]
            lo, label = 0, f"{ft} failure"
        W = min(e - s + 1, s - lo)
        t = np.arange(-W, W)
        for c in chans:
            x = X[allc.index(c), s - W:s + W]
            ref = x[:W]
            sd = np.std(ref) if np.std(ref) > 0 else 1.0
            ax.plot(t, (x - np.mean(ref)) / sd, lw=0.8, label=c)
        ax.axvspan(0, W, color="#d62728", alpha=0.08, lw=0)
        ax.set_title(f"{ds}: {label}", fontsize=9)
        ax.set_xlabel("samples from the onset", fontsize=8)
        ax.legend(fontsize=6, frameon=False, loc="upper left")
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].set_ylabel("scaled on the window before", fontsize=8)
    axs[1, 0].set_ylabel("scaled on the window before", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_cross_examples.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
