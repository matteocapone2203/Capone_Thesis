"""Unified table of multichannel fault propagation: ESA missions 1 and 2, NASA SMAP/MSL, CATS, RflyMAD, ALFA.

One row per (incident, channel) with the onset on that channel, the lag from the first channel of the
incident and the rank of the onset. Two onset sources are combined:
1. Labels (ESA, NASA): every channel has its own labeled onset. NASA channels are placed on a common
   axis through the command vectors (nasa_cross_channel.py); one sample is about one minute.
2. Signal (CATS, RflyMAD, ALFA): one labeled interval per event, the channel onset is read from the
   signal with the detector of onset_lag_new.py. The same detector on fault-free control intervals
   gives the delays expected without a fault, so every detector-based figure has a control row.
The first channel of an incident is called the root; CATS also labels a root-cause channel and an
affected channel, RflyMAD labels the faulty sensor group.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.normpath(os.path.join(HERE, "..", "new_datasets_analysis"))
sys.path.insert(0, NEW)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import cross_channel_new as cc  # noqa: E402
from onset_lag_new import onsets  # noqa: E402

OUT = os.path.join(HERE, "propagation_v2")
FIG_NAME = "fig_propagation_lags_v2.png"
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
FIG = os.path.join(HERE, "figures")
INC = os.path.join(HERE, "incidents")
NASA_STEP_S = 60.0
RFLY_STEP_S = 0.1
CATS_STEP_S = 1.0
CAPTURED = []
COLS = ["Dataset", "Kind", "Incident", "Fault type", "Channel", "Group", "Onset source", "Onset (s)",
        "Lag from first channel (s)", "Rank", "Tolerance (s)", "Labeled root", "Labeled affected"]


def capture(name, X, chans, items, kind):
    """Replacement of cc.collect that keeps the signals and intervals."""
    CAPTURED.append((name, X, list(chans), items, kind))
    return []


def alfa_step():
    """Median sampling step of ALFA in seconds, read from the roll topic of the first flights."""
    from alfa_classify import ROOT
    st = []
    for g in sorted(glob.glob(os.path.join(ROOT, "*", "*mavros-nav_info-roll.csv")))[:10]:
        st.append(np.median(np.diff(pd.read_csv(g)["%time"].to_numpy(dtype=float))) / 1e9)
    return float(np.median(st))


def ranks(lag):
    """Dense rank of the onsets (1 = first), NaN where there is no onset."""
    out = np.full(len(lag), np.nan)
    ok = ~np.isnan(lag)
    if ok.any():
        u = np.unique(lag[ok])
        out[ok] = np.searchsorted(u, lag[ok]) + 1
    return out


def detector_rows():
    """CATS and ALFA: per-channel onsets of every event and control interval."""
    cc.collect = capture
    cc.cats()
    cc.alfa()
    dt = {"CATS": CATS_STEP_S, "ALFA": alfa_step()}
    croles = {}
    for kind, f in (("event", "cats_events.csv"), ("control", "cats_control.csv")):
        d = pd.read_csv(os.path.join(cc.CACHE, f))
        croles[kind] = d.set_index(["Event", "Channel"])["Role"].to_dict() if "Role" in d else {}
    ctype = pd.read_csv(os.path.join(cc.CACHE, "cats_events.csv")).drop_duplicates("Event") \
        .set_index("Event")["EventType"].to_dict()
    afail = pd.read_csv(os.path.join(cc.TABLES, "alfa_flights.csv")).set_index("Flight")["Failure"].to_dict()
    rows = []
    for name, X, chans, items, kind in CAPTURED:
        for ev, s, e, lo in items:
            on, k, W = onsets(X, s, e, lo)
            if on is None:
                continue
            lag = on - np.nanmin(on) if np.any(~np.isnan(on)) else on
            rk = ranks(lag)
            for i, ch in enumerate(chans):
                role = croles.get(kind, {}).get((ev, ch), "") if name == "CATS" else ""
                rows.append({"Dataset": name, "Kind": kind, "Incident": str(ev),
                             "Fault type": ctype.get(ev, "") if name == "CATS" else afail.get(ev, ""),
                             "Channel": ch, "Group": "", "Onset source": "signal",
                             "Onset (s)": on[i] * dt[name], "Lag from first channel (s)": lag[i] * dt[name],
                             "Rank": rk[i], "Tolerance (s)": k * dt[name],
                             "Labeled root": role == "root cause", "Labeled affected": role == "affected"})
    return pd.DataFrame(rows, columns=COLS), dt


def rfly_rows():
    """RflyMAD: per-signal onsets after the injection, already computed by rfly_cross_channel.py."""
    o = pd.read_csv(os.path.join(cc.CACHE, "rfly_cross_onsets.csv"))
    o["first"] = o.groupby(["Kind", "Event"])["Onset_s"].transform("min")
    o["lag"] = o["Onset_s"] - o["first"]
    o["rank"] = o.groupby(["Kind", "Event"])["lag"].rank(method="dense")
    return pd.DataFrame({"Dataset": "RflyMAD", "Kind": o["Kind"], "Incident": o["Event"],
                         "Fault type": o["Target"] + " " + o["Mode"], "Channel": o["Channel"], "Group": o["Group"],
                         "Onset source": "signal", "Onset (s)": o["Onset_s"], "Lag from first channel (s)": o["lag"],
                         "Rank": o["rank"], "Tolerance (s)": o["k_s"],
                         "Labeled root": o["Group"] == o["Target"], "Labeled affected": False})[COLS]


def nasa_rows():
    """NASA SMAP/MSL: labeled onsets on the common axis, incidents with two or more channels."""
    d = pd.read_csv(os.path.join(cc.CACHE, "nasa_cross_events.csv")).dropna(subset=["Incident"])
    n = d.groupby("Incident")["Channel"].nunique()
    d = d[d["Incident"].isin(n[n >= 2].index)].copy()
    d = d.sort_values("GStart").drop_duplicates(["Incident", "Channel"])
    d["lag"] = d["GStart"] - d.groupby("Incident")["GStart"].transform("min")
    d["rank"] = d.groupby("Incident")["lag"].rank(method="dense")
    return pd.DataFrame({"Dataset": "NASA " + d["Spacecraft"], "Kind": "event",
                         "Incident": d["Incident"].astype(int).astype(str), "Fault type": d["Class"],
                         "Channel": d["Channel"], "Group": d["Channel"].str.split("-").str[0],
                         "Onset source": "label", "Onset (s)": d["GStart"] * NASA_STEP_S,
                         "Lag from first channel (s)": d["lag"] * NASA_STEP_S, "Rank": d["rank"],
                         "Tolerance (s)": 0.0, "Labeled root": False, "Labeled affected": False})[COLS]


def esa_rows():
    """ESA missions 1 to 3: labeled onsets per channel, Anomaly and Rare Event only."""
    out = []
    for m in (1, 2, 3):
        d = pd.read_csv(os.path.join(INC, f"incident_channels_M{m}.csv"))
        d = d[d["Category"].isin(["Anomaly", "Rare Event"])].copy()
        # Absolute onset in seconds since 1970-01-01 UTC; total_seconds avoids the unit of the parsed dtype.
        onset = (pd.to_datetime(d["Onset"], utc=True, format="ISO8601") - EPOCH).dt.total_seconds()
        # Dense rank of the lag, as for the other datasets (the incident table stores the minimum rank).
        rank = d.groupby("ID")["Lag from event onset (s)"].rank(method="dense")
        out.append(pd.DataFrame({"Dataset": f"ESA mission {m}", "Kind": "event",
                                 "Incident": d["ID"].astype(str), "Fault type": d["Category"],
                                 "Channel": d["Channel"], "Group": d["Subsystem"], "Onset source": "label",
                                 "Onset (s)": onset, "Lag from first channel (s)": d["Lag from event onset (s)"],
                                 "Rank": rank, "Tolerance (s)": 0.0,
                                 "Labeled root": False, "Labeled affected": False}))
    return pd.concat(out, ignore_index=True)[COLS]


def summary(U):
    """Per dataset, kind and (ESA only) category."""
    U = U.copy()
    U["Key"] = np.where(U["Dataset"].str.startswith("ESA"), U["Dataset"] + ", " + U["Fault type"], U["Dataset"])
    rows = []
    for (key, kind), g in U.groupby(["Key", "Kind"], sort=False):
        per = []
        for inc, h in g.groupby("Incident"):
            lag = h["Lag from first channel (s)"].dropna().to_numpy()
            tol = float(h["Tolerance (s)"].iloc[0])
            later = lag[lag > 0]
            root = h[h["Labeled root"]]
            per.append({"n": len(lag), "spread": lag.max() if len(lag) else np.nan,
                        "stag": bool(len(lag) >= 2 and lag.max() > tol),
                        "med": float(np.median(later)) if len(later) else np.nan,
                        "root_first": (bool((root["Lag from first channel (s)"] <= tol).any())
                                       if len(root) and root["Lag from first channel (s)"].notna().any() else np.nan)})
        P = pd.DataFrame(per)
        multi = P[P["n"] >= 2]
        stag = multi[multi["stag"]]
        rf = P["root_first"].dropna()
        lagall = g["Lag from first channel (s)"]
        pooled = lagall[lagall > g["Tolerance (s)"]]
        rows.append({"Dataset": key, "Intervals": kind, "Incidents": len(P),
                     "With onsets on 2 or more channels": len(multi),
                     "Median channels with an onset (of these)": float(multi["n"].median()) if len(multi) else np.nan,
                     "Share staggered (of these)": float(len(stag) / len(multi)) if len(multi) else np.nan,
                     "Median lag of later channels (s)": float(stag["med"].median()) if len(stag) else np.nan,
                     "Median lag of later channels, pooled (s)": float(pooled.median()) if len(pooled) else np.nan,
                     "Median first-to-last spread (s)": float(stag["spread"].median()) if len(stag) else np.nan,
                     "Share with the labeled root first": float(rf.mean()) if len(rf) else np.nan,
                     "Onset source": g["Onset source"].iloc[0],
                     "Median tolerance (s)": float(g["Tolerance (s)"].median())})
    return pd.DataFrame(rows)


def cats_root_affected(U):
    """CATS: delay of the labeled affected channel after the labeled root-cause channel."""
    c = U[(U["Dataset"] == "CATS") & (U["Kind"] == "event")]
    rows = []
    for inc, h in c.groupby("Incident"):
        r, a = h[h["Labeled root"]], h[h["Labeled affected"]]
        if len(r) and len(a):
            rows.append({"Incident": inc, "Root": r["Channel"].iloc[0], "Affected": a["Channel"].iloc[0],
                         "Root onset (s)": r["Onset (s)"].iloc[0], "Affected onset (s)": a["Onset (s)"].iloc[0],
                         "Tolerance (s)": r["Tolerance (s)"].iloc[0]})
    R = pd.DataFrame(rows)
    both = R.dropna(subset=["Root onset (s)", "Affected onset (s)"]).copy()
    both["Delay (s)"] = both["Affected onset (s)"] - both["Root onset (s)"]
    t = both["Tolerance (s)"]
    return R, both, {"Events with both labels": len(R), "Both channels with an onset": len(both),
                     "Affected after root (delay above tolerance)": float((both["Delay (s)"] > t).mean()),
                     "Within tolerance": float((both["Delay (s)"].abs() <= t).mean()),
                     "Affected before root": float((both["Delay (s)"] < -t).mean()),
                     "Median delay when after (s)": float(both.loc[both["Delay (s)"] > t, "Delay (s)"].median())}


def rfly_root_chance(U):
    """RflyMAD: share of fault flights whose faulty group starts first, against the share expected on the
    fault-free control flights for the same mix of faulty groups."""
    r = U[U["Dataset"] == "RflyMAD"].dropna(subset=["Lag from first channel (s)"])
    g = r.groupby(["Kind", "Incident", "Group"]).agg(lag=("Lag from first channel (s)", "min"),
                                                     tol=("Tolerance (s)", "first")).reset_index()
    g["first"] = g["lag"] <= g["tol"]
    ev = r[r["Kind"] == "event"].drop_duplicates("Incident")
    target = ev["Fault type"].str.split(" ").str[0].value_counts(normalize=True)
    ctl = g[g["Kind"] == "control"]
    nctl = ctl["Incident"].nunique()
    share = {t: ctl.loc[ctl["Group"] == t, "first"].sum() / nctl for t in target.index}
    obs = g[(g["Kind"] == "event")].merge(ev[["Incident", "Fault type"]], on="Incident")
    obs = obs[obs["Group"] == obs["Fault type"].str.split(" ").str[0]]
    return {"Fault flights with an onset on the faulty group": int(len(obs)),
            "Faulty group first (fault flights)": float(obs["first"].mean()),
            "Same group first on control flights, same mix": float(sum(target[t] * share[t] for t in target.index))}


def first_pairs(U):
    """Most frequent (first channel, later channel) pairs of each dataset, with the control count."""
    rows = []
    for (ds, kind), g in U.groupby(["Dataset", "Kind"]):
        for inc, h in g.groupby("Incident"):
            h = h.dropna(subset=["Lag from first channel (s)"])
            tol = float(h["Tolerance (s)"].iloc[0]) if len(h) else 0.0
            if len(h) < 2 or h["Lag from first channel (s)"].max() <= tol:
                continue
            col = "Group" if ds == "RflyMAD" else "Channel"
            h = h.sort_values("Lag from first channel (s)").drop_duplicates(col)
            root = h.iloc[0]
            for _, q in h.iloc[1:].iterrows():
                if q["Lag from first channel (s)"] > tol:
                    rows.append({"Dataset": ds, "Kind": kind, "First": root[col], "Later": q[col],
                                 "Lag (s)": q["Lag from first channel (s)"]})
    P = pd.DataFrame(rows)
    ev = P[P["Kind"] == "event"].groupby(["Dataset", "First", "Later"])["Lag (s)"] \
        .agg(Incidents="size", Median_lag="median").reset_index()
    ct = P[P["Kind"] == "control"].groupby(["Dataset", "First", "Later"]).size().rename("Control intervals")
    ev = ev.join(ct, on=["Dataset", "First", "Later"])
    ev = ev.sort_values(["Dataset", "Incidents"], ascending=[True, False]).groupby("Dataset").head(5)
    return ev.rename(columns={"Median_lag": "Median lag (s)"})


def md(df, path, title, note):
    """Write a table as a Markdown file with a title and a note."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# {title}\n\n{note}\n\n")
        f.write("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n")
        for _, r in df.iterrows():
            cells = []
            for v in r:
                if isinstance(v, float):
                    cells.append("" if np.isnan(v) else (f"{v:.3g}" if abs(v) < 10 else f"{v:.0f}"))
                else:
                    cells.append(str(v))
            f.write("| " + " | ".join(cells) + " |\n")


def figure(U):
    """Lag of the later channels: labeled datasets on the left, signal-based with controls on the right."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    pal = ["#2a6fdb", "#d1495b", "#3a9d5d", "#8a5cd1", "#e08a1e"]
    left = ["ESA mission 1", "ESA mission 2", "NASA SMAP", "NASA MSL"]
    right = ["CATS", "RflyMAD", "ALFA"]
    for ax, names in ((axs[0], left), (axs[1], right)):
        for c, ds in zip(pal, names):
            for kind, ls in (("event", "-"), ("control", "--")):
                g = U[(U["Dataset"] == ds) & (U["Kind"] == kind)]
                x = g.loc[g["Lag from first channel (s)"] > g["Tolerance (s)"], "Lag from first channel (s)"]
                x = np.sort(x.dropna().to_numpy())
                if len(x) < 3:
                    continue
                lab = ds + (" (control)" if kind == "control" else "")
                ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=c, ls=ls, lw=1.6,
                        label=f"{lab}, n = {len(x)}")
        ax.set_xscale("log")
        ax.set_xlabel("delay of a later channel after the first (s)")
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    axs[0].set_title("Onsets from labels", fontsize=10)
    axs[1].set_title("Onsets from the signal, with fault-free control", fontsize=10)
    axs[0].set_ylabel("cumulative share")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, FIG_NAME), dpi=200)
    plt.close(fig)


def main():
    """Build the unified propagation tables of every dataset."""
    os.makedirs(OUT, exist_ok=True)
    D, dt = detector_rows()
    print("ALFA step (s):", dt["ALFA"], flush=True)
    U = pd.concat([esa_rows(), nasa_rows(), D, rfly_rows()], ignore_index=True)
    U.to_csv(os.path.join(OUT, "propagation_channels.csv"), index=False, lineterminator="\n")
    S = summary(U)
    S.to_csv(os.path.join(OUT, "propagation_summary.csv"), index=False, lineterminator="\n")
    md(S, os.path.join(OUT, "propagation_summary.md"), "Multichannel propagation: one table for all datasets",
       "Staggered: the last channel starts more than the tolerance after the first (labels: any delay; signal: "
       "k samples of the detector). Lag of later channels: per incident the median delay of the channels that "
       "start after the first, then the median over incidents. NASA: one sample taken as 60 s. Control: the same "
       "detector on fault-free intervals, where every onset is false.")
    R, both, cra = cats_root_affected(U)
    both.to_csv(os.path.join(OUT, "cats_root_affected_delays.csv"), index=False, lineterminator="\n")
    P = first_pairs(U)
    P.to_csv(os.path.join(OUT, "propagation_first_pairs.csv"), index=False, lineterminator="\n")
    md(P, os.path.join(OUT, "propagation_first_pairs.md"), "Most frequent first channel and later channel",
       "Per dataset the five pairs (first channel of the incident, later channel) seen in most incidents. "
       "RflyMAD by signal group. Control intervals: the same pair from the detector on fault-free data.")
    pd.Series(cra).to_csv(os.path.join(OUT, "cats_root_affected_summary.csv"), header=["Value"],
                          lineterminator="\n")
    rc = rfly_root_chance(U)
    pd.Series(rc).to_csv(os.path.join(OUT, "rfly_root_first_summary.csv"), header=["Value"], lineterminator="\n")
    print(pd.Series(rc).to_string())
    figure(U)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(S.to_string())
    print(pd.Series(cra).to_string())
    print(P.to_string())


if __name__ == "__main__":
    main()
