"""Classes at control level: examples, and the Spikes class in every new dataset.

1. Spikes against the fault-free control in every dataset and channel group, from the summary tables
   already written (new_control_nominal, batch2_control, rfly_label_vs_control). Expected false share:
   control share over real share, i.e. the part of the real Spikes that the control already produces.
2. Peak size of the Spikes: largest distance from the reference median, in reference scale units
   (the same median and scale used by the corrected rule), for real and control Spikes of CATS
   (root-cause channel), Marine and Tennessee Eastman. Real Spikes above the 95th percentile of the
   control Spikes are the ones that the control does not explain.
3. Figure: real events and fault-free intervals that receive the same class, one representative
   example each (the one with the median peak size), for the cases where the class is at control level.
"""
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.io as sio  # noqa: E402

from new_common import CACHE, CLASS_COLORS, FIGURES, TABLES, contiguous, write_table  # noqa: E402
from taxonomy_rules import classify_corrected  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def spikes_table():
    """Spikes share, real against control, for every dataset and channel group."""
    rows = []
    t = pd.read_csv(os.path.join(TABLES, "new_control_nominal.csv"))
    for _, r in t.iterrows():
        rows.append((r["Dataset"], r["Channels"], r["Real channel-events"], r["Real Spikes"] / r["Real channel-events"],
                     r["Control channel-events"], r["Control Spikes"] / r["Control channel-events"]))
    t = pd.read_csv(os.path.join(TABLES, "batch2_control.csv"))
    for _, r in t[t["Label"] == "all"].iterrows():
        rows.append((r["Dataset"], r["Channels"], r["Real channel-events"], r["Real Spikes"],
                     r["Control channel-events"], r["Control Spikes"]))
    t = pd.read_csv(os.path.join(TABLES, "rfly_label_vs_control.csv"))
    for _, r in t.iterrows():
        unit = f"{r['Label']} signals, fault on the {r['Label']}" if r["Channels"] == "target" else \
            f"{r['Label']} signals, fault on another part"
        rows.append(("RflyMAD", unit, r["Real channel-events"], r["Real Spikes"],
                     r["Control channel-events"], r["Control Spikes"]))
    out = []
    for ds, unit, n, p, nc, pc in rows:
        se = np.sqrt(p * (1 - p) / n + pc * (1 - pc) / nc)
        out.append({"Dataset": ds, "Channels": unit, "Real channel-events": int(n), "Real Spikes share": p,
                    "Real Spikes": int(round(p * n)), "Control channel-events": int(nc),
                    "Control Spikes share": pc, "Above control": bool(p - pc > 2 * se),
                    "Expected false share of real Spikes": min(pc / p, 1.0) if p > 0 else np.nan})
    return pd.DataFrame(out)


def peak(x, ranges, k):
    """Largest distance from the reference median inside interval k, in reference scale units."""
    c = classify_corrected(x, ranges, k)
    s, e = ranges[k]
    return float(np.max(np.abs(x[s:e + 1] - c["mu_ref"])) / c["scale"]), c


def cats_rows():
    """Peak rows of the CATS events and controls."""
    m = sio.loadmat(os.path.join(CACHE, "cats_data.mat"))
    names = [str(n[0]) if not isinstance(n, str) else n for n in m["numeric_names"].ravel()]
    X = pd.DataFrame(m["X"], columns=names)
    ev = pd.read_csv(os.path.join(CACHE, "cats_events.csv"))
    ct = pd.read_csv(os.path.join(CACHE, "cats_control.csv"))
    ranges = ev[["Event", "Start", "End"]].drop_duplicates().sort_values("Event")
    rlist = list(zip(ranges["Start"].astype(int), ranges["End"].astype(int)))
    kidx = {int(e): i for i, e in enumerate(ranges["Event"])}
    out = []
    for kind, df in (("real", ev), ("control", ct)):
        df = df[df["Class"] != "Unclassified"]
        for _, r in df.iterrows():
            x = X[r["Channel"]].to_numpy(dtype=float)
            if kind == "real":
                pk, c = peak(x, rlist, kidx[int(r["Event"])])
            else:
                pk, c = peak(x, [(int(r["Start"]), int(r["End"]))], 0)
            group = {"root cause": "root-cause channel", "affected": "affected channel"}.get(r["Role"], "other channels")
            out.append({"Dataset": "CATS", "Group": group, "Kind": kind, "Class": r["Class"], "Peak": pk,
                        "Channel": r["Channel"], "Start": int(r["Start"]), "End": int(r["End"]),
                        "RefLen": int(c["ref_len"]), "Mu": c["mu_ref"], "Scale": c["scale"], "Source": "cats"})
    return out, X


def tep_rows():
    """Peak rows of the Tennessee Eastman faults and controls."""
    f = np.load(os.path.join(CACHE, "tep_faulty_testing.npz"))
    g = np.load(os.path.join(CACHE, "tep_faultfree_testing.npz"))
    names = [str(n) for n in f["names"]]
    ev = pd.read_csv(os.path.join(CACHE, "tep_events.csv"))
    ct = pd.read_csv(os.path.join(CACHE, "tep_control.csv"))
    fi = {f"fault{int(a)}-run{int(b)}": i for i, (a, b) in enumerate(zip(f["fault"], f["run"]))}
    gi = {f"free-run{int(b)}": i for i, b in enumerate(g["run"])}
    out = []
    for kind, df, arr, idx in (("real", ev, f["X"], fi), ("control", ct, g["X"], gi)):
        df = df[df["Class"] == "Spikes"]
        for _, r in df.iterrows():
            x = arr[idx[r["Event"]]][:, names.index(r["Channel"])].astype(float)
            pk, c = peak(x, [(int(r["Start"]), int(r["End"]))], 0)
            out.append({"Dataset": "Tennessee Eastman", "Group": "process variables", "Kind": kind,
                        "Class": "Spikes", "Peak": pk, "Channel": r["Channel"], "Start": int(r["Start"]),
                        "End": int(r["End"]), "RefLen": int(c["ref_len"]), "Mu": c["mu_ref"], "Scale": c["scale"],
                        "Source": ("tep_f" if kind == "real" else "tep_g", idx[r["Event"]])})
    return out, (f["X"], g["X"], names)


def marine_rows():
    """Peak rows of the Marine faults and controls."""
    from marine_classify import ROOT, TIME, read
    ev = pd.read_csv(os.path.join(CACHE, "marine_events.csv"))
    ct = pd.read_csv(os.path.join(CACHE, "marine_control.csv"))
    ev, ct = ev[ev["Class"] == "Spikes"], ct[ct["Class"] == "Spikes"]
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "*", "*.csv"))):
        name = os.path.splitext(os.path.basename(f))[0]
        e1, c1 = ev[ev["Event"] == name], ct[ct["Event"] == name]
        if len(e1) == 0 and len(c1) == 0:
            continue
        d = read(f)
        st = pd.to_numeric(d["Anomaly State"], errors="coerce").fillna(0).to_numpy() > 0
        s = int(np.argmax(st))
        for kind, df in (("real", e1), ("control", c1)):
            for _, r in df.iterrows():
                v = pd.to_numeric(d[r["Channel"]], errors="coerce").to_numpy()
                x, _ = contiguous(v if kind == "real" else v[:s])
                pk, c = peak(x, [(int(r["Start"]), int(r["End"]))], 0)
                out.append({"Dataset": "Marine Engine Fault", "Group": "engine channels", "Kind": kind,
                            "Class": "Spikes", "Peak": pk, "Channel": r["Channel"], "Start": int(r["Start"]),
                            "End": int(r["End"]), "RefLen": int(c["ref_len"]), "Mu": c["mu_ref"],
                            "Scale": c["scale"], "Source": None})
    return out


def peak_table(P):
    """Peak size of the Spikes against the control per dataset and group."""
    rows = []
    for (ds, grp), g in P[P["Class"] == "Spikes"].groupby(["Dataset", "Group"]):
        r, c = g[g["Kind"] == "real"]["Peak"], g[g["Kind"] == "control"]["Peak"]
        if len(r) == 0 or len(c) == 0:
            continue
        q95 = float(np.quantile(c, 0.95))
        rows.append({"Dataset": ds, "Channels": grp, "Real Spikes": len(r), "Control Spikes": len(c),
                     "Median peak, real": float(r.median()), "Median peak, control": float(c.median()),
                     "Control 95th percentile": q95, "Real Spikes above it": int((r > q95).sum()),
                     "Share of real Spikes above it": float((r > q95).mean())})
    return pd.DataFrame(rows)


def panel(ax, x, s, e, ref_len, cls, title):
    """Panel of one example interval with its reference part."""
    lo = max(0, s - ref_len)
    hi = min(len(x), e + 1 + max(10, (e - s) // 5))
    t = np.arange(lo, hi) - s
    ax.plot(t, x[lo:hi], color="#555555", lw=0.7)
    ax.plot(np.arange(s, e + 1) - s, x[s:e + 1], color=CLASS_COLORS[cls], lw=0.8)
    ax.axvspan(0, e - s, color=CLASS_COLORS[cls], alpha=0.08, lw=0)
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=6)


def pick(df):
    """The example with the median peak size: representative, not the most striking."""
    df = df.sort_values("Peak").reset_index(drop=True)
    return df.iloc[len(df) // 2]


def figure(P, cats_X, tep):
    """Figure of examples of the classes found at control level."""
    fX, gX, names = tep
    cases = [("CATS", "other channels", "Bias", "CATS, channel not involved in the fault, Bias"),
             ("CATS", "other channels", "Drifting", "CATS, channel not involved in the fault, Drifting"),
             ("CATS", "other channels", "Spikes", "CATS, channel not involved in the fault, Spikes"),
             ("Tennessee Eastman", "process variables", "Spikes", "Tennessee Eastman, Spikes")]
    fig, axes = plt.subplots(len(cases), 2, figsize=(10, 2.6 * len(cases)))
    for i, (ds, grp, cls, label) in enumerate(cases):
        for j, kind in enumerate(["real", "control"]):
            g = P[(P["Dataset"] == ds) & (P["Group"] == grp) & (P["Class"] == cls) & (P["Kind"] == kind)]
            r = pick(g)
            if ds == "CATS":
                x = cats_X[r["Channel"]].to_numpy(dtype=float)
            else:
                arr = fX if r["Source"][0] == "tep_f" else gX
                x = arr[r["Source"][1]][:, names.index(r["Channel"])].astype(float)
            head = "labeled fault" if kind == "real" else "fault-free interval"
            panel(axes[i, j], x, r["Start"], r["End"], r["RefLen"], cls,
                  f"{label}\n{head}, {len(g)} with this class")
    for ax in axes[-1]:
        ax.set_xlabel("samples from the interval start", fontsize=7)
    fig.suptitle("Same class on labeled faults (left) and on fault-free intervals (right); "
                 "gray: reference before the interval", fontsize=9)
    fig.tight_layout()
    p = os.path.join(FIGURES, "fig_noise_examples.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def peak_figure(P):
    """Figure of the Spikes peak size against the control."""
    sets = [("CATS", "root-cause channel"), ("Marine Engine Fault", "engine channels"),
            ("Tennessee Eastman", "process variables")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, (ds, grp) in zip(axes, sets):
        g = P[(P["Dataset"] == ds) & (P["Group"] == grp) & (P["Class"] == "Spikes")]
        r, c = np.log10(g[g["Kind"] == "real"]["Peak"]), np.log10(g[g["Kind"] == "control"]["Peak"])
        bins = np.linspace(min(r.min(), c.min()), max(r.max(), c.max()), 25)
        ax.hist(c, bins=bins, color="#7f7f7f", alpha=0.6, label=f"fault-free ({len(c)})")
        ax.hist(r, bins=bins, color=CLASS_COLORS["Spikes"], alpha=0.6, label=f"labeled fault ({len(r)})")
        ax.axvline(np.quantile(c, 0.95), color="black", lw=0.8, ls="--")
        ax.set_title(f"{ds}, {grp}", fontsize=8)
        ax.set_xlabel("log10 peak, reference scale units", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6)
    fig.suptitle("Spikes: peak size on labeled faults and on fault-free intervals "
                 "(dashed: 95th percentile of the fault-free Spikes)", fontsize=9)
    fig.tight_layout()
    p = os.path.join(FIGURES, "fig_noise_spikes_peak.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main():
    """Write the Spikes tables and draw the figures."""
    S = spikes_table()
    write_table(S, "noise_spikes_vs_control", "Spikes class: labeled faults against fault-free control",
                "Above control: excess over two standard errors. Expected false share: control share over real "
                "share, the part of the real Spikes that fault-free intervals already produce.")
    cats, cats_X = cats_rows()
    tep, tep_data = tep_rows()
    P = pd.DataFrame(cats + tep + marine_rows())
    P.drop(columns=["Source"]).to_csv(os.path.join(CACHE, "noise_peaks.csv"), index=False, lineterminator="\n")
    T = peak_table(P)
    write_table(T, "noise_spikes_peak", "Spikes: peak size, labeled faults against fault-free control",
                "Peak: largest distance from the reference median inside the interval, divided by the reference "
                "scale of the corrected rule.")
    print(figure(P, cats_X, tep_data))
    print(peak_figure(P))
    pd.set_option("display.width", 250)
    print(S.to_string())
    print(T.to_string())


if __name__ == "__main__":
    main()
