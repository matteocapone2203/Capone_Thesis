"""Peak size of the Spikes in RflyMAD and LiU-ICE, labeled faults against fault-free control.

Same measure as noise_examples.py: largest distance from the reference median inside the interval,
in reference scale units of the corrected rule, with the same intervals kept out of the reference as
in the classification scripts (rfly_classify.py, liu_classify.py). Real Spikes above the 95th
percentile of the control Spikes of the same channel group are the ones the control does not explain.

Channel groups follow the control comparison of each dataset:
- RflyMAD, per fault target: the signals of the faulty part (control: the same signal group in the
  fault-free flights) and the signals of the other parts (control: those signal groups).
- LiU-ICE: the faulty sensor and the other engine signals (control: the same role).
The Spikes share table is also written again with the RflyMAD rows named by fault target.
"""
import os
import sys
import zipfile
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from new_common import CACHE, CLASS_COLORS, FIGURES, TABLES, contiguous, write_table  # noqa: E402
from noise_examples import peak  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WORKERS = 4
PART = {"motor": "motor", "accelerometer": "accelerometer", "gyroscope": "gyroscope", "barometer": "barometer",
        "magnetometer": "magnetometer", "GPS": "GPS"}


def rfly_flight(job):
    """Peaks of the Spikes rows of one flight."""
    from rfly_classify import CHANNELS, ROOT, read_topic
    zname, prefix, rows = job
    need = set(rows["Channel"])
    topics = {}
    for topic, col, name, _ in CHANNELS:
        if name in need:
            topics.setdefault(topic, []).append(col)
    with zipfile.ZipFile(os.path.join(ROOT, zname)) as z:
        data = {tp: read_topic(z, prefix, tp, cols) for tp, cols in topics.items()}
    col_of = {name: (topic, col) for topic, col, name, _ in CHANNELS}
    out = []
    for r in rows.itertuples():
        topic, col = col_of[r.Channel]
        x, _ = contiguous(data[topic][col].to_numpy())
        pk, c = peak(x, [(int(r.Start), int(r.End))], 0)
        out.append({"Kind": r.Kind, "Target": r.Target, "Group": r.Group, "Role": r.Role, "Channel": r.Channel,
                    "Event": r.Event, "Start": int(r.Start), "End": int(r.End), "Peak": pk})
    return out


def rfly_peaks():
    """Peak sizes of the RflyMAD faults and controls."""
    idx = pd.read_csv(os.path.join(CACHE, "rfly_index.csv"))
    ev = pd.read_csv(os.path.join(CACHE, "rfly_events.csv")).assign(Kind="real")
    cc = pd.read_csv(os.path.join(CACHE, "rfly_control.csv")).assign(Kind="control")
    sp = pd.concat([ev, cc], ignore_index=True)
    sp = sp[sp["Class"] == "Spikes"].merge(idx[["Flight", "Folder", "Zip", "LogPrefix"]], left_on=["Event", "Folder"],
                                           right_on=["Flight", "Folder"], how="left")
    assert sp["Zip"].notna().all()
    jobs = [(z, p, g) for (z, p), g in sp.groupby(["Zip", "LogPrefix"])]
    with Pool(WORKERS) as pool:
        P = pd.DataFrame([q for rr in pool.map(rfly_flight, jobs, chunksize=4) for q in rr])
    rows = []
    for tg in sorted(ev["Target"].unique()):
        real = P[(P["Kind"] == "real") & (P["Target"] == tg)]
        ctrl = P[P["Kind"] == "control"]
        rows.append(("RflyMAD", f"fault on the {tg}, {tg} signals", real[real["Role"] == "target"]["Peak"],
                     ctrl[ctrl["Group"] == tg]["Peak"]))
        rows.append(("RflyMAD", f"fault on the {tg}, signals of the other parts", real[real["Role"] == "other"]["Peak"],
                     ctrl[ctrl["Group"] != tg]["Peak"]))
    return P.assign(Dataset="RflyMAD"), rows


def liu_peaks():
    """Peak sizes of the LiU-ICE faults and controls."""
    from liu_classify import ROOT, WLTP_GUARD, read
    ev = pd.read_csv(os.path.join(CACHE, "liu_events.csv")).assign(Kind="real")
    cc = pd.read_csv(os.path.join(CACHE, "liu_control.csv")).assign(Kind="control")
    sp = pd.concat([ev, cc], ignore_index=True)
    sp = sp[sp["Class"] == "Spikes"]
    out = []
    for name, g in sp.groupby("Event"):
        t, X = read(os.path.join(ROOT, name + ".csv"))
        for r in g.itertuples():
            x = X[r.Channel].to_numpy(dtype=float)
            s, e = int(r.Start), int(r.End)
            if r.Kind == "real":
                gd = int(np.searchsorted(t, WLTP_GUARD)) if r.Cycle == "WLTP" else s
                rng, k = ([(s, e)], 0) if gd == s else ([(gd, s - 1), (s, e)], 1)
            elif r.Part == "before the fault":
                x, rng, k = x[:e + 1], [(s, e)], 0
            else:
                rng, k = [(s, e)], 0
            pk, _ = peak(x, rng, k)
            out.append({"Kind": r.Kind, "Role": r.Role, "Channel": r.Channel, "Event": name, "Start": s, "End": e,
                        "Peak": pk})
    P = pd.DataFrame(out)
    rows = []
    for role, label in (("faulty sensor", "faulty sensor"), ("other", "other engine signals")):
        rows.append(("LiU-ICE", label, P[(P["Kind"] == "real") & (P["Role"] == role)]["Peak"],
                     P[(P["Kind"] == "control") & (P["Role"] == role)]["Peak"]))
    return P.assign(Dataset="LiU-ICE"), rows


def table(rows):
    """Table of the peak sizes of real faults against the control quantiles."""
    out = []
    for ds, grp, r, c in rows:
        q95 = float(np.quantile(c, 0.95)) if len(c) else np.nan
        out.append({"Dataset": ds, "Channels": grp, "Real Spikes": len(r), "Control Spikes": len(c),
                    "Median peak, real": float(r.median()) if len(r) else np.nan,
                    "Median peak, control": float(c.median()) if len(c) else np.nan,
                    "Control 95th percentile": q95,
                    "Real Spikes above it": int((r > q95).sum()) if len(c) else 0,
                    "Share of real Spikes above it": float((r > q95).mean()) if len(r) and len(c) else np.nan})
    return pd.DataFrame(out)


def spikes_share_rfly():
    """Spikes share against control for RflyMAD, rows named by fault target."""
    t = pd.read_csv(os.path.join(TABLES, "rfly_label_vs_control.csv"))
    out = []
    for _, r in t.iterrows():
        unit = f"fault on the {r['Label']}, {r['Label']} signals" if r["Channels"] == "target" else \
            f"fault on the {r['Label']}, signals of the other parts"
        n, p, nc, pc = r["Real channel-events"], r["Real Spikes"], r["Control channel-events"], r["Control Spikes"]
        se = np.sqrt(p * (1 - p) / n + pc * (1 - pc) / nc)
        out.append({"Dataset": "RflyMAD", "Channels": unit, "Real channel-events": int(n), "Real Spikes share": p,
                    "Real Spikes": int(round(p * n)), "Control channel-events": int(nc), "Control Spikes share": pc,
                    "Above control": bool(p - pc > 2 * se),
                    "Expected false share of real Spikes": min(pc / p, 1.0) if p > 0 else np.nan})
    return pd.DataFrame(out)


def figure(rows, T):
    """Figure of the peak sizes of real faults against the control."""
    keep = [x for x in rows if len(x[2]) >= 5 and len(x[3]) >= 5]
    n = len(keep)
    cols = 4
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(12, 2.6 * int(np.ceil(n / cols))))
    axes = np.atleast_2d(axes)
    for ax, (ds, grp, r, c) in zip(axes.ravel(), keep):
        lr, lc = np.log10(r), np.log10(c)
        bins = np.linspace(min(lr.min(), lc.min()), max(lr.max(), lc.max()), 25)
        ax.hist(lc, bins=bins, color="#7f7f7f", alpha=0.6, label=f"fault-free ({len(c)})")
        ax.hist(lr, bins=bins, color=CLASS_COLORS["Spikes"], alpha=0.6, label=f"labeled fault ({len(r)})")
        ax.axvline(np.log10(np.quantile(c, 0.95)), color="black", lw=0.8, ls="--")
        ax.set_title(f"{ds}\n{grp}", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=5)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("log10 peak, reference scale units", fontsize=6)
    fig.suptitle("Spikes: peak size on labeled faults and on fault-free intervals "
                 "(dashed: 95th percentile of the fault-free Spikes)", fontsize=9)
    fig.tight_layout()
    p = os.path.join(FIGURES, "fig_noise_spikes_peak_rfly_liu.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def rows_from_cache():
    """Comparison rows rebuilt from the cached peaks, for the figure alone."""
    P = pd.read_csv(os.path.join(CACHE, "noise_peaks_rfly_liu.csv"))
    L, R = P[P["Dataset"] == "LiU-ICE"], P[P["Dataset"] == "RflyMAD"]
    rows = [("LiU-ICE", lab, L[(L["Kind"] == "real") & (L["Role"] == role)]["Peak"],
             L[(L["Kind"] == "control") & (L["Role"] == role)]["Peak"])
            for role, lab in (("faulty sensor", "faulty sensor"), ("other", "other engine signals"))]
    real, ctrl = R[R["Kind"] == "real"], R[R["Kind"] == "control"]
    for tg in sorted(real["Target"].unique()):
        r = real[real["Target"] == tg]
        rows.append(("RflyMAD", f"fault on the {tg}, {tg} signals", r[r["Role"] == "target"]["Peak"],
                     ctrl[ctrl["Group"] == tg]["Peak"]))
        rows.append(("RflyMAD", f"fault on the {tg}, signals of the other parts", r[r["Role"] == "other"]["Peak"],
                     ctrl[ctrl["Group"] != tg]["Peak"]))
    return rows


def main():
    """Compute the peak tables, or draw only the figure from the cache."""
    if "--figure" in sys.argv:
        print(figure(rows_from_cache(), None))
        return
    S = spikes_share_rfly()
    write_table(S, "noise_spikes_vs_control_rfly_named", "RflyMAD Spikes against control, rows named by fault target",
                "Same numbers as the RflyMAD rows of noise_spikes_vs_control; there the rows of the signals of the "
                "other parts are named after the fault target as if it were the signal group.")
    Pl, rl = liu_peaks()
    Pr, rr = rfly_peaks()
    pd.concat([Pr, Pl], ignore_index=True).to_csv(os.path.join(CACHE, "noise_peaks_rfly_liu.csv"), index=False,
                                                  lineterminator="\n")
    T = table(rl + rr)
    write_table(T, "noise_spikes_peak_rfly_liu", "Spikes in RflyMAD and LiU-ICE: peak size, labeled faults against "
                "fault-free control", "Peak: largest distance from the reference median inside the interval, divided "
                "by the reference scale of the corrected rule. About 5% of the real Spikes are expected above the "
                "control 95th percentile by chance.")
    print(figure(rl + rr, T))
    pd.set_option("display.width", 250)
    print(S.to_string())
    print(T.to_string())


if __name__ == "__main__":
    main()
