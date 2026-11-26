"""Overview figures of all datasets: nominal against anomalous data, anomalies by type, and one summary.

Every number is read from the tables already written by the ESA/NASA analysis (dataset_analysis) and by
the classification of the other datasets (this folder). Nothing is recomputed from the raw data, except the
NASA point/contextual split per spacecraft, read from the relabel event list.

Outputs (figures folder):
    fig_overview_nominal_vs_anomalous.png   one panel per dataset
    fig_overview_types.png                  one panel per dataset
    fig_overview_all.png                    anomalous share, events and shape classes of all datasets
    overview_per_dataset/fig_<dataset>.png  both panels of one dataset
Table: overview_datasets (one row per dataset, the numbers behind the figures).
"""
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from new_common import CLASS_COLORS, FIGURES, TABLES, write_table

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(os.path.dirname(HERE), "dataset_analysis", "tables")
RELABEL = os.path.join(os.path.dirname(HERE), "relabel", "Dataset_SMAP_MSL_relabel", "events.csv")
NASA_LABELS = os.path.join(os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets"), r"Scripts\labeled_anomalies.csv")
PER = os.path.join(FIGURES, "overview_per_dataset")
os.makedirs(PER, exist_ok=True)

NOMINAL = "#b8b8b8"
ANOMALOUS = "#b8402f"
OTHER = "#e3a08f"
INK = "#333333"
CLASSES = ["Bias", "Drifting", "Erratic_Behavior", "Spikes", "Stuck", "Data_Loss", "Unclassified"]
ORDER = ["ESA mission 1", "ESA mission 2", "ESA mission 3", "SMAP", "MSL", "CATS", "ALFA", "RflyMAD",
         "ORNL CAN", "SynCAN", "LiU-ICE", "MetroPT-3", "Marine Engine Fault", "Tennessee Eastman", "3W",
         "voraus-AD"]
SECTOR = {"ESA mission 1": "space", "ESA mission 2": "space", "ESA mission 3": "space", "SMAP": "space",
          "MSL": "space", "CATS": "simulated aerospace-like", "ALFA": "aviation", "RflyMAD": "aviation",
          "ORNL CAN": "automotive", "SynCAN": "automotive", "LiU-ICE": "automotive", "MetroPT-3": "railway",
          "Marine Engine Fault": "maritime", "Tennessee Eastman": "chemical process", "3W": "oil and gas",
          "voraus-AD": "industrial robot"}


def t(name, old=False):
    """Read a table of the current or of the earlier table folder."""
    return pd.read_csv(os.path.join(OLD if old else TABLES, name + ".csv"))


def counts():
    """Nominal and anomalous amounts per dataset in the dataset's own unit, plus records and events."""
    rows = {}
    esa = t("esa_missions_totals", old=True).set_index("Mission")
    cat = t("esa_events_by_category", old=True)
    for m in (1, 2, 3):
        r = esa.loc[m]
        ar, anyl = r["Labeled: Anomaly or Rare Event"], r["Labeled: Any label"]
        rows[f"ESA mission {m}"] = dict(unit="channel-samples", total=r["Samples"], anomalous=ar,
                                        other=anyl - ar, events=int(cat.loc[cat["Mission"] == m, "Events"].sum()),
                                        records="")
    nasa = t("nasa_totals", old=True).set_index("Spacecraft")
    for sc in ("SMAP", "MSL"):
        r = nasa.loc[sc]
        rows[sc] = dict(unit="samples (one channel each)", total=r["Total samples"], anomalous=r["Labeled points"],
                        other=0, events=int(r["Events"]), records=f"{int(r['Channels'])} channels")

    def simple(name, table, total, labeled, events, records, unit="timestamps"):
        """Add the totals of a dataset read from a one-row table."""
        r = t(table).iloc[0]
        rows[name] = dict(unit=unit, total=r[total], anomalous=r[labeled], other=0, events=int(r[events]),
                          records=records(r) if callable(records) else records)

    simple("CATS", "cats_totals", "Timestamps", "Labeled timestamps", "Events", "one continuous run")
    simple("ALFA", "alfa_totals", "Timestamps (navigation)", "Labeled timestamps", "Flights with failure",
           lambda r: f"{int(r['Flights'])} flights, {int(r['Flights'] - r['Flights with failure'])} without failure")
    simple("MetroPT-3", "metropt_totals", "Timestamps", "Labeled timestamps", "Events", "one continuous run")
    simple("Marine Engine Fault", "marine_totals", "Timestamps", "Labeled timestamps", "Events",
           lambda r: f"{int(r['Files'])} runs")
    simple("LiU-ICE", "liu_totals", "Timestamps", "Labeled timestamps", "Events",
           lambda r: f"{int(r['Runs'])} runs, {int(r['Runs'] - r['Runs with a fault'])} without fault")
    simple("Tennessee Eastman", "tep_totals", "Timestamps", "Labeled timestamps", "Events",
           lambda r: f"{int(r['Runs used'])} runs, {int(r['Runs used'] - r['Runs with a fault'])} without fault")
    simple("3W", "w3_totals", "Timestamps (event instances)", "Labeled timestamps", "Events",
           lambda r: f"{int(r['Instances'])} faulty instances (+{int(r['Normal instances available'])} normal, not counted)")
    simple("voraus-AD", "voraus_totals", "Timestamps", "Labeled timestamps", "Anomalous episodes",
           lambda r: f"{int(r['Episodes'])} episodes, {int(r['Episodes'] - r['Anomalous episodes'])} normal")
    simple("RflyMAD", "rfly_totals", "Flight time_s", "Fault time_s", "Events",
           lambda r: f"{int(r['Flights'])} flights, {int(r['Flights'] - r['Flights with a fault'])} without fault",
           unit="seconds of flight")
    o = t("ornl_totals")
    rows["ORNL CAN"] = dict(unit="timestamps", total=o["Timestamps"].sum(), anomalous=o["Labeled timestamps"].sum(),
                            other=0, events=int(o["Fault intervals"].sum()), records=f"{len(o)} captures")
    s = t("syncan_attacks")
    rows["SynCAN"] = dict(unit="CAN messages", total=s["Messages"].sum(),
                          anomalous=float((s["Messages"] * s["Labeled share"]).sum()), other=0,
                          events=int(s["Attacks"].sum()), records=f"{len(s)} attack files (normal files not counted)")
    df = pd.DataFrame.from_dict(rows, orient="index").loc[ORDER]
    df["nominal"] = df["total"] - df["anomalous"] - df["other"]
    df["anomalous share"] = df["anomalous"] / df["total"]
    df["other share"] = df["other"] / df["total"]
    return df


def types():
    """Labeled events per type as the dataset itself names them."""
    T = {}
    cat = t("esa_events_by_category", old=True)
    for m in (1, 2, 3):
        g = cat[cat["Mission"] == m]
        T[f"ESA mission {m}"] = ("events", dict(zip(g["Category"], g["Events"])))
    ev = pd.read_csv(RELABEL)
    sc = pd.read_csv(NASA_LABELS).drop_duplicates("chan_id").set_index("chan_id")["spacecraft"]
    ev["Spacecraft"] = ev["Channel"].map(sc)
    for s in ("SMAP", "MSL"):
        k = ev[ev["Spacecraft"] == s]["NasaKind"].value_counts()
        T[s] = ("events", {"point": int(k.get("point", 0)), "contextual": int(k.get("contextual", 0))})
    c = t("cats_categories")
    T["CATS"] = ("events", {f"category {int(a)}": int(b) for a, b in zip(c["Category"], c["Events"])})
    a = t("alfa_flights")
    a = a[~a["Failure"].isin(["no", "no ground truth"])]
    T["ALFA"] = ("flights", a["Failure"].value_counts().to_dict())
    r = t("rfly_flights")
    r = r[r["Target"] != "fault-free"]
    T["RflyMAD"] = ("flights", dict(zip(r["Target"], r["Flights"].astype(int))))
    o = t("ornl_totals")
    T["ORNL CAN"] = ("fault intervals", dict(zip(o["Fault"], o["Fault intervals"])))
    s = t("syncan_attacks")
    T["SynCAN"] = ("attacks", dict(zip(s["Attack"], s["Attacks"])))
    li = t("liu_runs")
    li = li[li["Fault"] != "none"]
    T["LiU-ICE"] = ("runs", li["Fault"].value_counts().to_dict())
    me = t("metropt_events")
    T["MetroPT-3"] = ("events", me["EventType"].value_counts().to_dict())
    ma = t("marine_runs")
    T["Marine Engine Fault"] = ("runs", ma["Fault"].value_counts().to_dict())
    te = t("tep_class_by_fault")
    runs = int(t("tep_totals").iloc[0]["Runs with a fault"]) // len(te)
    T["Tennessee Eastman"] = ("runs", (te["Fault type"].value_counts() * runs).to_dict())
    w = t("w3_instances_by_label")
    T["3W"] = ("instances", dict(zip(w["Event"], w["Instances"])))
    v = t("voraus_episodes")
    v = v[v["anomaly"] == 1]
    T["voraus-AD"] = ("episodes", {f"category {int(a)}": int(b) for a, b in zip(v["category"], v["Episodes"])})
    return T


def shape_classes():
    """Corrected-rule class counts and fault-free control share with a class, per dataset."""
    C, ctrl = {}, {}
    ev = pd.read_csv(RELABEL)
    sc = pd.read_csv(NASA_LABELS).drop_duplicates("chan_id").set_index("chan_id")["spacecraft"]
    ev["Spacecraft"] = ev["Channel"].map(sc)
    for s in ("SMAP", "MSL"):
        C[s] = ev[ev["Spacecraft"] == s]["Class"].value_counts().to_dict()
    n = t("new_classes_original_vs_corrected")
    for d in ("CATS", "MetroPT-3", "Marine Engine Fault", "ALFA"):
        g = n[n["Dataset"] == d]
        C[d] = dict(zip(g["Class"], g["Corrected rule"]))
    b = t("batch2_classes_original_vs_corrected")
    names = {"ORNL CAN": "ORNL CAN", "LiU-ICE": "LiU-ICE", "SynCAN": "SynCAN", "Tennessee Eastman": "Tennessee Eastman",
             "3W": "3W", "voraus-AD": "voraus-AD"}
    for d, k in names.items():
        g = b[b["Dataset"] == k]
        C[d] = dict(zip(g["Class"], g["Corrected rule"]))
        ctrl[d] = 1 - g["Control, corrected rule"][g["Class"] == "Unclassified"].sum() / g["Control, corrected rule"].sum()
    r = t("rfly_classes_original_vs_corrected")
    C["RflyMAD"] = dict(zip(r["Class"], r["Corrected rule"]))
    ctrl["RflyMAD"] = 1 - r.loc[r["Class"] == "Unclassified", "Control, corrected rule"].sum() / r[
        "Control, corrected rule"].sum()
    cn = t("new_control_nominal")
    for d, ch in (("CATS", "root-cause channel"), ("MetroPT-3", None), ("Marine Engine Fault", None), ("ALFA", None)):
        g = cn[cn["Dataset"] == d]
        if ch:
            g = g[g["Channels"] == ch]
        ctrl[d] = float(g["Control share with a class"].iloc[0])
    out = pd.DataFrame(C).T.reindex(columns=CLASSES).fillna(0)
    return out, pd.Series(ctrl)


def style(ax):
    """Light axis style shared by the panels."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#888888")
    ax.tick_params(colors=INK, labelsize=7, length=2)
    ax.xaxis.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def fmt(v):
    """Compact text of a large number."""
    v = float(v)
    if v >= 1e6:
        return f"{v / 1e6:.1f} M"
    if v >= 1e4:
        return f"{v / 1e3:.0f} k"
    return f"{v:,.0f}"


def pct(x):
    """Percentage text with a precision that depends on the size."""
    if x == 0:
        return "0%"
    if x < 0.0001:
        return "<0.01%"
    return f"{x:.2%}" if x < 0.001 else f"{x:.1%}"


def tick(v):
    """Axis tick text of a large number."""
    v = float(v)
    if v >= 1e6:
        return f"{round(v / 1e6, 1):g} M"
    if v >= 1e4:
        return f"{round(v / 1e3, 1):g} k"
    return f"{v:,.0f}"


def panel_nominal(ax, name, r):
    """Panel of nominal against anomalous data of one dataset."""
    labels, vals, cols = ["nominal", "anomalous"], [r["nominal"], r["anomalous"]], [NOMINAL, ANOMALOUS]
    if r["other"] > 0:
        labels[1] = "anomaly or rare event"
        labels.append("other labels")
        vals.append(r["other"])
        cols.append(OTHER)
    y = np.arange(len(vals))
    ax.barh(y, vals, color=cols, height=0.6, edgecolor="white", linewidth=1)
    top = max(vals)
    for yi, v in zip(y, vals):
        ax.text(v + top * 0.02, yi, f"{fmt(v)} ({pct(v / r['total'])})", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y, labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, top * 1.55)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: tick(v) if v else "0"))
    ax.set_xlabel(r["unit"], fontsize=7, color=INK)
    sub = f"{r['events']} labeled events" + (f"; {r['records']}" if r["records"] else "")
    ax.set_title(name + "\n" + "\n".join(textwrap.wrap(sub, 44)), fontsize=7.5, color=INK, loc="left")
    style(ax)


def panel_types(ax, name, unit, d, maxn=12):
    """Panel of the anomaly counts by type of one dataset."""
    items = sorted(d.items(), key=lambda kv: -kv[1])
    if len(items) > maxn:
        rest = sum(v for _, v in items[maxn - 1:])
        items = items[:maxn - 1] + [(f"{len(d) - maxn + 1} other types", rest)]
    labs = [k if len(k) < 30 else k[:28] + "." for k, _ in items]
    vals = [v for _, v in items]
    y = np.arange(len(vals))
    ax.barh(y, vals, color=ANOMALOUS, height=0.6, edgecolor="white", linewidth=1)
    for yi, v in zip(y, vals):
        ax.text(v + max(vals) * 0.02, yi, f"{int(v)}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y, labs, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.2)
    ax.set_xlabel(unit, fontsize=7, color=INK)
    ax.set_title(f"{name}\n{sum(d.values())} {unit} by type", fontsize=7.5, color=INK, loc="left")
    style(ax)


def grid(fn, title, path):
    """Grid of one panel kind over all datasets."""
    fig, axes = plt.subplots(4, 4, figsize=(15, 13.5))
    for ax, name in zip(axes.ravel(), ORDER):
        fn(ax, name)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.98), h_pad=1.6, w_pad=1.2)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def summary_figure(df, cls, ctrl, path):
    """Summary figure of counts, classes and control over all datasets."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1.5]})
    y = np.arange(len(ORDER))
    # Anomalous share of the data.
    ax = axes[0]
    a, o = df["anomalous share"].to_numpy(), df["other share"].to_numpy()
    ax.barh(y, a, color=ANOMALOUS, height=0.65, edgecolor="white", linewidth=1, label="anomaly / fault")
    ax.barh(y, o, left=a, color=OTHER, height=0.65, edgecolor="white", linewidth=1,
            label="other labels (ESA: gaps, invalid data)")
    for yi, (ai, oi) in enumerate(zip(a, o)):
        txt = pct(ai)
        if oi > 0:
            txt += f" + {pct(oi)}"
        ax.text(ai + oi + 0.015, yi, txt, va="center", fontsize=6.5, color=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the data labeled anomalous", fontsize=8, color=INK)
    ax.set_title("Anomalous share", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    # Labeled events.
    ax = axes[1]
    ev = df["events"].to_numpy(dtype=float)
    ax.barh(y, ev, color=ANOMALOUS, height=0.65, edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    for yi, v in enumerate(ev):
        ax.text(v * 1.12, yi, f"{int(v)}", va="center", fontsize=6.5, color=INK)
    ax.set_xlim(1, 4000)
    ax.set_xlabel("labeled events, flights, runs or episodes (log scale)", fontsize=8, color=INK)
    ax.set_title("Labeled anomalies", fontsize=9, color=INK, loc="left")
    # Shape classes under the corrected rule.
    ax = axes[2]
    left = np.zeros(len(ORDER))
    share = cls.div(cls.sum(axis=1), axis=0).reindex(ORDER)
    for c in CLASSES:
        v = share[c].fillna(0).to_numpy()
        ax.barh(y, v, left=left, color="#cfcfcf" if c == "Unclassified" else CLASS_COLORS[c], height=0.65, edgecolor="white", linewidth=1,
                label=c.replace("_", " "))
        left += v
    for yi, d in enumerate(ORDER):
        if d.startswith("ESA"):
            ax.text(0.01, yi, "not classified with the shape rules", va="center", fontsize=6.5, color="#777777")
        elif d in ctrl:
            ax.plot([ctrl[d]] * 2, [yi - 0.42, yi + 0.42], color="black", lw=1.6)
    ax.plot([], [], color="black", lw=1.6, label="fault-free control: share with a class")
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of classified channel-events (SMAP, MSL: events)", fontsize=8, color=INK)
    ax.set_title("Shape class under the corrected rule", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=6.5, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    for ax in axes:
        style(ax)
    axes[0].set_yticks(y, [f"{d} ({SECTOR[d]})" for d in ORDER], fontsize=7.5)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    """Draw every overview figure."""
    df = counts()
    T = types()
    cls, ctrl = shape_classes()
    grid(lambda ax, n: panel_nominal(ax, n, df.loc[n]), "Nominal and anomalous data per dataset",
         os.path.join(FIGURES, "fig_overview_nominal_vs_anomalous.png"))
    grid(lambda ax, n: panel_types(ax, n, *T[n]), "Labeled anomalies per dataset, by the type the dataset gives",
         os.path.join(FIGURES, "fig_overview_types.png"))
    summary_figure(df, cls, ctrl, os.path.join(FIGURES, "fig_overview_all.png"))
    for n in ORDER:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        panel_nominal(axes[0], n, df.loc[n])
        panel_types(axes[1], n, *T[n], maxn=15)
        fig.tight_layout()
        slug = n.lower().replace(" ", "_").replace("-", "")
        fig.savefig(os.path.join(PER, f"fig_{slug}.png"), dpi=200)
        plt.close(fig)
    tab = df[["unit", "total", "nominal", "anomalous", "other", "anomalous share", "other share", "events", "records"]]
    tab = tab.copy()
    tab.insert(0, "Sector", [SECTOR[d] for d in tab.index])
    share = cls.div(cls.sum(axis=1), axis=0)
    tab["Share with a shape class"] = [1 - share.loc[d, "Unclassified"] if d in share.index else np.nan for d in tab.index]
    tab["Control: share with a class"] = [ctrl.get(d, np.nan) for d in tab.index]
    tab["Types"] = [len(T[d][1]) for d in tab.index]
    tab = tab.rename(columns={"unit": "Unit", "total": "Total", "nominal": "Nominal", "anomalous": "Anomalous",
                              "other": "Other labels", "anomalous share": "Anomalous share",
                              "other share": "Other labels share", "events": "Labeled events",
                              "records": "Records"})
    write_table(tab.reset_index(names="Dataset"), "overview_datasets", "All datasets: nominal and anomalous data",
                "Units differ by dataset (column Unit). ESA other labels: communication gaps and invalid segments. "
                "Labeled events: events, faulty flights, runs, attacks or episodes as the dataset defines them. "
                "Shape class: corrected rule; control: fault-free data of the same length.")
    print(tab.to_string())


if __name__ == "__main__":
    main()
