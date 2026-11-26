"""
Common event table for the a priori timing study.

Every source is reduced to the same three tables:

- events.csv: one row per incident (system, onset, end, duration, touched
  components and groups, first components, category, timing kind);
- components.csv: one row per incident and touched component, with the lag of
  the component from the incident onset;
- systems.csv: one row per system (spacecraft, turbine, computer, site) with the
  observation window and the number of components and groups in the catalogue.

Timing kinds:
- natural: onsets come from operations and can be used for the "when" tests;
- selected: natural onsets inside segments that were chosen because they
  contain anomalies (NASA SMAP and MSL test sets);
- experiment: injected faults in separate runs; only the inside of incidents
  is used.

Usage: python -I events_common.py
Outputs are written to apriori_timing/events.
"""

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT = os.path.join(ROOT, "apriori_timing", "events")
EXT = os.environ.get("TESI_EXTERNAL_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets_Esterni")
DATASETS = os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets")
INC_DIR = os.path.join(ROOT, "timing_model", "incidents")
NASA_LABELS = os.path.join(DATASETS, "Scripts", "labeled_anomalies.csv")
NASA_STEP_S = 60.0

ESA_CATEGORIES = ("Anomaly", "Rare Event")
EPOCH = pd.Timestamp("1970-01-01")


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


def to_seconds(ts):
    """Seconds since the common epoch for a series of timestamps."""
    ts = pd.to_datetime(ts, utc=True).dt.tz_localize(None) if hasattr(ts, "dt") else ts
    return (ts - EPOCH).dt.total_seconds().to_numpy()


def finish_incidents(comp, source, sector, timing):
    """Build incident rows from component rows (columns: System, Incident,
    Component, Group, Subgroup, Onset, End, Category)."""
    rows = []
    for (system, inc), g in comp.groupby(["System", "Incident"], sort=False):
        onset = g["Onset"].min()
        end = g["End"].max() if g["End"].notna().any() else np.nan
        lag = g["Onset"] - onset
        first = g.loc[lag <= 0, "Component"]
        rows.append({
            "Source": source, "Sector": sector, "System": system, "Incident": inc,
            "Category": g["Category"].iloc[0], "Timing": timing,
            "Onset (s)": onset, "End (s)": end,
            "Duration (s)": end - onset if np.isfinite(end) else np.nan,
            "Components": ";".join(sorted(g["Component"].astype(str).unique())),
            "Groups": ";".join(sorted(g["Group"].astype(str).unique())),
            "Subgroups": ";".join(sorted(g["Subgroup"].astype(str).unique())),
            "First components": ";".join(sorted(first.astype(str).unique())),
            "N components": g["Component"].nunique(),
            "N groups": g["Group"].nunique(),
            "N subgroups": g["Subgroup"].nunique(),
        })
    ev = pd.DataFrame(rows)
    comp = comp.copy()
    comp["Lag (s)"] = comp["Onset"] - comp.groupby(["System", "Incident"])["Onset"].transform("min")
    comp["Source"] = source
    return ev, comp[["Source", "System", "Incident", "Component", "Group", "Subgroup", "Lag (s)"]]


def merge_overlaps(starts, ends, gap):
    """Incident index for intervals sorted by start: a new incident starts when
    the onset is more than `gap` after the latest end seen so far."""
    idx = np.zeros(len(starts), dtype=int)
    cur_end = -np.inf
    k = -1
    for i, (s, e) in enumerate(zip(starts, ends)):
        if s > cur_end + gap:
            k += 1
            cur_end = e
        else:
            cur_end = max(cur_end, e)
        idx[i] = k
    return idx


def esa():
    """ESA incidents, components and systems of missions 1, 2 and 3."""
    evs, comps, systems, cats = [], [], [], []
    tl = pd.read_csv(os.path.join(INC_DIR, "mission_timelines.csv"))
    for m in (1, 2, 3):
        ch = pd.read_csv(os.path.join(INC_DIR, f"incident_channels_M{m}.csv"))
        ch = ch[ch["Category"].isin(ESA_CATEGORIES)]
        system = f"ESA mission {m}"
        comp = pd.DataFrame({
            "System": system, "Incident": ch["ID"].values,
            "Component": ch["Channel"].values, "Group": ch["Subsystem"].values,
            "Subgroup": (ch["Subsystem"] + "/" + ch["Group"].astype(str)).values,
            "Onset": to_seconds(pd.to_datetime(ch["Onset"])),
            "End": to_seconds(pd.to_datetime(ch["End"])),
            "Category": ch["Category"].values,
        })
        ev, cp = finish_incidents(comp, "ESA", "spacecraft", "natural")
        evs.append(ev)
        comps.append(cp)
        r = tl[tl["Mission"] == m].iloc[0]
        cat = pd.read_csv(os.path.join(DATASETS, f"ESA-Mission{m}", "channels.csv"))
        cats.append(pd.DataFrame({"Source": "ESA", "System": system, "Component": cat["Channel"],
                                  "Group": cat["Subsystem"],
                                  "Subgroup": cat["Subsystem"] + "/" + cat["Group"].astype(str)}))
        systems.append({"Source": "ESA", "Sector": "spacecraft", "System": system, "Timing": "natural",
                        "Obs start (s)": to_seconds(pd.Series(pd.to_datetime([r["First sample"]])))[0],
                        "Obs end (s)": to_seconds(pd.Series(pd.to_datetime([r["Last sample"]])))[0],
                        "Observed days": float(r["Observed days"]), "Window": "telemetry span"})
    return pd.concat(evs), pd.concat(comps), systems, pd.concat(cats)


def nasa():
    """NASA SMAP and MSL anomalies as incidents, one system per spacecraft."""
    x = pd.read_csv(NASA_LABELS)
    rows, systems, cats = [], [], []
    for sc, g in x.groupby("spacecraft"):
        for _, r in g.iterrows():
            seqs = [int(v) for v in re.findall(r"\d+", r["anomaly_sequences"])]
            for a, b in zip(seqs[0::2], seqs[1::2]):
                rows.append({"System": f"NASA {sc}", "Component": r["chan_id"],
                             "Group": r["chan_id"].split("-")[0], "Onset": a * NASA_STEP_S,
                             "End": b * NASA_STEP_S, "Category": "Anomaly"})
        cats.append(pd.DataFrame({"Source": "NASA", "System": f"NASA {sc}", "Component": g["chan_id"],
                                  "Group": g["chan_id"].str.split("-").str[0],
                                  "Subgroup": g["chan_id"]}))
        systems.append({"Source": "NASA", "Sector": "spacecraft", "System": f"NASA {sc}", "Timing": "selected",
                        "Obs start (s)": 0.0, "Obs end (s)": g["num_values"].max() * NASA_STEP_S,
                        "Observed days": g["num_values"].max() * NASA_STEP_S / 86400.0,
                        "Window": "longest test segment, one sample taken as 60 s"})
    c = pd.DataFrame(rows).sort_values(["System", "Onset"]).reset_index(drop=True)
    c["Subgroup"] = c["Component"]
    # The test segments of different channels do not share a clock, so every
    # labeled sequence stays a single-channel incident.
    c["Incident"] = c["System"] + "#" + c.index.astype(str)
    ev, cp = finish_incidents(c, "NASA", "spacecraft", "selected")
    return ev, cp, systems, pd.concat(cats)


def experiments():
    """Incidents of the experiment datasets from other sectors."""
    sys.path.insert(0, os.path.join(ROOT, "generated_marks"))
    import macro_map  # noqa: E402  (local project module)
    ch, catalogue, _ = macro_map.load_other()
    ch = ch[(ch["Kind"] == "event") & ch["Dataset"].isin(["CATS", "ALFA", "RflyMAD"])]
    evs, comps, cats = [], [], []
    for d, g in ch.groupby("Dataset"):
        comp = pd.DataFrame({
            "System": d, "Incident": (d + "#" + g["Incident"].astype(str)).values,
            "Component": g["Channel"].values, "Group": g["L1"].values, "Subgroup": g["L2"].values,
            "Onset": g["Lag (s)"].values, "End": np.nan, "Category": g["Fault type"].astype(str).values,
        })
        ev, cp = finish_incidents(comp, d, "experiment", "experiment")
        evs.append(ev)
        comps.append(cp)
        cg = catalogue[catalogue["Dataset"] == d]
        cats.append(pd.DataFrame({"Source": d, "System": d, "Component": cg["Channel"].values,
                                  "Group": cg["L1"].values, "Subgroup": cg["L2"].values}))
    return pd.concat(evs), pd.concat(comps), [], pd.concat(cats)


def noaa_time(df):
    """Onset time of a NOAA anomaly record; unknown hours are set to noon."""
    hhmm = df["STIMEU"].astype(int)
    known = (hhmm >= 0) & (hhmm < 2400) & (hhmm % 100 < 60)
    minutes = np.where(known, (hhmm // 100) * 60 + hhmm % 100, 12 * 60)
    t = pd.to_datetime(df["ADATE"]) + pd.to_timedelta(minutes, unit="m")
    return to_seconds(t), known.to_numpy()


def noaa():
    """NOAA satellite anomaly records as incidents, one system per satellite."""
    d = os.path.join(EXT, "NOAA_Satellite_Anomalies")
    a = pd.read_excel(os.path.join(d, "anom5j.xls"))
    a.columns = [str(c).strip() for c in a.columns]
    a = a[a["ADATE"].notna() & a["BIRD"].notna()].copy()
    a["BIRD"] = a["BIRD"].astype(str).str.strip()
    a["t"], a["time_known"] = noaa_time(a)
    a["ATYPE"] = a["ATYPE"].fillna("UNK").astype(str).str.strip()
    a["ADIAG"] = a["ADIAG"].fillna("UNK").astype(str).str.strip()
    # Anomalies of one satellite at the same recorded time form one incident.
    a = a.sort_values(["BIRD", "t"]).reset_index(drop=True)
    a["Incident"] = a["BIRD"] + "#" + a.groupby("BIRD")["t"].transform(lambda s: s.rank(method="dense")).astype(int).astype(str)
    comp = pd.DataFrame({"System": a["BIRD"].values, "Incident": a["Incident"].values,
                         "Component": (a["ATYPE"] + "/" + a["ADIAG"]).values, "Group": a["ATYPE"].values,
                         "Subgroup": (a["ATYPE"] + "/" + a["ADIAG"]).values,
                         "Onset": a["t"].values, "End": np.nan, "Category": a["ATYPE"].values})
    ev, cp = finish_incidents(comp, "NOAA", "spacecraft", "natural")
    known = a.groupby("Incident")["time_known"].max()
    ev["Time of day known"] = ev["Incident"].map(known).values
    systems = []
    for b, g in ev.groupby("System"):
        systems.append({"Source": "NOAA", "Sector": "spacecraft", "System": b, "Timing": "natural",
                        "Obs start (s)": g["Onset (s)"].min(), "Obs end (s)": g["Onset (s)"].max(),
                        "Observed days": (g["Onset (s)"].max() - g["Onset (s)"].min()) / 86400.0,
                        "Window": "first to last anomaly"})

    # TDRS-1 single-event upsets: a separate, much denser record.
    t = pd.read_excel(os.path.join(d, "tdrs5j.xls"))
    t.columns = [str(c).strip() for c in t.columns]
    t = t[t["ADATE"].notna()].copy()
    t["t"], t["time_known"] = noaa_time(t)
    page = t["ACOMMENT"].astype(str).str.extract(r"PAGE:\s*(\d+)")[0].fillna("x")
    chip = t["ACOMMENT"].astype(str).str.extract(r"CHIP:\s*(\d+)")[0].fillna("x")
    unit = t["ACOMMENT"].astype(str).str.split().str[0].fillna("x")
    t = t.assign(page=unit + "/page" + page, chip=unit + "/page" + page + "/chip" + chip)
    t = t.sort_values("t").reset_index(drop=True)
    t["Incident"] = "TDRS-1 upsets#" + t["t"].rank(method="dense").astype(int).astype(str)
    comp = pd.DataFrame({"System": "TDRS-1 upsets", "Incident": t["Incident"].values,
                         "Component": t["chip"].values, "Group": t["page"].values, "Subgroup": t["chip"].values,
                         "Onset": t["t"].values, "End": np.nan, "Category": t["ATYPE"].astype(str).values})
    ev2, cp2 = finish_incidents(comp, "NOAA TDRS-1 upsets", "spacecraft", "natural")
    ev2["Time of day known"] = ev2["Incident"].map(t.groupby("Incident")["time_known"].max()).values
    systems.append({"Source": "NOAA TDRS-1 upsets", "Sector": "spacecraft", "System": "TDRS-1 upsets",
                    "Timing": "natural", "Obs start (s)": ev2["Onset (s)"].min(), "Obs end (s)": ev2["Onset (s)"].max(),
                    "Observed days": (ev2["Onset (s)"].max() - ev2["Onset (s)"].min()) / 86400.0,
                    "Window": "first to last upset"})
    return pd.concat([ev, ev2]), pd.concat([cp, cp2]), systems, pd.DataFrame()


def kelmarsh():
    """Kelmarsh wind turbine stops as incidents, one system per turbine."""
    d = os.path.join(EXT, "Kelmarsh", "status")
    parts, windows = [], {}
    for f in sorted(glob.glob(os.path.join(d, "Status_Kelmarsh_*.csv"))):
        turbine = "Kelmarsh T" + os.path.basename(f).split("_")[2]
        with open(f, encoding="utf-8", errors="replace") as h:
            for line in h:
                if line.startswith("# Time interval:"):
                    a, b = line.split(":", 1)[1].split("(")[0].split(" - ")
                    lo, hi = pd.Timestamp(a.strip()), pd.Timestamp(b.strip())
                    w = windows.get(turbine, [lo, hi])
                    windows[turbine] = [min(w[0], lo), max(w[1], hi)]
                    break
        x = pd.read_csv(f, comment="#")
        x["System"] = turbine
        parts.append(x)
    k = pd.concat(parts, ignore_index=True)
    k = k[(k["Status"].astype(str).str.strip() == "Stop") & (k["IEC category"] == "Forced outage")].copy()
    k["Onset"] = to_seconds(pd.to_datetime(k["Timestamp start"], errors="coerce"))
    k["End"] = to_seconds(pd.to_datetime(k["Timestamp end"], errors="coerce"))
    k = k.dropna(subset=["Onset"]).sort_values(["System", "Onset"]).reset_index(drop=True)
    k["End"] = k["End"].fillna(k["Onset"])
    cause = k["Service contract category"].astype(str).str.replace(r"\s*\(\d+\)$", "", regex=True)
    out = []
    for s, g in k.groupby("System"):
        g = g.copy()
        g["Incident"] = [f"{s}#{i}" for i in merge_overlaps(g["Onset"].values, g["End"].values, 0.0)]
        out.append(g)
    k = pd.concat(out)
    cause = cause.loc[k.index]
    comp = pd.DataFrame({"System": k["System"].values, "Incident": k["Incident"].values,
                         "Component": k["Code"].astype(str).values, "Group": cause.values,
                         "Subgroup": k["Code"].astype(str).values, "Onset": k["Onset"].values,
                         "End": k["End"].values, "Category": "Forced outage"})
    ev, cp = finish_incidents(comp, "Kelmarsh", "wind turbine", "natural")
    systems = [{"Source": "Kelmarsh", "Sector": "wind turbine", "System": s, "Timing": "natural",
                "Obs start (s)": to_seconds(pd.Series([w[0]]))[0], "Obs end (s)": to_seconds(pd.Series([w[1]]))[0],
                "Observed days": (w[1] - w[0]).total_seconds() / 86400.0, "Window": "export period"}
               for s, w in windows.items()]
    return ev, cp, systems, pd.DataFrame()


def hill_of_towie():
    """Hill of Towie wind turbine shutdowns as incidents, one system per turbine."""
    s = pd.read_csv(os.path.join(EXT, "HillOfTowie", "shutdown", "ShutdownDuration.csv"))
    s["t"] = to_seconds(pd.to_datetime(s["TimeStamp_StartFormat"], utc=True))
    s = s.sort_values(["TurbineName", "t"]).reset_index(drop=True)
    evs, systems = [], []
    for tname, g in s.groupby("TurbineName"):
        t = g["t"].to_numpy()
        sd = g["ShutdownDuration"].fillna(0).to_numpy()
        on = sd > 0
        # A new episode starts at a slot with shutdown time after a slot without,
        # or after a missing slot.
        prev_on = np.r_[False, on[:-1]]
        contiguous = np.r_[False, np.diff(t) <= 600.0 + 1e-6]
        start = on & ~(prev_on & contiguous)
        ep = np.cumsum(start) - 1
        idx = np.where(on)[0]
        e = pd.DataFrame({"ep": ep[idx], "t": t[idx], "sd": sd[idx]})
        agg = e.groupby("ep").agg(first=("t", "min"), last=("t", "max"), total=("sd", "sum"),
                                  peak=("sd", "max"), first_sd=("sd", "first"))
        # Onset inside the first slot: the shutdown fills the end of that slot.
        onset = agg["first"] + 600.0 - agg["first_sd"]
        full = agg["peak"] >= 599.0
        sysname = f"Hill of Towie {tname}"
        for (i, r), o, fl in zip(agg.iterrows(), onset, full):
            evs.append({"Source": "Hill of Towie", "Sector": "wind turbine", "System": sysname,
                        "Incident": f"{sysname}#{i}", "Category": "long shutdown" if fl else "short shutdown",
                        "Timing": "natural", "Onset (s)": o, "End (s)": o + r["total"],
                        "Duration (s)": r["total"], "Components": tname, "Groups": tname, "Subgroups": tname,
                        "First components": tname, "N components": 1, "N groups": 1, "N subgroups": 1})
        systems.append({"Source": "Hill of Towie", "Sector": "wind turbine", "System": sysname, "Timing": "natural",
                        "Obs start (s)": t.min(), "Obs end (s)": t.max() + 600.0,
                        "Observed days": len(t) * 600.0 / 86400.0, "Window": "slots present in the shutdown table"})
    ev = pd.DataFrame(evs)
    return ev, pd.DataFrame(), systems, pd.DataFrame()


def bgl(gap=300.0):
    """BGL log failures grouped into incidents with a gap threshold in seconds, one system per rack."""
    p = os.path.join(EXT, "BGL_LogHub", "extracted", "BGL.log")
    times, cats, nodes = [], [], []
    tmin, tmax = np.inf, -np.inf
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split(" ", 4)
            if len(parts) < 4:
                continue
            try:
                tt = int(parts[1])
            except ValueError:
                continue
            tmin, tmax = min(tmin, tt), max(tmax, tt)
            if parts[0] != "-":
                times.append(tt)
                cats.append(parts[0])
                nodes.append(parts[3])
    x = pd.DataFrame({"t": np.array(times, dtype=float), "cat": cats, "node": nodes})
    x = x.sort_values("t", kind="stable").reset_index(drop=True)
    rack = x["node"].str.split("-").str[0]
    mid = x["node"].str.split("-").str[:2].str.join("-")
    ok = rack.str.match(r"^R\d+$")
    rack = rack.where(ok, "other")
    mid = mid.where(ok, "other")
    new = np.r_[True, np.diff(x["t"].to_numpy()) > gap]
    x["Incident"] = "BGL#" + (np.cumsum(new) - 1).astype(str)
    comp = pd.DataFrame({"System": "BGL", "Incident": x["Incident"].values, "Component": mid.values,
                         "Group": rack.values, "Subgroup": mid.values, "Onset": x["t"].values,
                         "End": x["t"].values, "Category": x["cat"].values})
    # Keep the first line per incident and component for the lag table.
    comp = comp.groupby(["System", "Incident", "Component"], as_index=False, sort=False).agg(
        Group=("Group", "first"), Subgroup=("Subgroup", "first"), Onset=("Onset", "min"),
        End=("End", "max"), Category=("Category", "first"))
    ev, cp = finish_incidents(comp, "BGL", "computer", "natural")
    systems = [{"Source": "BGL", "Sector": "computer", "System": "BGL", "Timing": "natural",
                "Obs start (s)": float(tmin), "Obs end (s)": float(tmax),
                "Observed days": (tmax - tmin) / 86400.0, "Window": "first to last log line"}]
    # Per-rack alert lines for the spread across identical racks.
    rack_lines = pd.DataFrame({"Rack": rack.values, "t": x["t"].values, "Category": x["cat"].values})
    return ev, cp, systems, rack_lines


def site_incidents(ev, source, gap):
    """Site-level incidents: turbine incidents whose onsets chain within `gap`
    seconds form one incident whose components are the turbines."""
    e = ev[ev["Source"] == source].sort_values("Onset (s)").reset_index(drop=True)
    new = np.r_[True, np.diff(e["Onset (s)"].to_numpy()) > gap]
    e["Site incident"] = f"{source} site#" + (np.cumsum(new) - 1).astype(str)
    comp = pd.DataFrame({"System": f"{source} site", "Incident": e["Site incident"].values,
                         "Component": e["System"].values, "Group": e["System"].values,
                         "Subgroup": e["System"].values, "Onset": e["Onset (s)"].values,
                         "End": e["End (s)"].values, "Category": e["Category"].values})
    comp = comp.groupby(["System", "Incident", "Component"], as_index=False, sort=False).agg(
        Group=("Group", "first"), Subgroup=("Subgroup", "first"), Onset=("Onset", "min"),
        End=("End", "max"), Category=("Category", "first"))
    return finish_incidents(comp, f"{source} site", "wind farm", "natural")


def main():
    """Build the common event, component, system and category tables of all sources."""
    evs, comps, systems, cats = [], [], [], []
    for name, fn in [("ESA", esa), ("NASA", nasa), ("experiments", experiments), ("NOAA", noaa),
                     ("Kelmarsh", kelmarsh), ("Hill of Towie", hill_of_towie)]:
        ev, cp, sy, ca = fn()
        evs.append(ev)
        comps.append(cp)
        systems += sy
        cats.append(ca)
        print(f"{name}: incidents {len(ev)}, component rows {len(cp)}", flush=True)
    ev, cp, sy, rack_lines = bgl()
    evs.append(ev)
    comps.append(cp)
    systems += sy
    print(f"BGL: incidents {len(ev)}, component rows {len(cp)}", flush=True)
    write_csv(rack_lines, "bgl_rack_alert_lines.csv")

    all_ev = pd.concat(evs, ignore_index=True)
    for src, gap, sector in [("Kelmarsh", 600.0, "wind farm"), ("Hill of Towie", 600.0, "wind farm")]:
        base = all_ev
        if src == "Hill of Towie":
            base = all_ev[~((all_ev["Source"] == src) & (all_ev["Category"] != "long shutdown"))]
        ev, cp = site_incidents(base, src, gap)
        evs.append(ev)
        comps.append(cp)
        sys_rows = [r for r in systems if r["Source"] == src]
        systems.append({"Source": f"{src} site", "Sector": sector, "System": f"{src} site", "Timing": "natural",
                        "Obs start (s)": min(r["Obs start (s)"] for r in sys_rows),
                        "Obs end (s)": max(r["Obs end (s)"] for r in sys_rows),
                        "Observed days": float(np.median([r["Observed days"] for r in sys_rows])),
                        "Window": "union of turbine windows"})
        print(f"{src} site: incidents {len(ev)}", flush=True)

    events = pd.concat(evs, ignore_index=True)
    components = pd.concat([c for c in comps if len(c)], ignore_index=True)
    sysdf = pd.DataFrame(systems)
    n = events.groupby("System").size()
    sysdf["Incidents"] = sysdf["System"].map(n).fillna(0).astype(int)
    cat = pd.concat([c for c in cats if len(c)], ignore_index=True)
    ncomp = cat.groupby("System")["Component"].nunique()
    ngrp = cat.groupby("System")["Group"].nunique()
    seen_c = components.groupby("System")["Component"].nunique()
    seen_g = components.groupby("System")["Group"].nunique()
    sysdf["Components in catalogue"] = sysdf["System"].map(ncomp).fillna(sysdf["System"].map(seen_c))
    sysdf["Groups in catalogue"] = sysdf["System"].map(ngrp).fillna(sysdf["System"].map(seen_g))
    write_csv(events, "events.csv")
    write_csv(components, "components.csv")
    write_csv(sysdf, "systems.csv")
    write_csv(cat, "catalogue.csv")
    summ = events.groupby(["Source", "Timing"]).agg(Systems=("System", "nunique"), Incidents=("Incident", "size"),
                                                   Median_components=("N components", "median"),
                                                   Share_multi=("N components", lambda v: float(np.mean(v >= 2))))
    write_csv(summ.reset_index(), "summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
