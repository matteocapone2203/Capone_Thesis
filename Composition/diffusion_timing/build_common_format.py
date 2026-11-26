"""
Common incident format for a joint generative model of fault timing and incident content.

One row per incident of every system in the event tables, with:
- the gap from the previous incident of the same system (and from the start of observation for the first one);
- the duration;
- the touched groups at two levels (level 1: subsystem or unit; level 2: group inside it), each with the delay
  of its first touched channel after the incident onset, where the propagation table provides it;
- the source label used to condition the model;
- a chronological split: the first 70% of each observation span for training, the remaining 30% for testing.

Inputs (read only):
- apriori_timing\\events\\events.csv and systems.csv
- generated_marks\\macro_map\\channel_table.csv (per-channel lags of the propagation table)

Outputs (new files in diffusion_timing\\data):
- incidents.csv          one row per incident
- incident_groups.csv    one row per incident and touched group, both levels, with delay
- systems.csv            one row per system, with split time and vocabulary sizes
- vocabulary.csv         group index per vocabulary key and level
- tensors.npz            padded arrays for the model
- summary.csv            per-source counts
"""

import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
EVENTS = os.path.join(BASE, "apriori_timing", "events", "events.csv")
SYSTEMS = os.path.join(BASE, "apriori_timing", "events", "systems.csv")
CHANNELS = os.path.join(BASE, "generated_marks", "macro_map", "channel_table.csv")
OUT = os.path.join(HERE, "data")

TRAIN_SHARE = 0.70
# Site views repeat the incidents of the single turbines; they are kept in the tables but left out of the
# default training set to avoid counting the same shutdown twice.
DUPLICATE_VIEWS = {"Hill of Towie site", "Kelmarsh site"}
# Separate spacecraft get their own group vocabulary; elsewhere the units of one source share it.
VOCAB_PER_SYSTEM = {"ESA", "NASA", "NOAA TDRS-1 upsets"}
# Number of group slots per level in the padded arrays; incidents with more groups are flagged.
SLOTS_L1 = 8
SLOTS_L2 = 16


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


def split_list(s):
    """Split a semicolon-separated string into its non-empty items."""
    if not isinstance(s, str) or not s:
        return []
    return [x for x in s.split(";") if x]


def normalise_l2(s):
    """Normalize the name of a level-2 group."""
    return s.replace("/group ", "/")


def load():
    """Load the event, system and channel tables of the a priori timing study."""
    ev = pd.read_csv(EVENTS, low_memory=False)
    sy = pd.read_csv(SYSTEMS)
    ct = pd.read_csv(CHANNELS)
    ct = ct[ct["Kind"] == "event"].copy()
    ct["Incident"] = ct["Incident"].astype(str)
    ct["L2"] = ct["L2"].astype(str).map(normalise_l2)
    ev["Incident"] = ev["Incident"].astype(str)
    return ev, sy, ct


def system_table(ev, sy):
    """One row per system with its source, span, incident count and group counts."""
    rows = []
    for (src, sysname), d in ev.groupby(["Source", "System"], sort=False):
        s = sy[(sy["Source"] == src) & (sy["System"] == sysname)]
        timing = d["Timing"].iloc[0]
        if len(s):
            t0, t1 = float(s["Obs start (s)"].iloc[0]), float(s["Obs end (s)"].iloc[0])
            window = s["Window"].iloc[0]
        else:
            t0, t1 = float(d["Onset (s)"].min()), float(d["Onset (s)"].max())
            window = "first to last incident (no observation window in the system table)"
        rows.append({
            "Source": src, "Sector": d["Sector"].iloc[0], "System": sysname, "Timing": timing,
            "Obs start (s)": t0, "Obs end (s)": t1, "Observed days": (t1 - t0) / 86400.0, "Window": window,
            "Split time (s)": t0 + TRAIN_SHARE * (t1 - t0),
            "Gaps usable": timing == "natural",
            "Default training set": sysname not in DUPLICATE_VIEWS,
            "Vocabulary key": sysname if src in VOCAB_PER_SYSTEM else src,
        })
    return pd.DataFrame(rows)


def delays_from_channels(ct):
    """Delay of each touched group = smallest channel lag inside the group; incident duration from the table."""
    l1 = ct.groupby(["Dataset", "Incident", "L1"])["Lag (s)"].min().rename("Delay (s)").reset_index()
    l1 = l1.rename(columns={"L1": "Group"})
    l1["Level"] = 1
    l2 = ct.groupby(["Dataset", "Incident", "L2"])["Lag (s)"].min().rename("Delay (s)").reset_index()
    l2 = l2.rename(columns={"L2": "Group"})
    l2["Level"] = 2
    end = ct["Lag (s)"] + ct["Channel duration (s)"]
    dur = ct.assign(end=end).groupby(["Dataset", "Incident"]).agg(
        a=("Incident duration (s)", "first"), b=("end", "max"))
    dur["Table duration (s)"] = dur["a"].fillna(dur["b"])
    return pd.concat([l1, l2], ignore_index=True), dur[["Table duration (s)"]].reset_index()


def main():
    """Build the incident, group, vocabulary and system tables of the common format."""
    os.makedirs(OUT, exist_ok=True)
    ev, sy, ct = load()
    systems = system_table(ev, sy)
    ev = ev.merge(systems[["Source", "System", "Obs start (s)", "Obs end (s)", "Split time (s)", "Gaps usable",
                           "Default training set", "Vocabulary key"]], on=["Source", "System"], how="left")
    ev = ev.sort_values(["Source", "System", "Onset (s)", "Incident"], kind="mergesort").reset_index(drop=True)

    # Gaps inside each system; the first incident takes its gap from the start of observation.
    prev = ev.groupby(["Source", "System"])["Onset (s)"].shift(1)
    ev["Gap (s)"] = ev["Onset (s)"] - prev.fillna(ev["Obs start (s)"])
    ev["First of system"] = prev.isna()
    ev["Position"] = ev.groupby(["Source", "System"]).cumcount()
    ev["Split"] = np.where(ev["Onset (s)"] < ev["Split time (s)"], "train", "test")
    # Experiments and selected test segments have no meaningful time between incidents: order by index only.
    exp = ~ev["Gaps usable"]
    n_sys = ev.groupby(["Source", "System"])["Position"].transform("size")
    ev.loc[exp, "Split"] = np.where(ev.loc[exp, "Position"] < np.floor(TRAIN_SHARE * n_sys[exp]), "train", "test")

    # Delays and missing durations from the propagation table.
    delays, tdur = delays_from_channels(ct)
    # The event table prefixes some incident names with "<system>#"; the propagation table does not.
    ev["Table key"] = ev["System"]
    pref = ev["System"] + "#"
    has_pref = np.array([i.startswith(p) for i, p in zip(ev["Incident"], pref)])
    ev["Table incident"] = np.where(has_pref, [i[len(p):] for i, p in zip(ev["Incident"], pref)], ev["Incident"])
    ev = ev.merge(tdur.rename(columns={"Dataset": "Table key", "Incident": "Table incident"}),
                  on=["Table key", "Table incident"], how="left")
    ev["Duration source"] = np.where(ev["Duration (s)"].notna(), "event table",
                                     np.where(ev["Table duration (s)"].notna(), "propagation table", "missing"))
    ev["Duration (s)"] = ev["Duration (s)"].fillna(ev["Table duration (s)"])

    # Long table of touched groups.
    long_rows = []
    for r in ev[["Source", "System", "Incident", "Vocabulary key", "Groups", "Subgroups",
                 "Table incident"]].itertuples(index=False):
        for lev, col in ((1, r.Groups), (2, r.Subgroups)):
            for g in split_list(col):
                long_rows.append((r.Source, r.System, r.Incident, r._3, r._6, lev,
                                  g if lev == 1 else normalise_l2(g)))
    groups = pd.DataFrame(long_rows, columns=["Source", "System", "Incident", "Vocabulary key", "Table incident",
                                              "Level", "Group"])
    groups = groups.merge(delays.rename(columns={"Dataset": "System", "Incident": "Table incident"}),
                          on=["System", "Table incident", "Level", "Group"], how="left")
    groups["Delay source"] = np.where(groups["Delay (s)"].notna(), "propagation table", "missing")
    # A single touched group starts with the incident, so its delay is zero by definition.
    single = groups.groupby(["Source", "System", "Incident", "Level"])["Group"].transform("size") == 1
    fill = single & groups["Delay (s)"].isna()
    groups.loc[fill, "Delay (s)"] = 0.0
    groups.loc[fill, "Delay source"] = "single group"
    groups["Delay known"] = groups["Delay (s)"].notna()
    groups = groups.drop(columns="Table incident")

    # Vocabulary: index per key and level, ordered by frequency of touch.
    voc = (groups.groupby(["Vocabulary key", "Level", "Group"]).size().rename("Incidents touching").reset_index()
           .sort_values(["Vocabulary key", "Level", "Incidents touching", "Group"],
                        ascending=[True, True, False, True]))
    voc["Index"] = voc.groupby(["Vocabulary key", "Level"]).cumcount()
    groups = groups.merge(voc[["Vocabulary key", "Level", "Group", "Index"]], on=["Vocabulary key", "Level", "Group"])
    # Order inside an incident: known delay first (ascending), then vocabulary index.
    groups["Order key"] = groups["Delay (s)"].fillna(np.inf)
    groups = groups.sort_values(["Source", "System", "Incident", "Level", "Order key", "Index"], kind="mergesort")
    groups["Slot"] = groups.groupby(["Source", "System", "Incident", "Level"]).cumcount()
    groups = groups.drop(columns="Order key")

    sizes = voc.groupby(["Vocabulary key", "Level"]).size().unstack(fill_value=0)
    systems["Groups level 1"] = systems["Vocabulary key"].map(sizes.get(1, pd.Series(dtype=int))).fillna(0).astype(int)
    systems["Groups level 2"] = systems["Vocabulary key"].map(sizes.get(2, pd.Series(dtype=int))).fillna(0).astype(int)
    cnt = ev.groupby(["Source", "System"]).agg(Incidents=("Incident", "size"),
                                               Train=("Split", lambda s: int((s == "train").sum())))
    systems = systems.merge(cnt.reset_index(), on=["Source", "System"], how="left")
    systems["Test"] = systems["Incidents"] - systems["Train"]

    # Padded arrays, one row per incident in the order of incidents.csv.
    ev["Row"] = np.arange(len(ev))
    groups = groups.merge(ev[["Source", "System", "Incident", "Row"]], on=["Source", "System", "Incident"])
    n = len(ev)
    arrays = {}
    for lev, k in ((1, SLOTS_L1), (2, SLOTS_L2)):
        idx = np.full((n, k), -1, dtype=np.int32)
        dly = np.full((n, k), np.nan, dtype=np.float64)
        g = groups[(groups["Level"] == lev) & (groups["Slot"] < k)]
        idx[g["Row"].to_numpy(), g["Slot"].to_numpy()] = g["Index"].to_numpy()
        dly[g["Row"].to_numpy(), g["Slot"].to_numpy()] = g["Delay (s)"].to_numpy()
        arrays[f"group_index_l{lev}"] = idx
        arrays[f"group_delay_s_l{lev}"] = dly
        ntouch = groups[groups["Level"] == lev].groupby("Row").size().reindex(range(n), fill_value=0).to_numpy()
        arrays[f"n_groups_l{lev}"] = ntouch.astype(np.int32)
        ev[f"Groups level {lev}"] = ntouch
        ev[f"Over slots level {lev}"] = ntouch > k
    src_codes = {s: i for i, s in enumerate(sorted(ev["Source"].unique()))}
    sys_codes = {s: i for i, s in enumerate(ev["System"].drop_duplicates())}
    voc_codes = {s: i for i, s in enumerate(sorted(ev["Vocabulary key"].unique()))}
    arrays.update({
        "source": ev["Source"].map(src_codes).to_numpy(np.int32),
        "system": ev["System"].map(sys_codes).to_numpy(np.int32),
        "vocabulary": ev["Vocabulary key"].map(voc_codes).to_numpy(np.int32),
        "gap_s": ev["Gap (s)"].to_numpy(np.float64),
        "gap_usable": ev["Gaps usable"].to_numpy(bool),
        "first_of_system": ev["First of system"].to_numpy(bool),
        "duration_s": ev["Duration (s)"].to_numpy(np.float64),
        "train": (ev["Split"] == "train").to_numpy(bool),
        "default_training_set": ev["Default training set"].to_numpy(bool),
        "onset_s": ev["Onset (s)"].to_numpy(np.float64),
    })
    np.savez_compressed(os.path.join(OUT, "tensors.npz"), **arrays)
    with open(os.path.join(OUT, "codes.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"source": src_codes, "system": sys_codes, "vocabulary": voc_codes,
                   "slots_level_1": SLOTS_L1, "slots_level_2": SLOTS_L2, "train_share": TRAIN_SHARE}, f, indent=1)

    keep = ["Row", "Source", "Sector", "System", "Incident", "Category", "Timing", "Onset (s)", "Gap (s)",
            "First of system", "Gaps usable", "Duration (s)", "Duration source", "Groups level 1", "Groups level 2",
            "Over slots level 1", "Over slots level 2", "N components", "First components", "Split",
            "Default training set", "Vocabulary key"]
    write_csv(ev[keep], "incidents.csv")
    write_csv(groups[["Row", "Source", "System", "Incident", "Vocabulary key", "Level", "Slot", "Group", "Index",
                      "Delay (s)", "Delay known", "Delay source"]], "incident_groups.csv")
    write_csv(systems, "systems.csv")
    write_csv(voc, "vocabulary.csv")

    # Per-source summary used in the notes.
    g1 = groups[groups["Level"] == 1]
    multi = g1.groupby(["Source", "System", "Incident"])["Group"].transform("size") > 1
    dk = g1[multi].groupby("Source")["Delay known"].mean()
    summ = ev.groupby("Source").agg(
        Systems=("System", "nunique"), Incidents=("Incident", "size"),
        Train=("Split", lambda s: int((s == "train").sum())),
        Gaps_usable=("Gaps usable", "all"),
        Zero_gap_share=("Gap (s)", lambda s: float((s == 0).mean())),
        Median_gap_days=("Gap (s)", lambda s: float(s.median() / 86400.0)),
        Duration_known=("Duration (s)", lambda s: float(s.notna().mean())),
        Multi_group_share_l1=("Groups level 1", lambda s: float((s > 1).mean())),
        Max_groups_l1=("Groups level 1", "max"), Max_groups_l2=("Groups level 2", "max"),
        Over_slots_l1=("Over slots level 1", "sum"), Over_slots_l2=("Over slots level 2", "sum"),
        In_default_set=("Default training set", "all"))
    summ["Delay_known_share_l1_multi"] = dk
    summ = summ.reset_index()
    write_csv(summ, "summary.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summ.round(3).to_string(index=False))
    print("incidents", n, "group rows", len(groups), "vocabulary keys", len(voc_codes))
    print("delay matched, level 1, by source:")
    print(dk.round(3).to_string())


if __name__ == "__main__":
    main()
