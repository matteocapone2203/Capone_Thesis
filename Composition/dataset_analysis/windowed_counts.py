"""Window counts of the windowed datasets, original labels next to corrected labels.

Sources (read only):
- original windowed datasets: Datasets/Dataset_AI, Dataset_AI_M2, Dataset_AI_M3, Dataset_SMAP_MSL;
- corrected labels: relabel/Dataset_AI_relabel_M1..3, Dataset_SMAP_MSL_relabel;
- event-anchored windows: relabel/Dataset_AI_anchored_M1..3, Dataset_SMAP_MSL_anchored;
- NASA events with the class given by the original rule and by the corrected rule:
  relabel/Dataset_SMAP_MSL_relabel/events.csv.
"""
import os

import pandas as pd

from common import DATASETS, RELABEL, write_table

ESA_ORIG = {1: "Dataset_AI", 2: "Dataset_AI_M2", 3: "Dataset_AI_M3"}
ESA_ORDER = ["Anomaly", "Rare_Event", "Comm_Gap", "Nominal"]
NASA_ORDER = ["Bias", "Drifting", "Erratic_Behavior", "Spikes", "Unclassified", "Nominal"]


def esa_tables():
    """Windows per class and mission: original, corrected, visible, event-anchored."""
    rows, cross = [], []
    for m, folder in ESA_ORIG.items():
        orig = pd.read_csv(os.path.join(DATASETS, folder, "metadata.csv"))
        rel = pd.read_csv(os.path.join(RELABEL, f"Dataset_AI_relabel_M{m}", "metadata.csv"))
        anc = pd.read_csv(os.path.join(RELABEL, f"Dataset_AI_anchored_M{m}", "metadata.csv"))
        rel_vis = rel[rel["Visible"] == 1]
        anc_vis = anc[anc["Visible"] == 1]
        labels = [c for c in ESA_ORDER if c in set(orig["Label"]) | set(rel["Label"]) | set(anc["Label"])]
        for c in labels:
            rows.append({
                "Mission": m, "Class": c,
                "Original windows": int((orig["Label"] == c).sum()),
                "Corrected windows": int((rel["Label"] == c).sum()),
                "Corrected visible": int((rel_vis["Label"] == c).sum()),
                "Corrected not visible": int(((rel["Label"] == c) & (rel["Visible"] == 0)).sum()),
                "Anchored windows": int((anc["Label"] == c).sum()),
                "Anchored visible": int((anc_vis["Label"] == c).sum()),
            })
        ct = pd.crosstab(rel["LabelOriginal"], rel["Label"])
        for a in ct.index:
            for b in ct.columns:
                if ct.loc[a, b]:
                    cross.append({"Mission": m, "Original label": a, "Corrected label": b,
                                  "Windows": int(ct.loc[a, b])})
    t = pd.DataFrame(rows)
    write_table(t, "windows_esa_original_vs_corrected",
                "ESA windowed datasets: windows per class, original and corrected labels",
                "Label sets: 'Original' = Dataset_AI metadata (original pipeline); 'Corrected' = relabel "
                "study (same window grid, visibility rule); 'Anchored' = windows centred on the onset, "
                "centre and end of each labeled event (relabel study). Nominal windows of missions 2 and 3 "
                "are counted by the corrected pipeline but not written to disk, so they are absent here. "
                "Window length 10000 samples, stride 8000.")
    write_table(pd.DataFrame(cross), "windows_esa_label_crosstab",
                "ESA windows: original label against corrected label",
                "Label sets: original (Dataset_AI metadata) against corrected (relabel study).")
    return t


def nasa_tables():
    """Windows and events per class: original rule against corrected rule."""
    orig = pd.read_csv(os.path.join(DATASETS, "Dataset_SMAP_MSL", "metadata.csv"))
    rel = pd.read_csv(os.path.join(RELABEL, "Dataset_SMAP_MSL_relabel", "metadata.csv"))
    anc = pd.read_csv(os.path.join(RELABEL, "Dataset_SMAP_MSL_anchored", "metadata.csv"))
    ev = pd.read_csv(os.path.join(RELABEL, "Dataset_SMAP_MSL_relabel", "events.csv"))
    rows = []
    for c in NASA_ORDER:
        rows.append({
            "Class": c,
            "Events, original rule": int((ev["ClassOriginal"] == c).sum()),
            "Events, corrected rule": int((ev["Class"] == c).sum()),
            "Windows, original": int((orig["Label"] == c).sum()),
            "Windows, corrected": int((rel["Label"] == c).sum()),
            "Windows, corrected visible": int(((rel["Label"] == c) & (rel["Visible"] == 1)).sum()),
            "Anchored windows": int((anc["Label"] == c).sum()),
            "Anchored visible": int(((anc["Label"] == c) & (anc["Visible"] == 1)).sum()),
        })
    t = pd.DataFrame(rows)
    t.loc[len(t)] = {"Class": "Total", **{k: int(t[k].sum()) for k in t.columns if k != "Class"}}
    write_table(t, "nasa_classes_original_vs_corrected",
                "NASA SMAP/MSL: events and windows per fault class, original and corrected taxonomy",
                "Label sets: 'original rule' = class assigned by the original taxonomy rule "
                "(nasa_taxonomy_original.m); 'corrected rule' = nasa_taxonomy_relabel.m. Windows: "
                "Dataset_SMAP_MSL (original) and Dataset_SMAP_MSL_relabel (corrected; a window is "
                "visible when the fault can be seen in it). Window length 250 samples. "
                "Unclassified events pass no test of the corrected rule; their windows keep a class "
                "but are not visible.")
    ct = pd.crosstab(ev["ClassOriginal"], ev["Class"])
    ct = ct.reset_index().rename(columns={"ClassOriginal": "Original rule \\ corrected rule"})
    write_table(ct, "nasa_events_crosstab",
                "NASA events: class by the original rule (rows) against the corrected rule (columns)",
                "Label sets: original taxonomy rule against corrected taxonomy rule, 105 labeled events.")
    ctw = pd.crosstab(rel["LabelOriginal"], rel["Label"]).reset_index()
    ctw = ctw.rename(columns={"LabelOriginal": "Original \\ corrected"})
    write_table(ctw, "nasa_windows_crosstab",
                "NASA windows: original label (rows) against corrected label (columns)",
                "Label sets: Dataset_SMAP_MSL metadata against Dataset_SMAP_MSL_relabel metadata.")
    kind = pd.crosstab(ev["NasaKind"], ev["Class"]).reset_index().rename(columns={"NasaKind": "NASA kind"})
    write_table(kind, "nasa_kind_vs_corrected_class",
                "NASA events: point or contextual (NASA labels) against the corrected class",
                "Label sets: 'class' column of labeled_anomalies.csv against the corrected taxonomy rule.")
    return t


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(esa_tables().to_string())
    print(nasa_tables().to_string())
