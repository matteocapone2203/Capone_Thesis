"""Propagation from the root-cause channel to the affected channel in CATS.

For each channel role (root cause, affected, other) the share of channel-events with a class and the
share with a level shift larger than one reference scale, against the fault-free control.
"""
import os
import sys

import pandas as pd

from new_common import CACHE, write_table

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def summary(d, kind):
    """Share of classified channel-events per channel role."""
    g = d.groupby("Role").agg(**{
        "Channel-events": ("Class", "size"),
        "Share with a class": ("Class", lambda c: float((c != "Unclassified").mean())),
        "Median shift over scale": ("ShiftOverScale", "median"),
        "Share with shift over 1": ("ShiftOverScale", lambda s: float((s > 1).mean())),
    }).reset_index()
    g.insert(0, "Intervals", kind)
    return g


def main():
    """Compare root-cause and affected channels, events against control."""
    ev = pd.read_csv(os.path.join(CACHE, "cats_events.csv"))
    ctl = pd.read_csv(os.path.join(CACHE, "cats_control.csv"))
    T = pd.concat([summary(ev, "events"), summary(ctl, "control")], ignore_index=True)
    write_table(T, "cats_propagation", "CATS: reaction of the affected channel",
                "Role of the channel in the event. Control: the same channels on fault-free intervals of "
                "the same length (the control has no affected channel). Shift over scale: level change "
                "divided by the spread of the reference window.")
    root = ev[ev["Role"] == "root cause"].set_index("Event")
    aff = ev[ev["Role"] == "affected"].set_index("Event")
    j = root[["ShiftOverScale", "Class"]].join(aff[["ShiftOverScale", "Class"]], rsuffix=" affected")
    j = j.rename(columns={"ShiftOverScale": "Shift root cause", "Class": "Class root cause",
                          "ShiftOverScale affected": "Shift affected"})
    C = pd.crosstab(j["Class root cause"], j["Class affected"]).reset_index()
    write_table(C, "cats_propagation_classes", "CATS: class of the root-cause channel against the affected channel",
                "Corrected rule, one row per event.")
    print(T.to_string())
    print("affected shift over 1 given root shift over 1:",
          float((j.loc[j["Shift root cause"] > 1, "Shift affected"] > 1).mean()))


if __name__ == "__main__":
    main()
