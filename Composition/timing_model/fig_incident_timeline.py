"""Timeline of the ESA-ADB incidents of missions 1-3 on the observed-day clock.

One panel per mission; one row per category; marker area grows with the number of
channels of the event. Reads the tables written by incidents_esa.py.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INC = os.path.join(HERE, "incidents")
FIG = os.path.join(HERE, "figures")
CATS = ("Anomaly", "Rare Event", "Communication Gap", "Invalid Segment")
COLORS = {"Anomaly": "#2a6fdb", "Rare Event": "#d9822b", "Communication Gap": "#6b7280", "Invalid Segment": "#9b59b6"}


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    tl = pd.read_csv(os.path.join(INC, "mission_timelines.csv"))
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), constrained_layout=True)
    for ax, m in zip(axes, (1, 2, 3)):
        inc = pd.read_csv(os.path.join(INC, f"incidents_M{m}.csv"))
        present = [c for c in CATS if (inc["Category"] == c).any()]
        for y, cat in enumerate(present):
            g = inc[inc["Category"] == cat]
            size = 8 + 6 * np.sqrt(g["Channels"].to_numpy())
            ax.scatter(g["Observed day of onset"], np.full(len(g), y), s=size, color=COLORS[cat],
                       alpha=0.55, linewidths=0, label=f"{cat} ({len(g)})")
        ax.set_yticks(range(len(present)))
        ax.set_yticklabels(present)
        ax.set_ylim(-0.6, len(present) - 0.4)
        days = int(tl.loc[tl["Mission"] == m, "Observed days"].iloc[0])
        ax.set_xlim(0, days)
        ax.set_title(f"Mission {m}: {len(inc)} labeled events over {days} observed days", loc="left", fontsize=10)
        ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8, markerscale=0.8)
    axes[-1].set_xlabel("Observed day of onset (days without telemetry removed); marker area grows with the number of channels")
    fig.savefig(os.path.join(FIG, "fig_esa_incident_timeline.png"), dpi=160)
    print("written", os.path.join(FIG, "fig_esa_incident_timeline.png"))
