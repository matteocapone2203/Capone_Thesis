"""
Comparison figure for the level 1 and level 2 mark model: held-out real
incidents against generated incidents and against the training incidents.

Top row: distribution of the number of channel groups touched per incident.
Bottom row: touch rate of every group, generated (or training) against
held-out real; points on the diagonal are reproduced exactly.

The first split of every category is used (chronological for ESA).
Output: generated_marks/marks_model/fig_marks_heldout.png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import marks_model as mm

CATEGORIES = [("ESA mission 1", "Anomaly"), ("ESA mission 1", "Rare Event"),
              ("ESA mission 2", "Rare Event"), ("CATS", "All faults"),
              ("ALFA", "All faults"), ("RflyMAD", "All faults")]
C_TRAIN, C_TEST, C_GEN = "#8c8c8c", "#1f4e9c", "#e07b00"


def main():
    """Draw the comparison of held-out real marks with the generated ones."""
    ch = pd.read_csv(os.path.join(mm.MACRO, "channel_table.csv"))
    catalogue = pd.read_csv(os.path.join(mm.MACRO, "unit_catalogue.csv"))
    ch = ch[ch["Kind"] == "event"]
    recs = mm.build_records(ch, np.random.default_rng(7))
    scales = pd.read_csv(os.path.join(mm.MACRO, "spread.csv")).groupby("Dataset")["Time scale (s)"].first().to_dict()

    fig, axes = plt.subplots(2, len(CATEGORIES), figsize=(3.1 * len(CATEGORIES), 6.4))
    for j, (d, t) in enumerate(CATEGORIES):
        rs = [r for r in recs if r["Dataset"] == d and r["Type"] == t]
        cat = catalogue[catalogue["Dataset"] == d]
        groups = sorted(cat["L2"].unique())
        _, tr, te = next(mm.splits(rs, d))
        model = mm.MarkModel(tr, cat, scales[d])
        rng = np.random.default_rng(11)
        gen = [model.sample(rng) for _ in range(mm.N_GEN)]
        s_tr, s_te, s_gen = (mm.summary(x, groups) for x in (tr, te, gen))

        ax = axes[0, j]
        top = int(max(s_te["n2"].max(), s_tr["n2"].max(), np.percentile(s_gen["n2"], 99)))
        bins = np.arange(1, top + 2)
        width = 0.28
        for k, (s, c, lab) in enumerate(((s_tr, C_TRAIN, "real, training"),
                                         (s_te, C_TEST, "real, held out"),
                                         (s_gen, C_GEN, "generated"))):
            h = np.array([np.mean(s["n2"] == b) for b in bins[:-1]])
            ax.bar(bins[:-1] + (k - 1) * width, h, width=width, color=c, label=lab)
        ax.set_title(f"{d}\n{t} ({len(tr)} train, {len(te)} test)", fontsize=9)
        ax.set_xlabel("groups touched per incident", fontsize=8)
        if j == 0:
            ax.set_ylabel("share of incidents", fontsize=8)
        ax.tick_params(labelsize=7)
        if len(bins) > 12:
            ax.set_xticks(bins[:-1][::max(1, len(bins) // 6)])

        ax = axes[1, j]
        ax.plot([0, 1], [0, 1], color="#cccccc", lw=1, zorder=0)
        ax.scatter(s_te["touch"], s_tr["touch"], s=14, color=C_TRAIN, label="real, training")
        ax.scatter(s_te["touch"], s_gen["touch"], s=14, color=C_GEN, label="generated")
        lim = max(0.05, float(max(s_te["touch"].max(), s_gen["touch"].max(), s_tr["touch"].max())) * 1.08)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("group touch rate, held out", fontsize=8)
        if j == 0:
            ax.set_ylabel("group touch rate, model or training", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7, frameon=False)
    axes[1, 0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    out = os.path.join(mm.OUT, "fig_marks_heldout.png")
    fig.savefig(out, dpi=160)
    print("saved", out)
    write_sample(recs, catalogue, scales)


def write_sample(recs, catalogue, scales, n=100):
    """Channel-level table of incidents generated from the models fitted on all
    incidents of ESA mission 1, one row per lit channel."""
    rows = []
    d = "ESA mission 1"
    cat = catalogue[catalogue["Dataset"] == d]
    for t in ("Anomaly", "Rare Event"):
        rs = [r for r in recs if r["Dataset"] == d and r["Type"] == t]
        model = mm.MarkModel(rs, cat, scales[d])
        where = {c: (u, g) for u in model.groups_in for g in model.groups_in[u] for c in model.channels[g]}
        rng = np.random.default_rng(23 if t == "Anomaly" else 29)
        for i in range(n):
            s = model.sample(rng)
            for k, (c, lag) in enumerate(s["lags"]):
                u, g = where[c]
                rows.append({"Type": t, "Incident": i + 1, "Incident duration (s)": s["D"],
                             "Starting subsystem": s["start"], "Subsystem": u, "Group": g,
                             "Channel": c, "Lag (s)": lag,
                             "Channel duration (s)": s["frac"][k] * (s["D"] - lag)})
    out = os.path.join(mm.OUT, "generated_sample_esa_mission1.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
    print("saved", out, len(rows), "rows")


if __name__ == "__main__":
    main()
