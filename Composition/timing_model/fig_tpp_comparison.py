"""
Comparison of the held-out log-likelihood per incident of the statistical
reference models (hawkes_model.py) and of the neural point-process models
(neural_tpp.py, neural_tpp_variants.py), one panel per ESA mission.

The value shown is the gain over the homogeneous Poisson model of the same
mission on the same test period (nats per incident, higher is better); for the
neural models the ensemble of the five training seeds is used.

Usage: python fig_tpp_comparison.py
Outputs: figures/fig_tpp_comparison.png, figures/tpp_comparison.csv
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
STAT = "#2a6f97"
NEUR = "#c8553d"


def table():
    """Held-out log likelihood per incident of the statistical and neural models in one table."""
    h = pd.read_csv(os.path.join(HERE, "hawkes", "test_likelihood.csv"))
    h["family"] = "Statistical"
    rows = [h[["mission", "model", "test_ll_per_event", "ks_incident", "family"]]]
    for sub in ("neural_tpp", "neural_tpp_variants"):
        d = pd.read_csv(os.path.join(HERE, sub, "test_likelihood.csv"))
        d = d[d.seed.astype(str) == "ensemble"].copy()
        d["family"] = "Neural"
        rows.append(d[["mission", "model", "test_ll_per_event", "ks_incident", "family"]])
    t = pd.concat(rows, ignore_index=True)
    pois = h[h.model == "Poisson"].set_index("mission").test_ll_per_event
    t["gain_vs_poisson"] = t.test_ll_per_event - t.mission.map(pois)
    return t


def figure(t):
    """Figure of the gain over the Poisson model per mission."""
    fig, axes = plt.subplots(3, 1, figsize=(8, 12), sharex=False)
    for ax, (m, g) in zip(axes, t.groupby("mission")):
        g = g.sort_values("gain_vs_poisson")
        y = range(len(g))
        col = [STAT if f == "Statistical" else NEUR for f in g.family]
        ax.hlines(list(y), 0, g.gain_vs_poisson, color="#bbbbbb", lw=1, zorder=1)
        ax.scatter(g.gain_vs_poisson, list(y), c=col, s=46, zorder=3, edgecolor="white", linewidth=1.5)
        ax.axvline(0, color="#888888", lw=0.8)
        ax.set_yticks(list(y))
        ax.set_yticklabels(g.model, fontsize=8)
        ax.set_title(f"ESA mission {m}", fontsize=10)
        ax.set_xlabel("Held-out log-likelihood gain over Poisson\n(nats per incident)", fontsize=8.5)
        ax.grid(axis="x", color="#eeeeee")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=STAT, label="Statistical (Hawkes family)"),
               plt.Line2D([], [], marker="o", ls="", color=NEUR, label="Neural (ensemble of five seeds)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(os.path.join(FIG, "fig_tpp_comparison.png"), dpi=160)


if __name__ == "__main__":
    t = table()
    t.to_csv(os.path.join(FIG, "tpp_comparison.csv"), index=False)
    print(t.sort_values(["mission", "gain_vs_poisson"]).to_string())
    figure(t)
