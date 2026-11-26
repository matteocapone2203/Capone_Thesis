r"""Rank histograms of the coverage test (part 4): shape of the miss, control and rate decision.

Parts 1 to 3 (coverage_check.py, coverage_replay.py, coverage_cuts.py) counted how often the real test
period falls inside the band of 100 draws. This script reads their saved outputs and asks how the
real period misses: the histogram of the ranks of the real values among the draws is flat for a
calibrated generator, U-shaped when the draws are too narrow, tilted when they are shifted, and
hump-shaped when they are too wide. Nothing is generated or refitted, and no existing file is changed.

Settings read (all with 100 draws):
  statistical layer, 50% / 60% / 80%   statistical_layer\coverage_cuts\cut50, cut60, cut80
  statistical layer, 70%               statistical_layer\coverage (the split in use)
  training replay, 70%                 statistical_layer\coverage_replay

Ranks. Ties are frequent (counts and shares take few values), so each rank is randomized inside its
ties: with b draws below the real value, e draws equal and n draws, the rank is (b + W (e + 1)) / (n + 1)
with W uniform on [0, 1] and a fixed seed. It is uniform on [0, 1] when the real value is exchangeable
with the draws. Value ranks use the quantities of the value test; distance ranks compare the mean
distance of the real period to the draws with the mean distance of each draw to the other draws, as in
the distance test (a high distance rank means the real period is further from the draws than they are
from each other). The unrandomized rank (ties counted half) must reproduce the "Value rank" and
"Distance rank" columns of the saved summaries; the script stops otherwise.

Control. Each draw in turn is used in place of the real period and ranked among the other 99 draws,
for every quantity at once. The 100 control histograms keep the dependence between quantities and
the effect of ties, and give the noise band of a flat histogram with the same items: the 5% and 95%
quantiles of the count in each bin, of the mean rank and of the share of ranks in the two outer bins.

Shape label, fixed before the run, for every histogram (five bins of width 0.2):
  shifted, real above / below   mean rank above the 95% / below the 5% control quantile
  too narrow (U)                share in the two outer bins above the 95% control quantile
  too wide (hump)               share in the two outer bins below the 5% control quantile
  flat within noise             none of the above
Both a shift and a U can apply at once. Groups with fewer than 5 ranks are not labeled.

Rate decision, fixed before the run, for every source with dated incidents, on the value rank of the
mean count per 30 days at the four cuts of the statistical layer: a rate that changes in time is
indicated when the rank lies outside the 5% to 95% band in at least 2 of the 4 cuts and the four ranks
(cuts in increasing order) move in one direction only. Outside the band without a single direction
points to bursts or to one unusual test period rather than to a trend.

Outputs (folder statistical_layer\coverage_ranks, existing files are never overwritten):
  ranks_real.csv          one row per setting, source, quantity and kind: randomized rank of the real period
  ranks_histograms.csv    one row per setting, grouping, group and kind: bin counts, control band, label
  ranks_rate.csv          rate decision per source
  ranks_log.txt           printed output
  fig_rank_hist_family.png, fig_rank_hist_cuts.png   figures with English text

Usage:
    python coverage_ranks.py [--figures-only]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import coverage_check as cc  # noqa: E402
import coverage_read as cr  # noqa: E402

FIT = os.path.join(HERE, "statistical_layer")
OUT = os.path.join(FIT, "coverage_ranks")
SETTINGS = [
    ("statistical layer, 50%", os.path.join(FIT, "coverage_cuts", "cut50"), "coverage"),
    ("statistical layer, 60%", os.path.join(FIT, "coverage_cuts", "cut60"), "coverage"),
    ("statistical layer, 70%", os.path.join(FIT, "coverage"), "coverage"),
    ("statistical layer, 80%", os.path.join(FIT, "coverage_cuts", "cut80"), "coverage"),
    ("training replay, 70%", os.path.join(FIT, "coverage_replay"), "replay"),
]
CUT_SETTINGS = [s[0] for s in SETTINGS[:4]]
BINS = np.linspace(0.0, 1.0, 6)
MIN_ITEMS = 5
SEED = 20261122
TOL = 1e-9
RATE_QUANTITY = "Counts per 30 days, mean"


def randomized_rank(x, others, rng):
    """Randomized rank of a value among the draws, with ties broken uniformly."""
    others = others[np.isfinite(others)]
    n = len(others)
    if n == 0 or not np.isfinite(x):
        return np.nan, np.nan
    b = np.sum(others < x)
    e = np.sum(others == x)
    return (b + rng.uniform() * (e + 1)) / (n + 1), (b + 0.5 * e) / n


def load_setting(folder, prefix):
    """Values, references and summary of one coverage setting."""
    values = pd.read_csv(os.path.join(folder, f"{prefix}_values.csv"))
    refs = pd.read_csv(os.path.join(folder, f"{prefix}_references.csv"))
    summ = pd.read_csv(os.path.join(folder, f"{prefix}_summary.csv"))
    return values, refs, summ


def item_tables(values, refs):
    """Per (source, quantity): real value and the 100 draw values; real and draw mean distances."""
    val = {}
    for (source, q), d in values.groupby(["Source", "Quantity"], sort=False):
        if q in cc.SKIP or q in cc.DISTANCE_ONLY:
            continue
        d = d.sort_values("Seed")
        val[(source, q)] = (float(d["Real"].iloc[0]), d["Seed"].to_numpy(int), d["Generated"].to_numpy(float))
    dist = {}
    real_ref = refs[refs["Reference"] == "real"].set_index(["Source", "Quantity"])["Mean distance"]
    draw_ref = refs[refs["Reference"] != "real"].copy()
    # Draws are named "draw k" in the statistical layer and "version k" in the training replay.
    draw_ref["Seed"] = draw_ref["Reference"].str.extract(r"(\d+)$")[0].astype(int)
    for (source, q), d in draw_ref.groupby(["Source", "Quantity"], sort=False):
        if q in cc.SKIP or (source, q) not in real_ref.index:
            continue
        d = d.sort_values("Seed")
        dist[(source, q)] = (float(real_ref.loc[(source, q)]), d["Seed"].to_numpy(int), d["Mean distance"].to_numpy(float))
    return val, dist


def real_ranks(setting, val, dist, summ, rng):
    """Ranks of the real values and distances among the draws for one setting."""
    rows = []
    s_idx = summ.set_index(["Source", "Quantity"])
    for kind, table, col in (("value", val, "Value rank"), ("distance", dist, "Distance rank")):
        for (source, q), (x, _, g) in table.items():
            r, plain = randomized_rank(x, g, rng)
            if not np.isfinite(r):
                continue
            saved = s_idx.loc[(source, q), col] if (source, q) in s_idx.index else np.nan
            if not np.isfinite(saved) or abs(saved - plain) > TOL:
                raise RuntimeError(f"{setting}: {kind} rank of {source}, {q} differs from the summary "
                                   f"({plain} against {saved})")
            rows.append({"Setting": setting, "Source": source, "Quantity": q, "Family": cr.FAMILY[q],
                         "Kind": kind, "Rank": r, "Rank, ties half": plain})
    n_val = int(summ["Value test"].notna().sum())
    n_dist = int(summ["Distance test"].notna().sum())
    got = pd.DataFrame(rows)
    if (got["Kind"] == "value").sum() != n_val or (got["Kind"] == "distance").sum() != n_dist:
        raise RuntimeError(f"{setting}: item counts differ from the summary")
    return got


def control_ranks(setting, val, dist, rng):
    """Each draw in place of the real period, ranked among the other draws, all quantities at once."""
    rows = []
    for kind, table in (("value", val), ("distance", dist)):
        for (source, q), (_, seeds, g) in table.items():
            for j in range(len(g)):
                if not np.isfinite(g[j]):
                    continue
                r, _ = randomized_rank(g[j], np.delete(g, j), rng)
                rows.append((setting, source, q, cr.FAMILY[q], kind, int(seeds[j]), r))
    return pd.DataFrame(rows, columns=["Setting", "Source", "Quantity", "Family", "Kind", "Draw", "Rank"])


def hist_counts(r):
    """Counts of ranks in the histogram bins."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    c, _ = np.histogram(np.clip(r, 0.0, 1.0), BINS)
    return c


def describe(r):
    """Mean, spread and end-bin shares of a set of ranks."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if not len(r):
        return np.nan, np.nan
    c = hist_counts(r)
    return float(r.mean()), float((c[0] + c[-1]) / len(r))


def histograms(real, ctrl):
    """Rank histograms of the real data and of the control, per setting and grouping."""
    out = []
    groupings = [("all", None), ("family", "Family"), ("source", "Source")]
    for setting in real["Setting"].unique():
        for kind in ("value", "distance"):
            rr = real[(real["Setting"] == setting) & (real["Kind"] == kind)]
            cc_ = ctrl[(ctrl["Setting"] == setting) & (ctrl["Kind"] == kind)]
            for gname, col in groupings:
                keys = ["all"] if col is None else sorted(rr[col].unique())
                for k in keys:
                    r = rr if col is None else rr[rr[col] == k]
                    c = cc_ if col is None else cc_[cc_[col] == k]
                    items = set(zip(r["Source"], r["Quantity"]))
                    c = c[[p in items for p in zip(c["Source"], c["Quantity"])]]
                    counts = hist_counts(r["Rank"])
                    mean, outer = describe(r["Rank"])
                    per_draw = [(hist_counts(d["Rank"]), describe(d["Rank"])) for _, d in c.groupby("Draw")]
                    hc = np.array([p[0] for p in per_draw]) if per_draw else np.full((1, 5), np.nan)
                    dm = np.array([p[1][0] for p in per_draw]) if per_draw else np.array([np.nan])
                    do = np.array([p[1][1] for p in per_draw]) if per_draw else np.array([np.nan])
                    row = {"Setting": setting, "Kind": kind, "Grouping": gname, "Group": k, "Ranks": len(r)}
                    for i in range(5):
                        lab = f"{BINS[i]:.1f} to {BINS[i + 1]:.1f}"
                        row[f"Bin {lab}"] = int(counts[i])
                        row[f"Bin {lab}, control 5%"] = float(np.quantile(hc[:, i], 0.05))
                        row[f"Bin {lab}, control 95%"] = float(np.quantile(hc[:, i], 0.95))
                    row.update({"Mean rank": mean, "Mean rank, control 5%": float(np.quantile(dm, 0.05)),
                                "Mean rank, control 95%": float(np.quantile(dm, 0.95)),
                                "Outer share": outer, "Outer share, control 5%": float(np.quantile(do, 0.05)),
                                "Outer share, control 95%": float(np.quantile(do, 0.95)),
                                "Control mean rank, median": float(np.median(dm)),
                                "Control outer share, median": float(np.median(do))})
                    row["Shape"] = label(row)
                    out.append(row)
    return pd.DataFrame(out)


def label(row):
    """Shape label of a rank histogram: flat, U-shaped or one-sided."""
    if row["Ranks"] < MIN_ITEMS:
        return "too few ranks"
    parts = []
    if row["Mean rank"] > row["Mean rank, control 95%"]:
        parts.append("shifted, real above")
    elif row["Mean rank"] < row["Mean rank, control 5%"]:
        parts.append("shifted, real below")
    if row["Outer share"] > row["Outer share, control 95%"]:
        parts.append("too narrow (U)")
    elif row["Outer share"] < row["Outer share, control 5%"]:
        parts.append("too wide (hump)")
    return "; ".join(parts) if parts else "flat within noise"


def rate_decision(real):
    """Decision on the constant rate per source from the ranks of the rate quantity."""
    v = real[(real["Kind"] == "value") & (real["Quantity"] == RATE_QUANTITY) & real["Setting"].isin(CUT_SETTINGS)]
    rows = []
    for source, d in v.groupby("Source"):
        d = d.set_index("Setting").reindex(CUT_SETTINGS)
        r = d["Rank, ties half"].to_numpy(float)
        if np.isnan(r).any():
            rows.append({"Source": source, "Decision": "not decidable (missing cut)"})
            continue
        outside = int(np.sum((r < cc.LOW) | (r > cc.HIGH)))
        step = np.diff(r)
        one_dir = bool(np.all(step >= 0) or np.all(step <= 0))
        if outside >= 2 and one_dir:
            dec = "rate changing in time"
        elif outside >= 2:
            dec = "outside without a single direction"
        else:
            dec = "constant rate not rejected"
        row = {"Source": source}
        for s, x in zip(CUT_SETTINGS, r):
            row[f"Rank, {s.split(', ')[1]}"] = x
        row.update({"Cuts outside the band": outside, "One direction": one_dir, "Decision": dec})
        rows.append(row)
    return pd.DataFrame(rows)


def figures(hist, paths):
    """Draw the rank histogram figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, bar, band = "#1f2328", "#59636e", "#2f6fbf", "#c9ced6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted})
    centers = (BINS[:-1] + BINS[1:]) / 2
    labs = [f"Bin {BINS[i]:.1f} to {BINS[i + 1]:.1f}" for i in range(5)]

    def panel(ax, row, title):
        """Panel of the observed shares against the control band."""
        y = np.array([row[l] for l in labs], float)
        lo = np.array([row[f"{l}, control 5%"] for l in labs], float)
        hi = np.array([row[f"{l}, control 95%"] for l in labs], float)
        for c, a, b in zip(centers, lo, hi):
            ax.fill_between([c - 0.1, c + 0.1], a, b, color=band, lw=0, zorder=1)
        ax.bar(centers, y, width=0.2 - 0.012, color=bar, zorder=2)
        ax.axhline(row["Ranks"] / 5, color=muted, lw=1, ls="--", zorder=3)
        ax.set_xlim(0, 1)
        ax.set_xticks(BINS)
        ax.set_title(f"{title} ({row['Ranks']} ranks)", fontsize=9, color=ink)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # Durations and delays hold 4 to 10 ranks: too few for a readable histogram, reported in the tables only.
    fams = ["counts and timing", "groups"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    sel = hist[(hist["Setting"] == "statistical layer, 70%") & (hist["Grouping"] == "family")]
    for i, kind in enumerate(("value", "distance")):
        for j, f in enumerate(fams):
            r = sel[(sel["Kind"] == kind) & (sel["Group"] == f)]
            ax = axes[i, j]
            panel(ax, r.iloc[0], f"{f}")
            if j == 0:
                ax.set_ylabel(f"{kind} ranks: quantities")
            if i == 1:
                ax.set_xlabel("rank of the real test period")
    handles = [plt.Rectangle((0, 0), 1, 1, color=bar), plt.Rectangle((0, 0), 1, 1, color=band),
               plt.Line2D([0], [0], color=muted, ls="--")]
    fig.legend(handles, ["real test period", "5% to 95% range with a draw in place of the real period",
                         "flat histogram"], loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    fig.savefig(paths["fig_family"], dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(10.5, 4.8), constrained_layout=True)
    sel = hist[(hist["Grouping"] == "all") & hist["Setting"].isin(CUT_SETTINGS)]
    for i, kind in enumerate(("value", "distance")):
        for j, s in enumerate(CUT_SETTINGS):
            r = sel[(sel["Kind"] == kind) & (sel["Setting"] == s)].iloc[0]
            ax = axes[i, j]
            panel(ax, r, f"training share {s.split(', ')[1]}")
            if j == 0:
                ax.set_ylabel(f"{kind} ranks: quantities")
            if i == 1:
                ax.set_xlabel("rank of the real test period")
    fig.legend(handles, ["real test period", "5% to 95% range with a draw in place of the real period",
                         "flat histogram"], loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    fig.savefig(paths["fig_cuts"], dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    """Compute ranks, histograms, rate decision and figures of the coverage test."""
    os.makedirs(OUT, exist_ok=True)
    paths = {"real": os.path.join(OUT, "ranks_real.csv"), "hist": os.path.join(OUT, "ranks_histograms.csv"),
             "rate": os.path.join(OUT, "ranks_rate.csv"), "log": os.path.join(OUT, "ranks_log.txt"),
             "fig_family": os.path.join(OUT, "fig_rank_hist_family.png"),
             "fig_cuts": os.path.join(OUT, "fig_rank_hist_cuts.png")}
    figures_only = "--figures-only" in sys.argv
    check = [paths["fig_family"], paths["fig_cuts"]] if figures_only else list(paths.values())
    for p in check:
        if os.path.exists(p):
            raise FileExistsError(p)
    if figures_only:
        # Figures redrawn from the saved histogram table, without recomputing the ranks.
        figures(pd.read_csv(paths["hist"]), paths)
        return
    lines = []

    def log(msg):
        """Print a line and keep it for the log file."""
        print(msg, flush=True)
        lines.append(str(msg))

    rng = np.random.default_rng(SEED)
    reals, ctrls = [], []
    for setting, folder, prefix in SETTINGS:
        values, refs, summ = load_setting(folder, prefix)
        val, dist = item_tables(values, refs)
        r = real_ranks(setting, val, dist, summ, rng)
        c = control_ranks(setting, val, dist, rng)
        log(f"{setting}: value ranks {int((r['Kind'] == 'value').sum())}, distance ranks "
            f"{int((r['Kind'] == 'distance').sum())}, control ranks {len(c)}; ranks with ties half match the summary")
        reals.append(r)
        ctrls.append(c)
    real = pd.concat(reals, ignore_index=True)
    ctrl = pd.concat(ctrls, ignore_index=True)

    # The control must be flat: pooled over all draws its bins hold one fifth of the ranks each.
    for (setting, kind), d in ctrl.groupby(["Setting", "Kind"], sort=False):
        share = hist_counts(d["Rank"]) / len(d)
        log(f"control pooled, {setting}, {kind}: bin shares " + ", ".join(f"{x:.3f}" for x in share))
        if np.abs(share - 0.2).max() > 0.02:
            raise RuntimeError(f"control histogram not flat for {setting}, {kind}")

    hist = histograms(real, ctrl)
    rate = rate_decision(real)
    real.to_csv(paths["real"], index=False, encoding="utf-8", lineterminator="\n")
    hist.to_csv(paths["hist"], index=False, encoding="utf-8", lineterminator="\n")
    rate.to_csv(paths["rate"], index=False, encoding="utf-8", lineterminator="\n")
    figures(hist, paths)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 500)
    cols = ["Setting", "Kind", "Group", "Ranks"] + [f"Bin {BINS[i]:.1f} to {BINS[i + 1]:.1f}" for i in range(5)] + \
           ["Mean rank", "Mean rank, control 5%", "Mean rank, control 95%", "Outer share",
            "Outer share, control 5%", "Outer share, control 95%", "Shape"]
    for g in ("all", "family", "source"):
        log(f"\nHistograms, grouping {g}:")
        log(hist[hist["Grouping"] == g][cols].round(3).to_string(index=False))
    log("\nRate decision:")
    log(rate.round(3).to_string(index=False))
    with open(paths["log"], "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
