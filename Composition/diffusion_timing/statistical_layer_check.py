r"""Checks behind the reading of the comparison with the statistical layer (step 4).

  1. Median gap of the statistical layer in Kelmarsh, NOAA, ESA and BGL: per system, real test gaps,
     training mean gap used by the fit and generated gaps, grouped by the origin of the mean gap.
  2. Copied share: share of real test incidents whose level-1 set, level-2 set and pair occur in the
     training incidents of the same system (NASA, BGL, ESA).
  3. Level-1 groups per incident in the training and test periods (RflyMAD, ALFA, CATS).

Output: statistical_layer\step4_check_log.txt (never overwritten).

Usage:
    python statistical_layer_check.py
"""
import os

import numpy as np
import pandas as pd

import statistical_layer_compare as sc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "statistical_layer")
DAY = 86400.0


def wgeo(x, w):
    """Weighted geometric mean."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    return float(10 ** (np.sum(np.log10(x) * w) / np.sum(w)))


def main():
    """Checks behind the reading of the comparison, written to a log file."""
    path = os.path.join(OUT, "step4_check_log.txt")
    if os.path.exists(path):
        raise FileExistsError(path)
    lines = []

    def log(msg):
        """Print a line and keep it for the log file."""
        print(msg, flush=True)
        lines.append(str(msg))

    pd.set_option("display.width", 250)
    real = sc.load_real()
    fit = pd.read_csv(os.path.join(OUT, "stat_fit_timing.csv")).set_index("System")
    stat = pd.concat([pd.read_csv(os.path.join(OUT, f"generated_stat_seed{s}.csv"), usecols=["System", "Gap (s)"])
                      for s in sc.SEEDS])
    stat_gaps = {s: d["Gap (s)"].to_numpy(float) for s, d in stat.groupby("System")}

    log("1. Gaps of the statistical layer, three seeds pooled (days)")
    for source in ("Kelmarsh", "NOAA", "ESA", "BGL"):
        rows = []
        for s, r in real.items():
            if r["source"] != source or not r["usable"] or len(r["test"]["gaps"]) < sc.MIN_GAPS:
                continue
            gr = r["test"]["gaps"] / DAY
            gs = stat_gaps.get(s, np.array([])) / DAY
            gs = gs[np.isfinite(gs)]
            if len(gs) < sc.MIN_GAPS:
                continue
            rows.append({"System": s, "Real test incidents": r["n"], "Real median": np.median(gr),
                         "Real mean": gr.mean(), "Real CV": gr.std() / gr.mean(),
                         "Generated median": np.median(gs), "Generated mean": gs.mean(),
                         "Generated CV": gs.std() / gs.mean(), "Training mean gap": fit.loc[s, "Mean gap (days)"],
                         "Mean gap from": fit.loc[s, "Mean gap from"]})
        d = pd.DataFrame(rows)
        log(f"\n{source}: {len(d)} systems with at least {sc.MIN_GAPS} real and generated gaps")
        if len(d) <= 10:
            log(d.drop(columns="Mean gap from").round(3).to_string(index=False))
        for key, dd in d.groupby("Mean gap from"):
            w = dd["Real test incidents"]
            log(f"  mean gap from '{key}': systems {len(dd)}, real test incidents {int(w.sum())}")
            log(f"    weighted geometric mean of medians: real {wgeo(dd['Real median'], w):.3f}, "
                f"generated {wgeo(dd['Generated median'], w):.3f}")
            log(f"    weighted mean gap: real test {np.average(dd['Real mean'], weights=w):.3f}, "
                f"training {np.average(dd['Training mean gap'], weights=w):.3f}, "
                f"generated {np.average(dd['Generated mean'], weights=w):.3f}")
            log(f"    median over systems of median gap over mean gap: real {np.median(dd['Real median'] / dd['Real mean']):.3f}, "
                f"generated {np.median(dd['Generated median'] / dd['Generated mean']):.3f}")

    log("\n2. Real test incidents whose sets occur in the training incidents of the same system")
    for source in ("NASA", "BGL", "ESA"):
        n = a = b = c = 0
        for s, r in real.items():
            if r["source"] != source:
                continue
            tr = r["train sets"]
            l1, l2 = {m[0] for m in tr}, {m[1] for m in tr}
            for m in r["test"]["marks"]:
                n += 1
                a += m[0] in l1
                b += m[1] in l2
                c += m in tr
        log(f"  {source}: incidents {n}, level-1 set seen {a / n:.3f}, level-2 set seen {b / n:.3f}, pair seen {c / n:.3f}")

    log("\n3. Level-1 groups per incident, training and test periods")
    inc = pd.read_csv(os.path.join(sc.DATA, "incidents.csv"), low_memory=False)
    inc = inc[inc["Default training set"].astype(bool)]
    for source in ("RflyMAD", "ALFA", "CATS"):
        d = inc[inc["Source"] == source]
        parts = []
        for split in ("train", "test"):
            v = d.loc[d["Split"] == split, "Groups level 1"].to_numpy(float)
            parts.append(f"{split} {v.mean():.3f} (one group {np.mean(v == 1):.3f}, incidents {len(v)})")
        log(f"  {source}: " + ", ".join(parts))

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
