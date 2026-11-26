"""
Earlier stream-window scores (one normalization on the stream windows) next to
the re-measured scores of renorm_eval.py (matched normalization).

Outputs (new names): background_chain/results/renorm/summary_rf.csv,
summary_tstr.csv, summary_splits.csv, summary_cnn.csv (when the CNN outputs exist)

Usage: python renorm_summary.py
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
NEW = os.path.join(HERE, "results", "renorm")
HY = os.path.join(BS, "hybrid", "results")
GS = os.path.join(BS, "generated_stream", "results")
CS = os.path.join(BS, "conditioned_shapes", "results", "window_eval_plan_shapes_v1")
NF = os.path.join(HERE, "results")
DAYS = {"day1": "", "day2": "_day_seed2", "day3": "_day_seed3"}


def old_sources(day):
    """(folder, source name in the old file, source name in the new files) of the earlier evaluations."""
    tag = DAYS[day]
    out = []
    if day == "day1":
        out += [(HY, "stream, channel renewal", "stream, channel renewal"),
                (HY, "stream, hybrid incident plan", "stream, hybrid incident plan"),
                (os.path.join(HY, "matched_eval"), "stream, hybrid plan, matched pairing",
                 "stream, hybrid plan, matched pairing"),
                (CS, "stream, conditioned shapes", "stream, conditioned shapes"),
                (CS, "stream, shapes in use at the source amplitude", "stream, shapes in use at the source amplitude")]
    else:
        d = os.path.join(HY, "tstr_days", "day_" + day[-1])
        out += [(d, s, s) for s in ("stream, channel renewal", "stream, hybrid incident plan",
                                    "stream, hybrid plan, matched pairing")]
    out += [(os.path.join(GS, "eval" + tag), "stream, copied marks", "stream, copied marks"),
            (os.path.join(GS, "eval" + tag), "stream, generated marks",
             "stream, generated marks, synchronized durations"),
            (os.path.join(GS, "eval_betad" + tag), "stream, generated marks", "stream, generated marks")]
    return out


def old_frame(fname):
    """Earlier scores of a result file over the three days."""
    rows = []
    for day in DAYS:
        for folder, old, new in old_sources(day):
            f = os.path.join(folder, fname)
            if not os.path.exists(f):
                continue
            d = pd.read_csv(f)
            d = d[d.source == old].assign(source=new, day=day)
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


def new_frame(fname):
    """New scores with matched normalization of a result file over the three days."""
    rows = []
    for day in DAYS:
        f = os.path.join(NEW, day, fname)
        if os.path.exists(f):
            rows.append(pd.read_csv(f).assign(day=day))
    return pd.concat(rows, ignore_index=True) if rows else None


def table(fname, keys, metrics):
    """Table of earlier and new scores side by side for the given keys and metrics."""
    old, new = old_frame(fname), new_frame(fname)
    if new is None:
        return None
    o = old.groupby(keys + ["day"])[metrics].mean().reset_index()
    n = new.groupby(keys + ["day"])[metrics].mean().reset_index()
    m = n.merge(o, on=keys + ["day"], how="left", suffixes=("_new", "_old"))
    out = []
    for k, g in m.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        row = dict(zip(keys, k))
        for met in metrics:
            d1 = g[g.day == "day1"]
            row[f"{met} old day1"] = d1[f"{met}_old"].mean() if len(d1) else float("nan")
            row[f"{met} new day1"] = d1[f"{met}_new"].mean() if len(d1) else float("nan")
            both = g.dropna(subset=[f"{met}_old"])
            row[f"{met} days"] = len(g)
            row[f"{met} new mean"] = g[f"{met}_new"].mean()
            row[f"{met} old mean (days with old value)"] = both[f"{met}_old"].mean() if len(both) else float("nan")
            row[f"{met} new mean (same days)"] = both[f"{met}_new"].mean() if len(both) else float("nan")
            row[f"{met} days with old value"] = len(both)
        out.append(row)
    return pd.DataFrame(out)


def main():
    """Print and write the comparison tables of the earlier and the matched normalization."""
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    rf = table("window_eval_rf.csv", ["group", "source"], ["disc"])
    rf.to_csv(os.path.join(NEW, "summary_rf.csv"), index=False)
    print(rf.round(3).to_string(index=False))
    ts = table("window_eval_tstr_rf.csv", ["source"], ["balanced_accuracy", "AUC"])
    ts.to_csv(os.path.join(NEW, "summary_tstr.csv"), index=False)
    print(ts.round(3).to_string(index=False))
    o = pd.read_csv(os.path.join(HY, "tstr_splits", "tstr_splits_summary.csv"))
    n = pd.read_csv(os.path.join(NEW, "tstr_splits_summary.csv"))
    cols = ["source", "balanced_accuracy mean", "balanced_accuracy std", "AUC mean", "AUC std"]
    sp = n[cols].merge(o[cols], on="source", suffixes=(" new", " old"))
    sp.to_csv(os.path.join(NEW, "summary_splits.csv"), index=False)
    print(sp.round(3).to_string(index=False))
    if os.path.exists(os.path.join(NEW, "day1", "window_eval_cnn.csv")):
        rows = []
        for folder, old, new in old_sources("day1"):
            f = os.path.join(folder, "window_eval_cnn.csv")
            if os.path.exists(f):
                d = pd.read_csv(f)
                rows.append(d[d.source == old].assign(source=new))
        f = os.path.join(HY, "samples_eval", "window_eval_cnn.csv")
        d = pd.read_csv(f)
        rows.append(d[d.source == "stream, hybrid plan, matched pairing, durations in samples"]
                    .assign(source="stream, copied marks"))
        old = pd.concat(rows).groupby(["group", "source"]).disc.mean().rename("disc old")
        new = pd.read_csv(os.path.join(NEW, "day1", "window_eval_cnn.csv"))
        new = new.groupby(["group", "source"]).disc.agg(["mean", "count"]).rename(
            columns={"mean": "disc new", "count": "seeds new"})
        cn = new.join(old, how="left").reset_index()
        cn.to_csv(os.path.join(NEW, "summary_cnn.csv"), index=False)
        print(cn.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
