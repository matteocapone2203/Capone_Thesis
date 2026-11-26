"""
Long streams with the corrected background composed from a group-matched source
channel, with the placed incidents rescaled to that source.

Same plans, pairing, shapes and seeds as stream_background.py (generated marks)
and stream_background_copied.py (copied marks). Two things change:
  source   the background parameters come from a fitting channel of the same
           channel group of the mission channel table, else of the same
           subsystem and physical unit, else of the same flatness class, else
           any usable fitting channel (pool order of background_variants.py);
           the draw is fixed per seed and channel
  marks    the raw scale and signed steps of the placed intervals belong to the
           fitting partner of the plan; they are multiplied by the ratio of the
           median window scale of the new source to that of the partner
Down toggles, channel grid and shaping filter are those of stream_background.py;
the shaping filter is the one of the new source.

Outputs (new names, background_chain/results/streams):
hybrid_stream_*_generated_marks_betad_bggroup<day tag>.*
hybrid_stream_*_hybrid_samples_bggroup<day tag>.*

Usage: python stream_background_group.py generated|copied [smoke] [run.mat]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import stream_background as SB  # noqa: E402
import stream_background_copied as SBC  # noqa: E402

BV, SC, HS, GS = SB.BV, SB.SC, SB.HS, SB.GS
LAYERS = {"generated": "generated_marks_betad_bggroup", "copied": "hybrid_samples_bggroup"}
_M = {}


def group_source(task):
    """Fitting channel of the same group (then subsystem and unit, then flatness) drawn for the held-out channel."""
    c = task["channel"]
    usable = [u for u in task["fit"] if u in SC._G["src"]]
    table, flat = _M["table"], _M["flat"]
    pool = ([u for u in usable if table.Group[u] == table.Group[c]]
            or [u for u in usable if table.Subsystem[u] == table.Subsystem[c]
                and table["Physical Unit"][u] == table["Physical Unit"][c]]
            or [u for u in usable if flat.get(u, False) == flat.get(c, False)] or usable)
    rng = np.random.default_rng([int(task["seed"]), int(task["key"]), 95])
    return str(rng.choice(sorted(pool)))


def stream_group(task, rng):
    """stream_background.stream_bg with the group-matched source and rescaled marks."""
    partner = task["source"]
    new = group_source(task)
    ratio = float(np.median(SC._G["src"][new]["scale"]) / np.median(SC._G["src"][partner]["scale"]))
    # stream_bg reads the marks of t["source"]; the rescaled marks of the partner are stored under the new name.
    # A partner without real intervals has no marks and the plan places no interval on it.
    if partner in _M["marks"]:
        cat, sc, jl, jr = _M["marks"][partner]
        SC._G["marks"] = {new: (cat, sc * ratio, jl * ratio, jr * ratio)}
    else:
        SC._G["marks"] = {}
    t = dict(task)
    t["source"] = new
    return SB.stream_bg(t, rng)


def init(run_path):
    """Initialize the composition state and load the channel groups used to match the background source."""
    SB.init(run_path)
    _M["marks"] = dict(SC._G["marks"])
    _M["table"] = pd.read_csv(BV.CHANNELS).set_index("Channel")
    nom = SC.window_table()
    nom = nom[nom.label == "Nominal"]
    _M["flat"] = nom.groupby("channel")["std"].apply(lambda v: bool((v < 0.02).mean() > 0.5)).to_dict()
    SC.stream = stream_group


def source_table(seeds=range(3)):
    """Partner, group-matched source and scale ratio of every held-out channel (computed in the main process)."""
    init(SC.RUN)
    ch, starts, _ = HS.EP.load()
    names = np.unique(ch.index.values)
    rows = []
    for s in seeds:
        rs = np.random.default_rng(s)
        half = set(rs.choice(names, len(names) // 2, replace=False))
        ref = [c for c in names if c in half]
        fit = [c for c in names if c not in half]
        partner = pd.read_csv(os.path.join(SBC.HYBRID_OUT, f"hybrid_mapping_seed{s}.csv")).set_index("channel").source
        for i, c in enumerate(ref):
            t = dict(channel=c, fit=fit, seed=s, key=i)
            new = group_source(t)
            p = partner[c]
            tb = _M["table"]
            rows.append(dict(seed=s, channel=c, partner=p, source=new,
                             same_group_partner=bool(tb.Group[p] == tb.Group[c]),
                             same_group_source=bool(tb.Group[new] == tb.Group[c]),
                             scale_ratio=float(np.median(SC._G["src"][new]["scale"])
                                               / np.median(SC._G["src"][p]["scale"]))))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(SB.OUT, "group_sources.csv"), index=False)
    return d


if __name__ == "__main__":
    os.makedirs(SB.OUT, exist_ok=True)
    args = sys.argv[1:]
    mode = args.pop(0)
    if mode == "sources":
        d = source_table()
        print(d.groupby("seed")[["same_group_partner", "same_group_source"]].mean().round(3))
        print(d.scale_ratio.describe().round(3))
        sys.exit(0)
    HS.OUT = SB.OUT
    if mode == "generated":
        GS.PREFIX = SB.PREFIX
        HS.hybrid_tasks = GS.generated_tasks
    else:
        HS.hybrid_tasks = SBC.copied_tasks
    HS.init = init
    smoke = bool(args) and args[0] == "smoke"
    args = args[1:] if smoke else args
    HS.main(LAYERS[mode], args[0] if args else SC.RUN, smoke)
