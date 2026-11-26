"""
Streams of the incident plans with generated marks.

Runs hybrid/hybrid_streams.main with the plans and mappings written by
generated_plan.py. Background (Simulink day run), shapes (generator in use at
source amplitude) and statistics are those of the hybrid layer; only the plan
reader and the output folder change. The layer name "generated_marks" gives
the output names hybrid_stream_*_generated_marks<tag> in generated_stream/results.

The plan variant is chosen with --prefix (the output prefix of generated_plan.py,
default "generated_synced"); the layer name is the prefix with "generated" replaced
by "generated_marks", so that each variant writes its own stream files.

Usage: python generated_streams.py [--prefix generated_synced] [run.mat]
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "hybrid"))
import hybrid_streams as HS  # noqa: E402

EP = HS.EP
OUT = os.path.join(HERE, "results")
PREFIX = "generated_synced"


def generated_tasks(seed, ref, fit, starts):
    """Channel tasks of the streams built from the generated incident plan of one seed."""
    plan = pd.read_csv(os.path.join(OUT, f"{PREFIX}_plan_seed{seed}.csv"))
    partner = pd.read_csv(os.path.join(OUT, f"{PREFIX}_mapping_seed{seed}.csv")).set_index("channel").source
    tasks = []
    for i, c in enumerate(ref):
        p = plan[plan.channel == c].sort_values("u0")
        src = partner[c]
        assert (p.source == src).all(), c
        tasks.append(dict(channel=c, source=src, fit=list(fit), starts=starts[c],
                          cat=p.cat.map(EP.CATS.index).values.astype(int), u0=p.u0.values, u1=p.u1.values,
                          src=p.position.values.astype(int), seed=seed, key=i))
    return tasks


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--prefix"]:
        PREFIX, args = args[1], args[2:]
    HS.OUT = OUT
    HS.hybrid_tasks = generated_tasks
    HS.main("generated_marks" + PREFIX[len("generated"):], args[0] if args else HS.SC.RUN)
