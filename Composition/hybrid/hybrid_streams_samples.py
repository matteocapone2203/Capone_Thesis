"""
Streams of the hybrid layer with matched channel pairing and interval durations
kept in samples.

Runs hybrid_streams.main with the plans and mappings written by
hybrid_events_samples.py (hybrid_plan_samples_seed<s>.csv,
hybrid_mapping_samples_seed<s>.csv). The layer name "hybrid_samples" gives new
output names (hybrid_stream_*_hybrid_samples<tag>), so earlier outputs are kept.

Usage: python hybrid_streams_samples.py [run.mat]
"""
import os
import sys

import pandas as pd

import hybrid_streams as HS

EP = HS.EP


def samples_tasks(seed, ref, fit, starts):
    """Channel tasks of the streams built from the plan with durations in samples."""
    plan = pd.read_csv(os.path.join(HS.OUT, f"hybrid_plan_samples_seed{seed}.csv"))
    partner = pd.read_csv(os.path.join(HS.OUT, f"hybrid_mapping_samples_seed{seed}.csv")).set_index("channel").source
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
    HS.hybrid_tasks = samples_tasks
    args = sys.argv[1:]
    HS.main("hybrid_samples", args[0] if args else HS.SC.RUN)
