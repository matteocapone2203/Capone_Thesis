"""
Streams of the frozen timing plans with fault segments from fresh pools.

Everything is the frozen configuration (generated_stream/stream_samples.py:
frozen plans and mappings, corrected background, pairing, stretching and
chaining of the segments) except the pool each class draws from. Split s takes
the fresh pool sampled with seed 100 + s (fresh_pools.py, same model, sampler
and guidance as the pools in use) instead of the pool in use with seed s. The
comparison with the evaluated streams therefore isolates the effect of new
segments of the same generator.

The frozen plan files are only read; outputs take new names in
frozen_generator/results/streams: hybrid_stream_*_<LAYER><day tag>.*

Usage: python stream_fresh.py [smoke] [run.mat]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
sys.path.insert(0, BS)
import stream_background as SB  # noqa: E402

PREFIX = "generated_samples"
LAYER = "generated_marks_samples_bgfix_freshpool"
POOLS = os.path.join(HERE, "pools_fresh")
OFFSET = 100
OUT = os.path.join(HERE, "results", "streams")


def fresh_path(cname, seed):
    """Path of the fresh pool of one class and seed."""
    return os.path.join(POOLS, f"pool_{cname}_{OFFSET + seed}.npy")


if __name__ == "__main__":
    import adopted as A
    for c in ("Anomalies", "Rare_Events", "Comm_Gaps"):
        for s in range(3):
            assert os.path.exists(fresh_path(c, s)), fresh_path(c, s)
    A.pool_path = fresh_path
    os.makedirs(OUT, exist_ok=True)
    SB.OUT = OUT
    SB.GS.PREFIX = PREFIX
    SB.HS.OUT = OUT
    SB.HS.hybrid_tasks = SB.GS.generated_tasks
    SB.HS.init = SB.init
    args = sys.argv[1:]
    smoke = bool(args) and args[0] == "smoke"
    args = args[1:] if smoke else args
    SB.HS.main(LAYER, args[0] if args else SB.SC.RUN, smoke)
