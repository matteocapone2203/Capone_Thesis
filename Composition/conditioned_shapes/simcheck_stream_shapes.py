"""
Exact Python-Simulink check of the acquisition chain on the streams with the
shapes of the plan-conditioned generator (stream_shapes.py, seed 0, day run 1).

The window selection, composition and comparison are those of
hybrid/simcheck_hybrid_samples_exact.py (windows whose chain has no random
stage, interior windows holding an interval end and nominal windows); only the
interval shapes are replaced by those of stream_shapes.conditioned_builder.

New names: simulink/io_<TAG>.mat, simulink/py_<TAG>.npz,
simulink/out_<TAG>.mat, conditioned_shapes/results/simcheck_<TAG>.json and
simcheck_<TAG>_counts.json.

Usage: python simcheck_stream_shapes.py export <model tag>
       (MATLAB, folder simulink) run_tc_chain('io_<TAG>.mat', 'out_<TAG>.mat')
       python simcheck_stream_shapes.py compare
"""
import builtins
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hybrid"))
import simcheck_hybrid_samples_exact as SE  # noqa: E402
import stream_shapes as SS  # noqa: E402

TAG = "chk_condshape"
OUT = os.path.join(HERE, "results")


def _open(path, *a, **k):
    """Writes of the wrapped modules go to new names in conditioned_shapes/results."""
    path = str(path)
    mode = a[0] if a else k.get("mode", "r")
    if "w" in mode or "a" in mode:
        base = os.path.basename(path)
        if base == "simcheck_hybrid_samples_exact_counts.json":
            path = os.path.join(OUT, f"simcheck_{TAG}_counts.json")
        elif base == "simcheck_hybrid.json":
            path = os.path.join(OUT, f"simcheck_{TAG}.json")
        else:
            raise RuntimeError(f"unexpected write {path}")
        if os.path.exists(path):
            raise RuntimeError(f"{path} exists")
    return builtins.open(path, *a, **k)


def export(model_tag):
    """Export the stream windows for the Simulink check; refuses to overwrite earlier exports."""
    for name in (f"io_{TAG}.mat", f"py_{TAG}.npz"):
        if os.path.exists(os.path.join(SE.SH.SIM, name)):
            raise SystemExit(f"{name} exists")
    SE.TAG = TAG
    SE.open = _open
    SE.SC.build_shapes = SS.conditioned_builder(model_tag)
    SE.export()


def compare():
    """Compare the Python and Simulink stream windows."""
    SE.SH.TAG = TAG
    SE.SH.open = _open
    SE.SH.compare()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "export":
        export(sys.argv[2])
    else:
        compare()
