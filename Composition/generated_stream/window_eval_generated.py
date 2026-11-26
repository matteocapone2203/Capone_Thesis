"""
Window discriminators and downstream test for the streams of the incident plans
with generated marks, next to the hybrid layer with copied marks.

Runs the modes of hybrid/window_eval.py with two generated sources next to the
real fitting half:
  stream, copied marks       hybrid layer with matched pairing and durations in
                             samples (windows in hybrid/results)
  stream, generated marks    plans of generated_plan.py, shared-repeats variant
                             (windows in generated_stream/results)
An optional day tag (for example _day_seed2) selects the streams of another
Simulink day run for both sources.

Outputs (new names): generated_stream/results/eval<tag>/window_eval_rf.csv,
window_eval_tstr_rf.csv, window_eval_cnn.csv, window_eval_real_index.csv

With --layer (for example generated_marks_betad) another plan variant takes the
place of the shared-repeats one; its outputs go to results/eval_<variant><tag>.

Usage: python window_eval_generated.py [--layer generated_marks_synced] rf|tstr|cnn [day tag]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "hybrid"))
import window_eval as W  # noqa: E402

HYBRID_OUT = W.OUT
OWN_OUT = os.path.join(HERE, "results")
LAYER = "generated_marks_synced"
_generated = W.generated


def generated(layer):
    """Windows of one generated layer, read from the folder of that layer."""
    out = W.OUT
    W.OUT = OWN_OUT if layer.startswith(LAYER) else HYBRID_OUT
    try:
        return _generated(layer)
    finally:
        W.OUT = out


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--layer"]:
        LAYER, args = args[1], args[2:]
    mode = args[0]
    tag = args[1] if len(args) > 1 else ""
    # Layers other than the shared-repeats one write in their own folder, e.g. eval_betad_day_seed2.
    sub = "" if LAYER == "generated_marks_synced" else LAYER[len("generated_marks"):]
    W.OUT = os.path.join(OWN_OUT, "eval" + sub + tag)
    os.makedirs(W.OUT, exist_ok=True)
    W.LAYERS = {"stream, copied marks": "hybrid_samples" + tag,
                "stream, generated marks": LAYER + tag}
    W.generated = generated
    {"rf": W.rf, "cnn": W.cnn, "tstr": W.tstr}[mode]()
