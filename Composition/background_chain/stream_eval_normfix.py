"""
Stream window evaluation of hybrid/window_eval.py with matched normalization.

The real dataset files are already min-max normalized once, (raw - min) /
max(raw range, 0.02); window_eval.real_windows normalizes them a second time
with the same floor. The stream windows saved by hybrid_streams.py are raw
stream windows normalized once. A real window therefore keeps a range below 1
only when its raw range is below 0.0004, a stream window whenever its raw range
is below 0.02, and the discriminators can separate the two sources by this
alone. Here the saved stream windows receive the same second normalization
(and the same float16 storage) as the real windows; since the saved windows
are exactly the first normalization of the raw stream windows, both sources
then follow the same path. Nothing else changes: same real windows, same
splits, same forest and same downstream test.

Sources: the real fitting half, the stream with copied marks (hybrid layer
with matched pairing and durations in samples) and the stream with generated
marks (beta-duration plan), for the three Simulink day runs.

With --bgfix a third source is added: the stream with generated marks and the
corrected background of stream_background.py (background_chain/results/streams);
outputs then go to background_chain/results/stream_normfix_bgfix<day tag>/.
With --both the stream with copied marks and the corrected background of
stream_background_copied.py is added as well; outputs then go to
background_chain/results/stream_normfix_both<day tag>/.

Outputs (new names): background_chain/results/stream_normfix<day tag>/
window_eval_rf.csv, window_eval_tstr_rf.csv, window_eval_real_index.csv

Usage: python stream_eval_normfix.py [--bgfix|--both] rf|tstr [day tag]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "hybrid"))
import window_eval as W  # noqa: E402

HYBRID_OUT = W.OUT
GEN_OUT = os.path.join(BS, "generated_stream", "results")
GEN_LAYER = "generated_marks_betad"
BGFIX_OUT = os.path.join(HERE, "results", "streams")
BGFIX_LAYER = GEN_LAYER + "_bgfix"
_generated = W.generated


def generated(layer):
    """Saved stream windows with the second normalization applied to the real windows."""
    out = W.OUT
    if "_bgfix" in layer:
        W.OUT = BGFIX_OUT
    else:
        W.OUT = GEN_OUT if layer.startswith(GEN_LAYER) else HYBRID_OUT
    try:
        X, y, chans = _generated(layer)
    finally:
        W.OUT = out
    X = X.astype(np.float64)
    lo = X.min(axis=1, keepdims=True)
    rng = np.maximum(np.ptp(X, axis=1, keepdims=True), W.FLOOR)
    X = ((X - lo) / rng).astype(np.float16).astype(np.float32)
    return X, y, chans


if __name__ == "__main__":
    args = sys.argv[1:]
    flag = args[0] if args[:1] in (["--bgfix"], ["--both"]) else ""
    args = args[1:] if flag else args
    mode = args[0]
    tag = args[1] if len(args) > 1 else ""
    W.OUT = os.path.join(HERE, "results", "stream_normfix" + flag.replace("--", "_") + tag)
    os.makedirs(W.OUT, exist_ok=True)
    W.LAYERS = {"stream, copied marks": "hybrid_samples" + tag,
                "stream, generated marks": GEN_LAYER + tag}
    if flag:
        W.LAYERS["stream, generated marks, corrected background"] = BGFIX_LAYER + tag
    if flag == "--both":
        W.LAYERS["stream, copied marks, corrected background"] = "hybrid_samples_bgfix" + tag
    W.generated = generated
    {"rf": W.rf, "tstr": W.tstr}[mode]()
