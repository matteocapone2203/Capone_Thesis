"""
Window discriminators and downstream test for the streams of stream_shapes.py
(conditioned shapes and the control layer with the shapes in use at the source
amplitude), next to the real fitting half.

Runs the modes of hybrid/window_eval.py unchanged; the generated windows are
read from conditioned_shapes/results/streams and the outputs, with the file
names of window_eval.py, go to conditioned_shapes/results/window_eval_<model
tag>.

Usage: python window_eval_stream_shapes.py rf|tstr|cnn <model tag>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "hybrid"))
import window_eval as W  # noqa: E402

STREAMS = os.path.join(HERE, "results", "streams")
_generated = W.generated


if __name__ == "__main__":
    mode, tag = sys.argv[1], sys.argv[2]
    W.OUT = os.path.join(HERE, "results", f"window_eval_{tag}")
    os.makedirs(W.OUT, exist_ok=True)
    W.LAYERS = {"stream, conditioned shapes": f"conditioned_{tag}",
                "stream, shapes in use at the source amplitude": "pool_amplitude"}

    def generated(layer):
        """Generated windows read from the stream folder of this layer."""
        out, W.OUT = W.OUT, STREAMS
        try:
            return _generated(layer)
        finally:
            W.OUT = out

    W.generated = generated
    {"rf": W.rf, "cnn": W.cnn, "tstr": W.tstr}[mode]()
