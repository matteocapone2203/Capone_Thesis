"""
Window discriminators and downstream test for the hybrid layer with matched
channel pairing and interval durations kept in samples (streams of
hybrid_streams_samples.py).

Runs the modes of window_eval.py with one generated source next to the real
fitting half. Outputs go to hybrid/results/samples_eval with the file names of
window_eval.py, so earlier outputs are kept.

Usage: python window_eval_samples.py rf|tstr|cnn
"""
import os
import sys

import window_eval as W

SRC = W.OUT
_generated = W.generated


if __name__ == "__main__":
    W.OUT = os.path.join(SRC, "samples_eval")
    os.makedirs(W.OUT, exist_ok=True)
    W.LAYERS = {"stream, hybrid plan, matched pairing, durations in samples": "hybrid_samples"}

    def generated(layer):
        """Generated windows read from the stream folder of this layer."""
        out, W.OUT = W.OUT, SRC
        try:
            return _generated(layer)
        finally:
            W.OUT = out

    W.generated = generated
    {"rf": W.rf, "cnn": W.cnn, "tstr": W.tstr}[sys.argv[1]]()
