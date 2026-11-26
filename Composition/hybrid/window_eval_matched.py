"""
Window discriminators and downstream test for the hybrid layer with matched
channel pairing (streams of hybrid_streams_matched.py).

Runs the modes of window_eval.py with one generated source, the matched
pairing, next to the real fitting half. Outputs go to
hybrid/results/matched_eval with the file names of window_eval.py, so the
outputs of the random pairing are kept.

Usage: python window_eval_matched.py rf|tstr|cnn
"""
import os
import sys

import window_eval as W

SRC = W.OUT
_generated = W.generated


if __name__ == "__main__":
    W.OUT = os.path.join(SRC, "matched_eval")
    os.makedirs(W.OUT, exist_ok=True)
    W.LAYERS = {"stream, hybrid plan, matched pairing": "hybrid_matched"}

    def generated(layer):
        """Generated windows read from the stream folder of this layer."""
        out, W.OUT = W.OUT, SRC
        try:
            return _generated(layer)
        finally:
            W.OUT = out

    W.generated = generated
    {"rf": W.rf, "cnn": W.cnn, "tstr": W.tstr}[sys.argv[1]]()
