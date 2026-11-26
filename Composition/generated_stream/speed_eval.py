"""
Matched-normalization evaluation of the streams in which the channel choice
follows the incident duration (stream_speed.py), next to the streams with copied
marks and with the generated marks in use (durations in samples) on the same
corrected background.

Same real windows, forests and downstream test as samples_eval.py; only the list
of layers and the output folder change.

Usage: python speed_eval.py rf|tstr [day tag]
Outputs (new names): generated_stream/results/renorm_speed/day<n>/window_eval_*.csv
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import renorm_eval as R  # noqa: E402

W = R.W
R.OUT = os.path.join(HERE, "results", "renorm_speed")
R.LAYERS = {
    "stream, copied marks, corrected background": ("bgfix", "hybrid_samples_bgfix", True),
    "stream, generated marks in samples, corrected background": ("bgfix", "generated_marks_samples_bgfix", True),
    "stream, generated marks with channel speed, corrected background": ("bgfix", "generated_marks_speed_bgfix",
                                                                         True),
}

if __name__ == "__main__":
    mode = sys.argv[1]
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    W.OUT = os.path.join(R.OUT, R.DAYS[tag])
    os.makedirs(W.OUT, exist_ok=True)
    R.configure(tag)
    {"rf": W.rf, "tstr": W.tstr}[mode]()
