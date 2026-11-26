"""
Single held-out measure of the streams with the distance gain and the range saturation
(stream_distgain.py), next to the streams with copied marks on the corrected background
and with the generated marks on the background in use (slow-part gain 0.5).

Same real windows, forests and downstream test as slowgain_eval.py and limiter_eval.py;
only the list of layers and the output folder change. This is the third use of the
held-out half (after the slow-part gain and the residual limiter).

Usage: python distgain_eval.py rf|tstr [day tag]
Outputs (new names): improve_data/results/renorm_distgain/day<n>/window_eval_*.csv
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import renorm_eval as R  # noqa: E402

W = R.W
R.OUT = os.path.join(HERE, "results", "renorm_distgain")
R.DIRS["improve"] = os.path.join(HERE, "results", "streams")
R.LAYERS = {
    "stream, copied marks, corrected background": ("bgfix", "hybrid_samples_bgfix", True),
    "stream, generated marks in samples, slow-part gain": ("improve", "generated_marks_samples_slowgain", True),
    "stream, generated marks in samples, distance gain and range saturation":
        ("improve", "generated_marks_samples_distgain", True),
}

if __name__ == "__main__":
    mode = sys.argv[1]
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    W.OUT = os.path.join(R.OUT, R.DAYS[tag])
    os.makedirs(W.OUT, exist_ok=True)
    R.configure(tag)
    {"rf": W.rf, "tstr": W.tstr}[mode]()
