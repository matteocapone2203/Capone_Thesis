"""
Matched-normalization evaluation of the streams with generated marks and
durations in samples (stream_samples.py), next to the streams with copied
marks and with the beta-duration generated marks on the same corrected
background.

Same real windows, forests, downstream test and CNN as
background_chain/renorm_eval.py; only the list of layers and the output folder
change.

Usage: python samples_eval.py rf|tstr|cnn [day tag]
Outputs (new names): generated_stream/results/renorm_samples/day<n>/window_eval_*.csv
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import renorm_eval as R  # noqa: E402

W = R.W
R.OUT = os.path.join(HERE, "results", "renorm_samples")
R.LAYERS = {
    "stream, copied marks, corrected background": ("bgfix", "hybrid_samples_bgfix", True),
    "stream, generated marks, corrected background": ("bgfix", "generated_marks_betad_bgfix", True),
    "stream, generated marks in samples, corrected background": ("bgfix", "generated_marks_samples_bgfix", True),
}

if __name__ == "__main__":
    mode = sys.argv[1]
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    W.OUT = os.path.join(R.OUT, R.DAYS[tag])
    os.makedirs(W.OUT, exist_ok=True)
    R.configure(tag)
    if mode == "cnn":
        _sets = W.sets

        def sets():
            """Real and generated window sets without the other real half."""
            real, sources = _sets()
            sources.pop("real (other half)")
            return real, sources

        W.sets = sets
        W.cnn()
    else:
        {"rf": W.rf, "tstr": W.tstr}[mode]()
