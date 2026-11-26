"""
Evaluation of the frozen streams with fault segments from fresh pools.

Same real windows, second normalization, forests, downstream test and CNN as
generated_stream/samples_eval.py; the layers are the frozen streams (generated marks
in samples, corrected background, pools in use) and the same streams with the
segments of the fresh pools (stream_fresh.py). Only the pool changes between the two,
so any difference measures the effect of new segments of the same generator.

Usage: python fresh_eval.py rf|tstr|cnn [day tag]
Outputs (new names): frozen_generator/results/renorm_fresh/day<n>/window_eval_*.csv
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import renorm_eval as R  # noqa: E402

W = R.W
R.OUT = os.path.join(HERE, "results", "renorm_fresh")
R.DIRS["fresh"] = os.path.join(HERE, "results", "streams")
R.LAYERS = {
    "stream, generated marks in samples, corrected background": ("bgfix", "generated_marks_samples_bgfix", True),
    "stream, same, segments from fresh pools": ("fresh", "generated_marks_samples_bgfix_freshpool", True),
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
