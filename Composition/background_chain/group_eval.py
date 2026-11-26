"""
Matched-normalization evaluation of the streams with the group-matched source
(stream_background_group.py) next to the streams with the partner source on the
same corrected background (stream_background.py, stream_background_copied.py).

Same real windows, forests, downstream test and CNN as renorm_eval.py; only the
list of layers and the output folder change.

Usage: python group_eval.py rf|tstr|cnn [day tag]
Outputs (new names): background_chain/results/renorm_group/day<n>/window_eval_*.csv
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import renorm_eval as R  # noqa: E402

W = R.W
R.OUT = os.path.join(HERE, "results", "renorm_group")
R.LAYERS = {
    "stream, copied marks, corrected background": ("bgfix", "hybrid_samples_bgfix", True),
    "stream, generated marks, corrected background": ("bgfix", "generated_marks_betad_bgfix", True),
    "stream, copied marks, corrected background, group source": ("bgfix", "hybrid_samples_bggroup", True),
    "stream, generated marks, corrected background, group source": ("bgfix", "generated_marks_betad_bggroup", True),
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
