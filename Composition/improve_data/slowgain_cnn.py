"""
Convolutional discriminator on day 1 for the streams with generated marks in
samples, with and without the gain on the Simulink slow part.

Same network, seeds and windows as background_chain/renorm_eval.py cnn; as there,
the real source is left out (its score is the same for every layer). Groups:
windows without fault and windows with fault.

Usage: python slowgain_cnn.py
Output (new name): improve_data/results/renorm_slowgain/day1/window_eval_cnn.csv
"""
import os

import slowgain_eval as SE

R, W = SE.R, SE.W
NAMES = ["stream, generated marks in samples, corrected background",
         "stream, generated marks in samples, slow-part gain"]

if __name__ == "__main__":
    W.OUT = os.path.join(R.OUT, R.DAYS[""])
    os.makedirs(W.OUT, exist_ok=True)
    R.configure("", NAMES)
    W.GROUPS = ["nominal", "labeled"]
    _sets = W.sets

    def sets():
        """Real and generated window sets without the other real half."""
        real, sources = _sets()
        sources.pop("real (other half)")
        return real, sources

    W.sets = sets
    W.cnn()
