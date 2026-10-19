"""
Final compositions at the guidance scales not adopted for each class (default protocol).

ESA classes: acquisition chain with the resampled noise (TCSn); NASA classes:
paired background (N3p), segments of the official model. The segment pools at
the other scales are those sampled by gen_guidance.py (cache/gpools); the
values at the adopted scale are those of exp10_noise and exp7_nasa_outside.

Usage: python exp16_guidance_final.py <scale>
"""
import os
import sys

GS = sys.argv[1]
os.environ["TC_GS"] = GS
os.environ["NT_GS"] = GS

import exp10_noise  # noqa: E402,F401  (registers TCSn)
import exp7_nasa_outside  # noqa: E402,F401  (registers N3p)
import nasa_eval as NE  # noqa: E402
import tc_eval as E  # noqa: E402

ADOPTED = {"Bias": 2.0, "Drifting": 1.0, "Erratic_Behavior": 1.5, "Spikes": 1.5, "Anomalies": 1.0, "Rare_Events": 2.0}

if __name__ == "__main__":
    g = float(GS)
    esa = [c for c in ("Anomalies", "Rare_Events") if ADOPTED[c] != g]
    nasa = [c for c in ("Bias", "Drifting", "Erratic_Behavior", "Spikes") if ADOPTED[c] != g]
    tag = f"exp16_guidance_g{g:g}"
    if esa:
        E.run(esa, ["TCSn"], tag, save_examples=False)
    if nasa:
        NE.run(nasa, ["N3p"], tag)
