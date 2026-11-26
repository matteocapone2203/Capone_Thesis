"""
Gain on the Simulink slow part of the long-stream background (adopted on
2026-11-15).

The per-window background of stream_compose.background is
raw_min + scale * (level + slope * t + dev * unit(chunk)); the deviation term is
multiplied by GAIN, after the unit normalization and before the cross-fade, the
placed shapes and the acquisition chain. Everything else is the corrected
background of background_chain/adopted_stream_background.py.

Choice (fitting half only, chain_gain_choice.py): forest score on the windows
without fault, mean of the three day runs, 0.297 for gains 0.3, 0.4 and 0.5,
0.301 for 0.6, 0.313 for 0.7, 0.332 for 1.0; 0.5 is the tied value closest to
the Simulink signal.

Simulink check (results/simcheck_slowgain/simcheck_slowgain.json): gain model
tc_slowgain_bg.slx on 12 windows, largest absolute difference 0; chain copy
tc_chain_bg.slx on 30 owned parts, largest absolute difference 0; shaping filter
largest relative difference 1.8e-14.

Held-out measure, once (results/renorm_slowgain/summary_slowgain.csv), mean of
the three day runs: windows without fault 0.363 to 0.341, downstream balanced
accuracy 0.677 to 0.705, AUC 0.767 to 0.791; windows with fault unchanged.

Entry points: stream_slowgain.py (evaluated streams, layer
generated_marks_samples_slowgain) and generate_slowgain.py (dataset generation,
outputs in improve_data/output). stream_compose.py, stream_background.py and
the frozen generator are not modified.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GAIN = 0.5
LAYER = "generated_marks_samples_slowgain"
SIMULINK_MODEL = "tc_slowgain_bg"
CHECK = os.path.join(HERE, "results", "simcheck_slowgain", "simcheck_slowgain.json")
SUMMARY = os.path.join(HERE, "results", "renorm_slowgain", "summary_slowgain.csv")

if __name__ == "__main__":
    print("slow-part gain:", GAIN)
    print("check file present:", os.path.exists(CHECK))
    print("summary present:", os.path.exists(SUMMARY))
