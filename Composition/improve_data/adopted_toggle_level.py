"""
Toggles on a fixed level in the long-stream background (adopted on 2026-11-16).

In the acquisition chain (tc_core.apply_texture) the relative toggle amplitude is
added on top of the calm noise, so that the toggled samples spread over as many
converter levels as the noise. In the real quantized windows the toggled samples
sit on one or two fixed far levels. With this change the toggled samples are set
to the centered moving mean of the signal before the toggles (SPAN samples) plus
the toggle amplitude; untoggled samples, absolute toggles, impulses, quantizer and
every random draw are unchanged. Everything else is the background of
adopted_slow_gain.py (gain 0.5 on the Simulink slow part).

Choice (fitting half only, clean arrangement of fitting_clean_chgrid.py, three
day runs, composition in use against this change):
  downstream AUC                 0.710 / 0.707 / 0.711  ->  0.718 / 0.710 / 0.716
  downstream balanced accuracy   0.648 / 0.638 / 0.654  ->  0.665 / 0.647 / 0.658
  forest score, no fault         0.290 / 0.294 / 0.293  ->  0.263 / 0.257 / 0.257
  forest score, with fault       0.258 / 0.262 / 0.257  ->  0.240 / 0.240 / 0.239
Nominal window medians on day 1 (real / in use / this change): standard deviation
0.149 / 0.119 / 0.138, 5-95 spread 0.375 / 0.317 / 0.364, isolated extremes
0.186 / 0.308 / 0.200, distinct levels 8 / 14 / 12.

Simulink check (results/simcheck_toggle_level/simcheck_toggle_level.json): model
tc_toggle_level_bg.slx (causal FIR moving mean on the padded part, delays and two
switches) on 21 owned parts of 8 streams, with up toggles and down toggles both
exercised; largest absolute difference 6.7e-15, relative to the range 2.0e-14.

Held-out half: not used; the downstream gain is below 0.02 and the held-out half
has already been measured three times.

Entry points: stream_toggle_level.py (evaluated streams, layer
generated_marks_samples_toglvl) and generate_toggle_level.py (dataset generation,
outputs in improve_data/output). stream_compose.py, tc_core.py, tc_chain.slx and
the frozen generator are not modified. The datasets already generated are not
regenerated.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GAIN = 0.5
SPAN = 201
LAYER = "generated_marks_samples_toglvl"
SIMULINK_MODEL = "tc_toggle_level_bg"
CHECK = os.path.join(HERE, "results", "simcheck_toggle_level", "simcheck_toggle_level.json")
CHOICE = [os.path.join(HERE, "results", "fitclean", f"fitclean_toglvl_day{d}_contrast.csv") for d in (1, 2, 3)]

if __name__ == "__main__":
    print("slow-part gain:", GAIN, "toggle moving-mean span:", SPAN)
    print("check file present:", os.path.exists(CHECK))
    print("choice files present:", all(os.path.exists(f) for f in CHOICE))
