"""
Adopted event layer of the long streams (2026-11-12): incident plan with
pairing by length and durations in samples.

The variant is the one of hybrid_streams_samples.py: incidents of the hybrid
plan (onsets, channel sets, delays) with every channel paired to a fitting
partner of matched length and the interval durations kept in samples. On the
long streams it is used with the corrected background of
background_chain/adopted_stream_background.py, which gives the entry point
background_chain/stream_background_copied.py (layer hybrid_samples_bgfix).

Checks behind the adoption:
  Simulink   exact replay of 36 windows through the acquisition chain, maximum
             absolute difference 0
  downstream six channel splits, matched normalization: balanced accuracy
             0.615 against 0.603 of the channel renewal layer
  three days, corrected background, matched normalization: balanced accuracy
             0.669 and AUC 0.753 (real 0.732 and 0.819)

The existing scripts of the hybrid folder, adopted.py and stream_compose.py are
not modified; this module only records the choice and its entry points.

Usage: python adopted_incident_layer.py   prints the configuration
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)

PLAN = os.path.join(HERE, "results", "hybrid_plan_samples_seed{seed}.csv")
MAPPING = os.path.join(HERE, "results", "hybrid_mapping_samples_seed{seed}.csv")
TASKS = "hybrid_streams_samples.samples_tasks"
STREAM_ENTRY = os.path.join(BS, "background_chain", "stream_background_copied.py")
LAYER = "hybrid_samples_bgfix"
BACKGROUND = os.path.join(BS, "background_chain", "adopted_stream_background.py")

if __name__ == "__main__":
    for k in ("PLAN", "MAPPING", "TASKS", "STREAM_ENTRY", "LAYER", "BACKGROUND"):
        print(f"{k:12s} {globals()[k]}")
