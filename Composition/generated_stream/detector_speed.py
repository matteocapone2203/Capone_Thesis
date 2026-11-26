"""
Sliding-window detector and labeled-window share on the streams with the
corrected background: copied marks, generated marks in use (durations in
samples) and generated marks in which the channel choice follows the incident
duration (stream_speed.py).

Same detector and metrics as detector_samples.py; only the list of stream files
and the output names change.

Outputs (new names): generated_stream/results/detector_speed_table<tag>.csv,
detector_speed_esa_metrics<tag>.csv, detector_speed_channels<tag>.csv

Usage: python detector_speed.py [day tag]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import detector_samples as DS  # noqa: E402

DS.LAYERS = {"stream, copied marks": "hybrid_samples_bgfix",
             "stream, generated marks, durations in samples": "generated_marks_samples_bgfix",
             "stream, generated marks, channel speed": "generated_marks_speed_bgfix"}

_TO_CSV = {cls: cls.to_csv for cls in (DS.pd.DataFrame, DS.pd.Series)}


def renamed(cls):
    """to_csv of cls writing the detector tables under the detector_speed names."""
    def to_csv(self, path, *args, **kwargs):
        """Write the detector table under the name of this check."""
        if isinstance(path, str):
            path = path.replace("detector_samples_", "detector_speed_")
        return _TO_CSV[cls](self, path, *args, **kwargs)
    return to_csv


if __name__ == "__main__":
    for cls in _TO_CSV:
        cls.to_csv = renamed(cls)
    DS.main(sys.argv[1] if len(sys.argv) > 1 else "")
