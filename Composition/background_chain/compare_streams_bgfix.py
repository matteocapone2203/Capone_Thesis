"""
Stream statistics of the streams with the corrected background of
stream_background.py and stream_background_copied.py against the streams they
replace (generated marks, beta-duration variant; hybrid layer with copied
marks), for each Simulink day run available.

Reads hybrid_stream_table_<layer><tag>.csv (ratio = W1 of the stream against the
real held-out half over W1 of the real fitting half against the held-out half),
as generated_stream/compare_streams.py does, and writes one table with a column
per layer and day.

Output (new name): background_chain/results/stream_comparison_bgfix.csv

Usage: python compare_streams_bgfix.py
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
OUT = os.path.join(HERE, "results")
DAYS = {"day 1": "", "day 2": "_day_seed2", "day 3": "_day_seed3"}
LAYERS = {"copied marks": (os.path.join(BS, "hybrid", "results"), "hybrid_samples"),
          "generated marks": (os.path.join(BS, "generated_stream", "results"), "generated_marks_betad"),
          "generated marks, corrected background": (os.path.join(OUT, "streams"), "generated_marks_betad_bgfix"),
          "copied marks, corrected background": (os.path.join(OUT, "streams"), "hybrid_samples_bgfix")}


def main():
    """Collect the stream statistics of each layer and day into one comparison table."""
    cols = {}
    for day, tag in DAYS.items():
        for name, (folder, layer) in LAYERS.items():
            f = os.path.join(folder, f"hybrid_stream_table_{layer}{tag}.csv")
            if not os.path.exists(f):
                continue
            t = pd.read_csv(f)
            t = t[t.generator.str.startswith("stream")].set_index("statistic").ratio
            cols[(name, day)] = t
    d = pd.DataFrame(cols)
    d.columns = pd.MultiIndex.from_tuples(d.columns, names=["layer", "day"])
    d.loc["mean of ratios"] = d.mean()
    d.loc["log-mean of ratios"] = np.exp(np.log(d.iloc[:-1]).mean())
    d.to_csv(os.path.join(OUT, "stream_comparison_bgfix.csv"), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(d.round(2).to_string())


if __name__ == "__main__":
    main()
