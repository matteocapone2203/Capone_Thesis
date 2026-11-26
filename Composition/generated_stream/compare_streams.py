"""
Stream statistics of the hybrid layer with copied marks against the streams of
the incident plans with generated marks, for each Simulink day run available.

Reads hybrid_stream_table_<layer><tag>.csv (ratio = W1 of the stream against the
real held-out half over W1 of the real fitting half against the held-out half)
and writes one table with a column per layer and day.

Output (new name): generated_stream/results/generated_stream_comparison.csv, or
generated_stream_comparison_variants.csv once the streams of the beta-duration
variant (generated_marks_betad) exist.

Usage: python compare_streams.py
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
HYBRID_OUT = os.path.join(os.path.dirname(HERE), "hybrid", "results")
DAYS = {"day 1": "", "day 2": "_day_seed2", "day 3": "_day_seed3"}
LAYERS = {"copied marks": (HYBRID_OUT, "hybrid_samples"),
          "generated marks": (OUT, "generated_marks_synced"),
          "generated marks, beta durations": (OUT, "generated_marks_betad")}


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
    # The table with the beta-duration layer takes a new name; the earlier table is kept.
    name = "generated_stream_comparison_variants.csv" if "generated marks, beta durations" in d.columns.get_level_values(0) \
        else "generated_stream_comparison.csv"
    d.to_csv(os.path.join(OUT, name))
    pd.set_option("display.width", 250)
    print(d.round(2).to_string())


if __name__ == "__main__":
    main()
