"""
Sliding-window detector and labeled-window share on the streams with the
corrected background: copied marks, generated marks with beta durations and
generated marks with durations in samples (stream_samples.py).

Same detector, statistics and event-wise metrics of the ESA Anomaly Detection
Benchmark as detector_generated.py; only the list of stream files changes (all
three from background_chain/results/streams).

Outputs (new names): generated_stream/results/detector_samples_table<tag>.csv,
detector_samples_esa_metrics<tag>.csv, detector_samples_channels<tag>.csv

Usage: python detector_samples.py [day tag]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import detector_generated as DG  # noqa: E402

EP, LONGRUN, HYBRID_OUT = DG.EP, DG.LONGRUN, DG.HYBRID_OUT
STREAMS = os.path.join(BS, "background_chain", "results", "streams")
LAYERS = {"stream, copied marks": "hybrid_samples_bgfix",
          "stream, generated marks, beta durations": "generated_marks_betad_bgfix",
          "stream, generated marks, durations in samples": "generated_marks_samples_bgfix"}


def main(tag=""):
    """Run the sliding-window detector and measure the labeled-window share of the streams."""
    import timing_metrics as TM
    ch, starts, events = EP.load()
    names = np.unique(ch.index.values)
    half = set(np.random.default_rng(0).choice(names, len(names) // 2, replace=False))
    zr = np.load(os.path.join(HYBRID_OUT, "hybrid_stream_channels_renewal.npz"))
    ref = sorted({k.split("__")[0] for k in zr.keys()})
    assert set(ref) == half
    sources = {"real (held-out half)": {c: zr[f"{c}__real"] for c in ref}}
    for name, layer in LAYERS.items():
        z = np.load(os.path.join(STREAMS, f"hybrid_stream_channels_{layer}{tag}.npz"))
        sources[name] = {c: z[f"{c}__stream"] for c in ref}
    rows = []
    for name, chans in sources.items():
        for c, A in chans.items():
            F, lab = np.nan_to_num(A[:, :len(TM.FEATURES)]), A[:, len(TM.FEATURES)] < EP.NOMINAL
            score, _ = TM.detect(F)
            met, _ = TM.detector_metrics(score, lab, TM.Z)
            rows.append(dict(source=name, channel=c, windows=len(lab), labeled=int(lab.sum()), **met,
                             **DG.esa_metrics(score, lab, TM.Z, TM.TOL)))
        print(f"detector: {name} done", flush=True)
    d = pd.DataFrame(rows)
    keys = ["alarm_share", "precision", "recall", "F1", "labeled_share"]
    t = d.groupby("source", sort=False)[keys].median()
    t["pooled_labeled_share"] = d.groupby("source", sort=False).apply(lambda x: x.labeled.sum() / x.windows.sum())
    es = d.groupby("source", sort=False).apply(DG.esa_scores)
    d.to_csv(os.path.join(HERE, "results", f"detector_samples_channels{tag}.csv"), index=False)
    t.to_csv(os.path.join(HERE, "results", f"detector_samples_table{tag}.csv"))
    es.to_csv(os.path.join(HERE, "results", f"detector_samples_esa_metrics{tag}.csv"))
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())
    print(es.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
