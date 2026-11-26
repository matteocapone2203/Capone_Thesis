"""
Sliding-window detector of hybrid_streams.detector on the streams of the
hybrid layer with matched channel pairing and interval durations kept in
samples, next to the real halves, the renewal layer and the two earlier
hybrid variants.

Outputs (new names): hybrid/results/hybrid_samples_detector_table.csv,
hybrid/results/hybrid_samples_detector_distances.csv

Usage: python detector_samples.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

import hybrid_streams as HS

EP, OUT, LONGRUN = HS.EP, HS.OUT, HS.LONGRUN


def main():
    """Run the sliding-window detector on the streams with durations in samples."""
    import timing_metrics as TM
    ch, starts, events = EP.load()
    names = np.unique(ch.index.values)
    half = set(np.random.default_rng(0).choice(names, len(names) // 2, replace=False))
    fit = [c for c in names if c not in half]
    p = pd.read_csv(os.path.join(LONGRUN, "cache", "real_M1_params.csv"), usecols=["channel", "start"] + TM.FEATURES)
    prm = {c: d.sort_values("start") for c, d in p.groupby("channel")}
    zr = np.load(os.path.join(OUT, "hybrid_stream_channels_renewal.npz"))
    ref = sorted({k.split("__")[0] for k in zr.keys()})
    assert set(ref) == half
    sources = {"real (held-out half)": {c: zr[f"{c}__real"] for c in ref}, "real (other half)": {}}
    for c in fit:
        d = prm[c]
        sources["real (other half)"][c] = np.column_stack([d[TM.FEATURES].values, EP.window_view(starts[c], *events[c])[0]])
    files = {"stream, renewal layer": "hybrid_stream_channels_renewal.npz",
             "stream, hybrid layer": "hybrid_stream_channels_hybrid.npz",
             "stream, hybrid layer, matched pairing": "hybrid_stream_channels_hybrid_matched.npz",
             "stream, hybrid layer, matched pairing, durations in samples": "hybrid_stream_channels_hybrid_samples.npz"}
    for name, f in files.items():
        z = np.load(os.path.join(OUT, f))
        sources[name] = {c: z[f"{c}__stream"] for c in ref}
    rows, gaps = [], {}
    for name, chans in sources.items():
        gaps[name] = []
        for c, A in chans.items():
            F, lab = np.nan_to_num(A[:, :len(TM.FEATURES)]), A[:, len(TM.FEATURES)] < EP.NOMINAL
            score, _ = TM.detect(F)
            met, ia = TM.detector_metrics(score, lab, TM.Z)
            rows.append(dict(source=name, channel=c, **met))
            gaps[name] += ia
        print(f"detector: {name} done", flush=True)
    d = pd.DataFrame(rows)
    keys = ["alarm_share", "precision", "recall", "F1", "runs_detected", "delay", "labeled_share"]
    t = d.groupby("source")[keys].median()
    ref_rows = d[d.source == "real (held-out half)"]
    dist_rows = []
    for name in sources:
        x = d[d.source == name]
        r = {"source": name}
        for k in ["alarm_share", "F1", "recall", "precision", "runs_detected", "labeled_share"]:
            a, b = x[k].dropna().values, ref_rows[k].dropna().values
            r[f"W1 {k}"] = wasserstein_distance(a, b) if len(a) and len(b) else np.nan
        r["W1 inter-alarm"] = wasserstein_distance(gaps[name], gaps["real (held-out half)"]) if gaps[name] else np.nan
        dist_rows.append(r)
    dt = pd.DataFrame(dist_rows).set_index("source")
    base = dt.loc["real (other half)"]
    for k in list(dt.columns):
        dt[k.replace("W1", "ratio")] = dt[k] / base[k]
    t.to_csv(os.path.join(OUT, "hybrid_samples_detector_table.csv"))
    dt.to_csv(os.path.join(OUT, "hybrid_samples_detector_distances.csv"))
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())
    print(dt[[k for k in dt.columns if k.startswith("ratio")]].round(2).to_string())


if __name__ == "__main__":
    main()
