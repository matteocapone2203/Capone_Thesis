"""
Sliding-window detector of hybrid_streams on the streams of the incident plans
with generated marks, next to the real halves, the renewal layer and the hybrid
layer with copied marks (matched pairing, durations in samples).

Same detector, same statistics and same ratios as hybrid/detector_samples.py;
only the list of stream files changes. An optional day tag (for example
_day_seed2) selects the streams of another Simulink day run.

The event-wise metrics of the ESA Anomaly Detection Benchmark (event recall,
corrected precision, corrected F0.5, alarming precision) are added at window
resolution, with counts summed over channels, for comparison with the values
published for Mission 1.

Outputs (new names): generated_stream/results/generated_detector_table<tag>.csv,
generated_stream/results/generated_detector_distances<tag>.csv,
generated_stream/results/generated_detector_channels<tag>.csv,
generated_stream/results/generated_detector_esa_metrics<tag>.csv

Once the streams of the beta-duration variant (generated_marks_betad) exist they
are added as a further source and the outputs carry "_variants" before the tag.

Usage: python detector_generated.py [day tag]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "hybrid"))
import hybrid_streams as HS  # noqa: E402

EP, HYBRID_OUT, LONGRUN = HS.EP, HS.OUT, HS.LONGRUN
OUT = os.path.join(HERE, "results")


def runs(x):
    """Start and end indices of the runs of true values."""
    e = np.flatnonzero(np.diff(np.r_[0, x.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def esa_metrics(score, lab, z, tol):
    """Event-wise metrics of the ESA Anomaly Detection Benchmark at window resolution.

    True positive event: a labeled run with an alarm inside it (tolerance `tol`
    windows). False positive event: an alarm run that touches no labeled run.
    Corrected precision: TP/(TP+FP) times the share of nominal windows without
    alarm. Alarming precision: TP/(TP + redundant alarm runs on detected events).
    """
    al = score > z
    lr, ar = runs(lab), runs(al)
    near = np.zeros(len(lab), bool)
    for a, b in lr:
        near[max(0, a - tol):b + tol] = True
    tp, red = 0, 0
    for a, b in lr:
        k = sum(1 for c, d in ar if c < b + tol and d > a - tol)
        tp += k > 0
        red += max(k - 1, 0)
    fp = sum(1 for c, d in ar if not near[c:d].any())
    nom = ~lab
    tnr = float((~al[nom]).mean()) if nom.any() else np.nan
    return dict(events=len(lr), tp_e=tp, fp_e=fp, redundant=red, tnr=tnr)


def esa_scores(d):
    """Event-wise recall, corrected precision, corrected F0.5 and alarming precision from summed counts."""
    tp, fp, n, red = d.tp_e.sum(), d.fp_e.sum(), d.events.sum(), d.redundant.sum()
    rec = tp / n if n else np.nan
    pc = tp / (tp + fp) * d.tnr.mean() if tp + fp else np.nan
    f05 = 1.25 * pc * rec / (0.25 * pc + rec) if pc + rec > 0 else 0.0
    return pd.Series(dict(event_recall=rec, corrected_precision=pc, corrected_F05=f05,
                          alarming_precision=tp / (tp + red) if tp + red else np.nan,
                          events=n, false_alarm_runs=fp))


def main(tag=""):
    """Run the sliding-window detector on the streams and compare its timing metrics with the real ones."""
    import timing_metrics as TM
    ch, starts, events = EP.load()
    names = np.unique(ch.index.values)
    half = set(np.random.default_rng(0).choice(names, len(names) // 2, replace=False))
    fit = [c for c in names if c not in half]
    p = pd.read_csv(os.path.join(LONGRUN, "cache", "real_M1_params.csv"), usecols=["channel", "start"] + TM.FEATURES)
    prm = {c: d.sort_values("start") for c, d in p.groupby("channel")}
    zr = np.load(os.path.join(HYBRID_OUT, "hybrid_stream_channels_renewal.npz"))
    ref = sorted({k.split("__")[0] for k in zr.keys()})
    assert set(ref) == half
    sources = {"real (held-out half)": {c: zr[f"{c}__real"] for c in ref}, "real (other half)": {}}
    for c in fit:
        d = prm[c]
        sources["real (other half)"][c] = np.column_stack([d[TM.FEATURES].values, EP.window_view(starts[c], *events[c])[0]])
    files = {"stream, renewal layer": os.path.join(HYBRID_OUT, f"hybrid_stream_channels_renewal{tag}.npz"),
             "stream, copied marks": os.path.join(HYBRID_OUT, f"hybrid_stream_channels_hybrid_samples{tag}.npz"),
             "stream, generated marks": os.path.join(OUT, f"hybrid_stream_channels_generated_marks_synced{tag}.npz"),
             "stream, generated marks, beta durations":
                 os.path.join(OUT, f"hybrid_stream_channels_generated_marks_betad{tag}.npz")}
    # With the beta-duration streams present the outputs take new names; the earlier ones are kept.
    if os.path.exists(files["stream, generated marks, beta durations"]):
        tag = "_variants" + tag
    for name, f in files.items():
        if not os.path.exists(f):
            print(f"missing, skipped: {os.path.basename(f)}", flush=True)
            continue
        z = np.load(f)
        sources[name] = {c: z[f"{c}__stream"] for c in ref}
    rows, gaps = [], {}
    for name, chans in sources.items():
        gaps[name] = []
        for c, A in chans.items():
            F, lab = np.nan_to_num(A[:, :len(TM.FEATURES)]), A[:, len(TM.FEATURES)] < EP.NOMINAL
            score, _ = TM.detect(F)
            met, ia = TM.detector_metrics(score, lab, TM.Z)
            rows.append(dict(source=name, channel=c, **met, **esa_metrics(score, lab, TM.Z, TM.TOL)))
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
    es = d.groupby("source").apply(esa_scores)
    d.to_csv(os.path.join(OUT, f"generated_detector_channels{tag}.csv"), index=False)
    t.to_csv(os.path.join(OUT, f"generated_detector_table{tag}.csv"))
    dt.to_csv(os.path.join(OUT, f"generated_detector_distances{tag}.csv"))
    es.to_csv(os.path.join(OUT, f"generated_detector_esa_metrics{tag}.csv"))
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())
    print(es.round(3).to_string())
    print(dt[[k for k in dt.columns if k.startswith("ratio")]].round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
