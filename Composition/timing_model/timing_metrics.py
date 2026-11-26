"""
Timing metrics of the current event layer of the long synthetic streams,
against real ESA Mission 1 data.

Part 1, event lists. The generators of longrun/event_process.py (pooled
Poisson, channel renewal, block renewal, channel copy) are fitted on half of
the Mission 1 channels and drawn for every channel of the other half, with the
split, seeds and number of draws of that script. The channel renewal is the
layer used by the long streams. Every onset and end, in the window-sample
coordinate u of its channel, is mapped to absolute time with the window knots
of that channel (the inverse of the mapping of longrun/real_events.py), so a
synthetic sequence drawn for channel c is read on the time grid of c, as it
is in a stream. On the held-out half:

  inter-event time       log10 of the time between consecutive onsets (s)
  duration               log10 of the interval duration (s)
  rate                   onsets per 30 days, one value per channel
  dispersion             variance over mean of the onset counts in 30-day
                         blocks, one value per channel (1 for a Poisson
                         process, above 1 for clustered onsets)
  burstiness             (sd - mean) / (sd + mean) of the inter-event times,
                         one value per channel (0 for a Poisson process)
  memory                 correlation of consecutive log inter-event times,
                         one value per channel
  co-occurrence          share of onsets with an onset on another channel of
                         the same half within DELTA seconds, for each DELTA
  channels per burst     number of distinct channels with an onset within
                         DELTA seconds of each onset

Distances to the held-out half: Wasserstein-1 for distributions, absolute
difference for single values, divided by the distance between the two real
halves (ratio 1 = within the variability between real channels).

Time-rescaling test: under a renewal model with survival S of the
inter-event time, the values 1 - S(g) of the observed inter-event times g are
uniform (equivalently -log S(g) is exponential with rate 1). The real
held-out inter-event times are transformed with the survival of each model
fitted on the fitting half, and the Kolmogorov-Smirnov distance from the
uniform is computed on the pooled values and per channel, with the share of
channels where the test at the 5% level does not reject. Models: Poisson and
renewal in window samples (the current layer), Poisson and renewal in
seconds, and the renewal in seconds fitted on the held-out half itself
(in-sample floor). The renewal survival is the equal-weight mixture of the
empirical survivals of the channels, which is the marginal of the channel
renewal generator.

Part 2, signal. The long streams of longrun/stream_compose.py store, for
seed 0, the window descriptors (mean, std, range, lag-1 and lag-100
autocorrelation) and the labels of every held-out channel, for the real
windows, the streams on each long satellite run and the independent windows.
A sliding-window detector scores every window with the largest robust z-score
of its descriptors against the REF preceding windows (median and scaled
median absolute deviation) and raises an alarm above Z. On each channel:
alarm share, precision, recall and F1 against the labeled windows with a
tolerance of TOL windows, share of labeled runs with an alarm and the delay
of the first alarm, and the log10 of the windows between alarms. The real
fitting half of seed 0, with descriptors from longrun/cache/real_M1_params.csv
and the original labels, gives the real against real row.

Outputs (timing_model/timing_metrics):
  event_metrics_seeds.csv       distances per seed, generator and metric
  event_metrics_table.csv       mean distances and ratios
  event_metrics_values.csv      summary values per generator (medians, shares)
  rescaling_seeds.csv           time-rescaling distances per seed and model
  rescaling_table.csv           mean time-rescaling distances
  detector_channels.csv         detector metrics per channel and source
  detector_table.csv            pooled detector metrics, distances and ratios
  timing_metrics_run.log        printed output
Figure: timing_model/figures/fig_timing_metrics.png

Usage: python timing_metrics.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kstest, wasserstein_distance

HERE = os.path.dirname(os.path.abspath(__file__))
LONGRUN = os.path.join(os.path.dirname(HERE), "longrun")
sys.path.insert(0, LONGRUN)
import event_process as EP  # noqa: E402

OUT = os.path.join(HERE, "timing_metrics")
FIG = os.path.join(HERE, "figures")
MODELS = ["pooled Poisson", "channel renewal", "block renewal", "channel copy"]
DELTAS = (600.0, 3600.0)
BLOCK_DAYS = 30.0
MIN_GAPS = 5
FEATURES = ["mean", "std", "range", "acf1", "acf100"]
REF, Z, TOL, MIN_REF = 50, 4.0, 1, 20
Z_SENS = (3.0, 6.0)
RUNS = {"stream, satellite run 1": "stream_channels.npz",
        "stream, satellite run 2": "stream_channels_day_seed2.npz",
        "stream, satellite run 3": "stream_channels_day_seed3.npz"}


# ------------------------------------------------------------------------------------------- time axis

def knots():
    """Window knots (u, t) of every Mission 1 channel, as in longrun/real_events.py."""
    m = pd.read_csv(EP.META, usecols=["Channel", "Window", "StartTime", "EndTime", "StartSample", "EndSample"])
    # Seconds since the epoch, independent of the datetime resolution chosen by pandas.
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    sec = lambda s: (pd.to_datetime(s, utc=True, format="ISO8601") - epoch).dt.total_seconds().to_numpy()
    m["ts"], m["te"] = sec(m.StartTime), sec(m.EndTime)
    out = {}
    for ch, d in m.sort_values(["Channel", "Window"]).groupby("Channel"):
        kt = np.column_stack([d.ts.values, d.te.values]).ravel()
        ku = np.column_stack([d.StartSample.values - 1, d.EndSample.values - 1]).ravel().astype(float)
        o = np.argsort(kt, kind="stable")
        kt, ku = kt[o], ku[o]
        keep = np.r_[True, np.diff(kt) > 0]
        kt, ku = kt[keep], np.maximum.accumulate(ku[keep])
        keep = np.r_[True, np.diff(ku) > 0]
        out[ch] = (ku[keep], kt[keep])
    return out


def to_time(K, c, u):
    """Absolute time of a position in window units, by interpolation on the channel knots."""
    ku, kt = K[c]
    return np.interp(np.asarray(u, float), ku, kt)


# ---------------------------------------------------------------------------------- event-list metrics

def sequences(chans, events, K):
    """Onsets and ends in seconds per channel, sorted by onset."""
    out = {}
    for c in chans:
        cat, u0, u1 = events[c]
        o = np.argsort(u0, kind="stable")
        out[c] = (to_time(K, c, u0[o]), to_time(K, c, u1[o]), cat[o])
    return out


def per_channel(t0, span):
    """Rate, dispersion and burstiness of the event times of one channel."""
    g = np.diff(t0)
    rate = len(t0) / max(span, 1.0) * BLOCK_DAYS * 86400.0
    nb = int(span // (BLOCK_DAYS * 86400.0))
    disp = burst = mem = np.nan
    if nb >= 3:
        cnt = np.histogram(t0, bins=nb, range=(t0.min() if len(t0) else 0, (t0.min() if len(t0) else 0) + nb * BLOCK_DAYS * 86400.0))[0]
        if cnt.mean() > 0:
            disp = cnt.var() / cnt.mean()
    if len(g) >= MIN_GAPS:
        s, m = g.std(), g.mean()
        burst = (s - m) / (s + m) if s + m > 0 else np.nan
        lg = np.log10(1.0 + g)
        if lg[:-1].std() > 0 and lg[1:].std() > 0:
            mem = np.corrcoef(lg[:-1], lg[1:])[0, 1]
    return rate, disp, burst, mem


def cooccurrence(seq, delta):
    """Share of onsets with an onset on another channel within delta, and channels within delta per onset."""
    t = np.concatenate([v[0] for v in seq.values()])
    c = np.concatenate([np.full(len(v[0]), i) for i, v in enumerate(seq.values())])
    o = np.argsort(t, kind="stable")
    t, c = t[o], c[o]
    lo = np.searchsorted(t, t - delta, "left")
    hi = np.searchsorted(t, t + delta, "right")
    n_ch = np.array([len(np.unique(c[a:b])) for a, b in zip(lo, hi)])
    return (n_ch > 1).astype(float), n_ch.astype(float)


def metrics(seq, spans):
    """Timing metrics of a set of channel event sequences."""
    st = {"inter-event time": [], "duration": [], "rate": [], "dispersion": [], "burstiness": [], "memory": []}
    for c, (t0, t1, _) in seq.items():
        st["inter-event time"] += list(np.log10(1.0 + np.diff(t0)))
        st["duration"] += list(np.log10(1.0 + np.clip(t1 - t0, 0, None)))
        r, d, b, m = per_channel(t0, spans[c])
        st["rate"].append(r)
        st["dispersion"].append(d)
        st["burstiness"].append(b)
        st["memory"].append(m)
    for delta in DELTAS:
        share, n_ch = cooccurrence(seq, delta)
        st[f"co-occurrence {delta:.0f} s"] = share
        st[f"channels per burst {delta:.0f} s"] = n_ch
    return {k: np.asarray(v, float)[np.isfinite(np.asarray(v, float))] for k, v in st.items()}


def dist(a, b):
    """Wasserstein distance of each metric between two sets."""
    out = {}
    for k in a:
        x, y = a[k], b[k]
        if k.startswith("co-occurrence"):
            out[k] = abs(x.mean() - y.mean()) if len(x) and len(y) else np.nan
        else:
            out[k] = wasserstein_distance(x, y) if len(x) and len(y) else np.nan
    return out


def values(st):
    """Central value of each metric: mean for co-occurrence, median otherwise."""
    v = {}
    for k, x in st.items():
        v[k] = x.mean() if k.startswith("co-occurrence") else (np.median(x) if len(x) else np.nan)
    v["inter-event time"] = 10 ** v["inter-event time"] - 1.0
    v["duration"] = 10 ** v["duration"] - 1.0
    return v


# ------------------------------------------------------------------------------------------ rescaling

def mixture_cdf(gap_sets):
    """Equal-weight mixture of the empirical CDFs (mid-point convention) of several gap samples."""
    sets = [np.sort(g) for g in gap_sets if len(g)]

    def F(x):
        """Mid-rank empirical distribution function of a sample at the given values."""
        x = np.asarray(x, float)
        return np.mean([(np.searchsorted(s, x, "left") + np.searchsorted(s, x, "right")) / (2.0 * len(s)) for s in sets], 0)
    return F


def rescaling(test_gaps, F):
    """Pooled and per-channel KS distance of F(g) from the uniform; share of channels not rejected at 5%."""
    pooled = np.concatenate([F(g) for g in test_gaps.values() if len(g)])
    per = [kstest(F(g), "uniform") for g in test_gaps.values() if len(g) >= MIN_GAPS]
    return dict(pooled_KS=kstest(pooled, "uniform").statistic,
                channel_KS_median=float(np.median([p.statistic for p in per])),
                channels_not_rejected=float(np.mean([p.pvalue > 0.05 for p in per])),
                channels=len(per))


def rescaling_rows(seed, fit, ref, events, K, length):
    """Rescaling rows that compare gaps in window units and in seconds."""
    gu = {c: np.diff(np.sort(events[c][1])) for c in fit + ref}
    gs = {c: np.diff(np.sort(to_time(K, c, events[c][1]))) for c in fit + ref}
    lam_u = sum(len(events[c][1]) for c in fit) / sum(length[c] for c in fit)
    span_s = {c: K[c][1][-1] - K[c][1][0] for c in fit + ref}
    lam_s = sum(len(events[c][1]) for c in fit) / sum(span_s[c] for c in fit)
    models = {
        "Poisson in window samples": ({c: gu[c] for c in ref}, lambda g: 1.0 - np.exp(-lam_u * np.asarray(g, float))),
        "renewal in window samples (current layer)": ({c: gu[c] for c in ref}, mixture_cdf([gu[c] for c in fit])),
        "Poisson in seconds": ({c: gs[c] for c in ref}, lambda g: 1.0 - np.exp(-lam_s * np.asarray(g, float))),
        "renewal in seconds": ({c: gs[c] for c in ref}, mixture_cdf([gs[c] for c in fit])),
        "renewal in seconds, fitted on the held-out half (floor)": ({c: gs[c] for c in ref}, mixture_cdf([gs[c] for c in ref])),
    }
    return [dict(seed=seed, model=k, **rescaling(g, F)) for k, (g, F) in models.items()]


def event_part(log):
    """Timing metrics of the current event layer against the real ones."""
    ch, starts, events = EP.load()
    K = knots()
    names = np.unique(ch.index.values)
    spans = {c: K[c][1][-1] - K[c][1][0] for c in names}
    length = {c: float(ch.loc[c, "n_samples"]) for c in names}
    rows, vals, resc = [], [], []
    for s in EP.SEEDS:
        rs = np.random.default_rng(s)
        half = set(rs.choice(names, len(names) // 2, replace=False))
        ref = [c for c in names if c in half]
        fit = [c for c in names if c not in half]
        real_ref = metrics(sequences(ref, events, K), spans)
        real_fit = metrics(sequences(fit, events, K), spans)
        vals.append(dict(seed=s, generator="real (held-out half)", **values(real_ref)))
        vals.append(dict(seed=s, generator="real (other half)", **values(real_fit)))
        for k, v in dist(real_fit, real_ref).items():
            rows.append(dict(seed=s, generator="real (other half)", metric=k, W1=v))
        gen = EP.Generators(fit, ch, events)
        for mi, model in enumerate(MODELS):
            rng = np.random.default_rng(1000 * s + EP.MODELS.index(model))
            acc = []
            for _ in range(EP.N_DRAWS):
                syn = {c: gen.draw(model, rng, starts[c][-1] + EP.WINDOW) for c in ref}
                st = metrics(sequences(ref, syn, K), spans)
                acc.append((dist(st, real_ref), values(st)))
            for k in acc[0][0]:
                rows.append(dict(seed=s, generator=model, metric=k, W1=np.nanmean([a[0][k] for a in acc])))
            vals.append(dict(seed=s, generator=model, **{k: np.nanmean([a[1][k] for a in acc]) for k in acc[0][1]}))
        resc += rescaling_rows(s, fit, ref, events, K, length)
        log(f"event lists: seed {s} done")
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "event_metrics_seeds.csv"), index=False)
    m = r.groupby(["metric", "generator"]).W1.mean().reset_index()
    base = m[m.generator == "real (other half)"].set_index("metric").W1
    m["ratio"] = m.W1 / m.metric.map(base)
    m.to_csv(os.path.join(OUT, "event_metrics_table.csv"), index=False)
    v = pd.DataFrame(vals).groupby("generator").mean(numeric_only=True).drop(columns="seed")
    v.to_csv(os.path.join(OUT, "event_metrics_values.csv"))
    q = pd.DataFrame(resc)
    q.to_csv(os.path.join(OUT, "rescaling_seeds.csv"), index=False)
    qt = q.groupby("model")[["pooled_KS", "channel_KS_median", "channels_not_rejected", "channels"]].mean()
    qt.to_csv(os.path.join(OUT, "rescaling_table.csv"))
    log(m.pivot(index="metric", columns="generator", values="ratio").round(2).to_string())
    log(v.T.round(3).to_string())
    log(qt.round(3).to_string())
    return m, v, qt


# ------------------------------------------------------------------------------------------- detector

def detect(F, z=Z):
    """Score of a simple detector that compares each window with the earlier ones."""
    n = len(F)
    score = np.zeros(n)
    for k in range(MIN_REF, n):
        R = F[max(0, k - REF):k]
        med = np.median(R, 0)
        mad = 1.4826 * np.median(np.abs(R - med), 0)
        score[k] = np.max(np.abs(F[k] - med) / (mad + 1e-3))
    return score, score > z


def dilate(x, tol=TOL):
    """Extend each true value by the tolerance."""
    y = x.copy()
    for d in range(1, tol + 1):
        y[d:] |= x[:-d]
        y[:-d] |= x[d:]
    return y


def detector_metrics(score, lab, z):
    """Precision, recall and lag of the detector alarms against the labels."""
    al = score > z
    tp_a = (al & dilate(lab)).sum()
    tp_l = (lab & dilate(al)).sum()
    prec = tp_a / al.sum() if al.sum() else np.nan
    rec = tp_l / lab.sum() if lab.sum() else np.nan
    f1 = 2 * prec * rec / (prec + rec) if np.isfinite(prec) and np.isfinite(rec) and prec + rec > 0 else (0.0 if lab.sum() else np.nan)
    edges = np.flatnonzero(np.diff(np.r_[0, lab.astype(int), 0]))
    on, off = edges[::2], edges[1::2]
    hit, delay = [], []
    for a, b in zip(on, off):
        w = np.flatnonzero(al[max(0, a - TOL):b + TOL])
        hit.append(len(w) > 0)
        if len(w):
            delay.append(w[0] - min(TOL, a))
    ia = np.diff(np.flatnonzero(al))
    return dict(alarm_share=al.mean(), precision=prec, recall=rec, F1=f1,
                runs_detected=np.mean(hit) if hit else np.nan,
                delay=np.median(delay) if delay else np.nan,
                labeled_share=lab.mean()), list(np.log10(ia)) if len(ia) else []


def signal_part(log):
    """Detector metrics on real and generated streams."""
    ch, starts, events = EP.load()
    names = np.unique(ch.index.values)
    half = set(np.random.default_rng(0).choice(names, len(names) // 2, replace=False))
    fit = [c for c in names if c not in half]
    p = pd.read_csv(os.path.join(LONGRUN, "cache", "real_M1_params.csv"), usecols=["channel", "start"] + FEATURES)
    params = {c: d.sort_values("start") for c, d in p.groupby("channel")}
    sources = {}
    z0 = np.load(os.path.join(LONGRUN, "results", RUNS["stream, satellite run 1"]))
    ref = sorted({k.split("__")[0] for k in z0.keys()})
    assert set(ref) == half
    sources["real (held-out half)"] = {c: z0[f"{c}__real"] for c in ref}
    sources["real (other half)"] = {}
    for c in fit:
        d = params[c]
        assert np.array_equal(d.start.values.astype(float), starts[c]), c
        sources["real (other half)"][c] = np.column_stack([d[FEATURES].values, EP.window_view(starts[c], *events[c])[0]])
    for name, f in RUNS.items():
        z = np.load(os.path.join(LONGRUN, "results", f))
        sources[name] = {c: z[f"{c}__stream"] for c in ref}
    sources["independent windows, satellite run 1"] = {c: z0[f"{c}__independent"] for c in ref}
    rows, gaps = [], {}
    for name, chans in sources.items():
        gaps[name] = []
        for c, A in chans.items():
            F, lab = np.nan_to_num(A[:, :len(FEATURES)]), A[:, len(FEATURES)] < EP.NOMINAL
            score, _ = detect(F)
            for zz in (Z,) + Z_SENS:
                met, ia = detector_metrics(score, lab, zz)
                rows.append(dict(source=name, channel=c, z=zz, **met))
                if zz == Z:
                    gaps[name] += ia
        log(f"detector: {name} done")
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "detector_channels.csv"), index=False)
    keys = ["alarm_share", "precision", "recall", "F1", "runs_detected", "delay", "labeled_share"]
    t = d.groupby(["z", "source"])[keys].median()
    main = d[d.z == Z]
    ref_rows = main[main.source == "real (held-out half)"]
    dist_rows = []
    for name in sources:
        x = main[main.source == name]
        r = {"source": name}
        for k in ["alarm_share", "F1", "recall", "precision", "runs_detected"]:
            a, b = x[k].dropna().values, ref_rows[k].dropna().values
            r[f"W1 {k}"] = wasserstein_distance(a, b) if len(a) and len(b) else np.nan
        r["W1 inter-alarm"] = wasserstein_distance(gaps[name], gaps["real (held-out half)"]) if gaps[name] else np.nan
        dist_rows.append(r)
    dt = pd.DataFrame(dist_rows).set_index("source")
    base = dt.loc["real (other half)"]
    for k in list(dt.columns):
        dt[k.replace("W1", "ratio")] = dt[k] / base[k]
    t.to_csv(os.path.join(OUT, "detector_table.csv"))
    dt.to_csv(os.path.join(OUT, "detector_distances.csv"))
    log(t.round(3).to_string())
    log(dt.round(3).to_string())
    return t, dt


# ---------------------------------------------------------------------------------------------- figure

def figure(m, dt):
    """Figure of the timing metrics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ["inter-event time", "duration", "rate", "dispersion", "burstiness", "memory",
             "co-occurrence 600 s", "co-occurrence 3600 s", "channels per burst 600 s", "channels per burst 3600 s"]
    gens = [("channel renewal", "Current event layer (channel renewal)", "#2a6fdb"),
            ("pooled Poisson", "Pooled Poisson", "#e3a33b"),
            ("channel copy", "Shifted real channel (control)", "#7a7a7a")]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
    y = np.arange(len(order))
    h = 0.26
    for i, (g, lab, col) in enumerate(gens):
        r = m[m.generator == g].set_index("metric").ratio.reindex(order)
        ax[0].barh(y + (i - 1) * h, r.values, height=h * 0.9, color=col, label=lab)
    ax[0].axvline(1, color="#222", lw=1)
    ax[0].set_xscale("log")
    ax[0].set_yticks(y, order)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Distance to real held-out channels / distance between real halves")
    ax[0].set_title("Event lists, ESA Mission 1 (1 = real variability)")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax[0].grid(axis="x", color="#ddd", lw=0.6)
    names = [n for n in dt.index if n != "real (held-out half)"]
    keys = [("ratio alarm_share", "Alarm share"), ("ratio F1", "F1"), ("ratio inter-alarm", "Inter-alarm time")]
    cols = ["#2a6fdb", "#e3a33b", "#3aa17e"]
    y2 = np.arange(len(names))
    for i, ((k, lab), col) in enumerate(zip(keys, cols)):
        ax[1].barh(y2 + (i - 1) * h, dt.loc[names, k].values, height=h * 0.9, color=col, label=lab)
    ax[1].axvline(1, color="#222", lw=1)
    ax[1].set_xscale("log")
    ax[1].set_yticks(y2, [n.replace(", ", "\n") for n in names], fontsize=8)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Distance to real held-out channels / real against real")
    ax[1].set_title("Sliding-window detector")
    ax[1].legend(frameon=False, fontsize=8, loc="upper right")
    ax[1].grid(axis="x", color="#ddd", lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_timing_metrics.png"), dpi=180)


def main():
    """Compute the event and detector parts and write the tables."""
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    fh = open(os.path.join(OUT, "timing_metrics_run.log"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        fh.write(str(s) + "\n")
        fh.flush()
    m, v, qt = event_part(log)
    t, dt = signal_part(log)
    figure(m, dt)
    fh.close()


if __name__ == "__main__":
    main()
