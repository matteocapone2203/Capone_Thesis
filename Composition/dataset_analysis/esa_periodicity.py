"""ESA-ADB: periodicity of fault onsets with respect to the telemetry cycles, and spacing of outages.

Part 1 (mission 1). Reference channels are read in full, in chunks, and averaged into 120 s bins
over the whole mission. For each 90-day block with enough data the dominant period near each
cycle found by the periodogram of telemetry_period (about 18 h and about 49 min) is refined on
the zero-padded periodogram, to check that the cycle is stable over the mission. The phase of
each fault onset within the cycle is then measured locally: a sinusoid of the cycle period plus
a linear trend is fitted to the reference channel over the three cycles that precede the onset
(data before the onset only), and the phase is the fraction of a cycle elapsed since the last
maximum of the fitted sinusoid. Onset phases are compared with a uniform law (Rayleigh test and
chi-square test on 12 phase bins); the same procedure applied to random times is a control.

Part 2 (mission 3). Invalid Segment events, Communication Gap events and days of telemetry
outage are grouped into clusters (members less than 30 days apart); the spacing between the
starts of consecutive clusters is reported.

Label sets: original labels and the corrected view (fault events with a visible event-anchored
window) for the onsets; original labels for Invalid Segment and Communication Gap.
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal, stats

from common import CACHE, DATASETS, FIGURES, NS, write_table
from esa_common import DAY_NS, DAY_ORIGIN, load_mission, observed_clock
from stats_tools import rayleigh

BIN_S = 120
BLOCK_DAYS = 90
CYCLES = (("about 18 h", 1082.0, ("channel_59", "channel_71")), ("about 49 min", 49.14, ("channel_43",)))
N_RANDOM = 3000
MIN_R2 = 0.3
MERGE_DAYS = 30
RNG = np.random.default_rng(20261103)


def binned_channel(ch, t0, n_bins):
    """Mean value of a mission 1 channel in BIN_S bins from t0, read in chunks and cached."""
    os.makedirs(os.path.join(CACHE, "bins"), exist_ok=True)
    path = os.path.join(CACHE, "bins", f"mission1_{ch}_{BIN_S}s.npz")
    if os.path.exists(path):
        with np.load(path) as z:
            if int(z["t0"]) == t0 and len(z["mean"]) == n_bins:
                return z["mean"].copy()
    cnt = np.zeros(n_bins)
    tot = np.zeros(n_bins)
    src = os.path.join(DATASETS, "ESA-Mission1", "channels", ch + ".csv")
    for chunk in pd.read_csv(src, chunksize=2_000_000):
        t = pd.to_datetime(chunk.iloc[:, 0], format="ISO8601", utc=True).dt.tz_convert(None)
        t = t.to_numpy().astype("datetime64[ns]").astype(np.int64)
        v = pd.to_numeric(chunk.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
        idx = (t - t0) // (BIN_S * NS)
        ok = np.isfinite(v) & (idx >= 0) & (idx < n_bins)
        cnt += np.bincount(idx[ok], minlength=n_bins)
        tot += np.bincount(idx[ok], weights=v[ok], minlength=n_bins)
    mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    np.savez_compressed(path, mean=mean, t0=t0)
    return mean


def block_periods(x, period_min, label, ch):
    """Refined period near period_min in each 90-day block with at least 70% of bins with data."""
    per = BLOCK_DAYS * 86400 // BIN_S
    rows = []
    for b in range(len(x) // per):
        seg = x[b * per:(b + 1) * per]
        filled = np.isfinite(seg)
        if filled.mean() < 0.7:
            continue
        y = np.interp(np.arange(per), np.flatnonzero(filled), seg[filled])
        f, p = signal.periodogram(y, fs=1.0 / BIN_S, window="hann", detrend="linear", nfft=4 * per)
        f0 = 1.0 / (period_min * 60)
        near = (f > 0.9 * f0) & (f < 1.1 * f0)
        band = (f > 0.5 * f0) & (f < 2.0 * f0)
        i = np.argmax(p[near])
        rows.append({"Cycle": label, "Reference channel": ch, "Block": b,
                     "Bins with data": float(filled.mean()),
                     "Period (min)": 1.0 / f[near][i] / 60,
                     "Peak power / median power": p[near][i] / np.median(p[band])})
    return rows


def local_phases(x, times_s, period_s):
    """Phase (0-1, 0 = maximum) of each time within the cycle fitted on the three preceding cycles."""
    span = int(3 * period_s // BIN_S)
    centres = (np.arange(len(x)) + 0.5) * BIN_S
    ph = np.full(len(times_s), np.nan)
    r2 = np.full(len(times_s), np.nan)
    for k, t in enumerate(times_s):
        j = int(t // BIN_S)
        lo = j - span
        if lo < 0 or j > len(x):
            continue
        seg = x[lo:j]
        ok = np.isfinite(seg)
        if ok.mean() < 0.7:
            continue
        u = (centres[lo:j][ok] - t) / period_s
        y = seg[ok]
        a = np.column_stack([np.ones_like(u), u, np.cos(2 * np.pi * u), np.sin(2 * np.pi * u)])
        coef, *_ = np.linalg.lstsq(a, y, rcond=None)
        res = y - a @ coef
        tot = np.sum((y - y.mean()) ** 2)
        if tot <= 0:
            continue
        r2[k] = 1 - np.sum(res ** 2) / tot
        psi = np.arctan2(coef[3], coef[2])
        ph[k] = (-psi / (2 * np.pi)) % 1.0
    return ph, r2


def phase_tests(ph):
    """Rayleigh test, mean phase and 12-bin chi-square test of uniformity."""
    r, p = rayleigh(ph)
    a = 2 * np.pi * ph
    mean_phase = (np.arctan2(np.sin(a).sum(), np.cos(a).sum()) / (2 * np.pi)) % 1.0
    counts = np.histogram(ph, bins=12, range=(0, 1))[0]
    chi = stats.chisquare(counts)
    return {"Resultant length": r, "Rayleigh p-value": p, "Mean phase": mean_phase,
            "Chi-square p-value (12 bins)": float(chi.pvalue),
            "Largest bin share": counts.max() / len(ph),
            "Onsets in the first quarter of the cycle": int(np.sum(ph < 0.25)),
            "Share in the first quarter of the cycle": float(np.mean(ph < 0.25))}


def clusters(starts, ends, label):
    """Groups of intervals less than MERGE_DAYS apart; one row per group."""
    order = np.argsort(starts)
    s, e = starts[order], ends[order]
    out, cs, ce, n = [], s[0], e[0], 1
    for a, b in zip(s[1:], e[1:]):
        if a - ce < MERGE_DAYS * DAY_NS:
            ce, n = max(ce, b), n + 1
        else:
            out.append((cs, ce, n))
            cs, ce, n = a, b, 1
    out.append((cs, ce, n))
    rows = []
    for i, (a, b, n) in enumerate(out):
        rows.append({"Series": label, "Cluster": i + 1, "Start": str(np.datetime64(int(a), "ns"))[:10],
                     "End": str(np.datetime64(int(b), "ns"))[:10], "Members": n,
                     "Length (days)": (b - a) / DAY_NS,
                     "Days since previous cluster start": (a - out[i - 1][0]) / DAY_NS if i else np.nan})
    return rows


def mission1_phases():
    """Phase of the mission 1 fault onsets with respect to the telemetry cycles."""
    rows, ev, chans, _ = load_mission(1)
    first, last, obs, cum, share = observed_clock(1, chans["Channel"].tolist())
    t0 = int(DAY_ORIGIN + ((first - DAY_ORIGIN) // DAY_NS) * DAY_NS)
    n_bins = int((last - t0) // (BIN_S * NS)) + 1
    fault = ev[ev["Category"].isin(["Anomaly", "Rare Event"])]
    groups = {}
    for cat in ("Anomaly", "Rare Event"):
        g = fault[fault["Category"] == cat]
        groups[("original", cat)] = g["onset_ns"].to_numpy()
        groups[("corrected (visible events)", cat)] = g.loc[g["Visible"], "onset_ns"].to_numpy()
    rand_ns = RNG.integers(first, last, N_RANDOM)
    groups[("none (control)", "Random times")] = rand_ns
    block_rows, test_rows, phase_store = [], [], {}
    for label, period_min, chs in CYCLES:
        for ch in chs:
            tic = time.time()
            x = binned_channel(ch, t0, n_bins)
            print(f"{ch} binned in {time.time() - tic:.0f} s, bins with data {np.isfinite(x).mean():.3f}",
                  flush=True)
            block_rows += block_periods(x, period_min, label, ch)
            for (ls, cat), on in groups.items():
                ph, r2 = local_phases(x, (on - t0) / NS, period_min * 60)
                keep = np.isfinite(ph) & (r2 >= MIN_R2)
                r = {"Cycle": label, "Period (min)": period_min, "Reference channel": ch, "Label set": ls,
                     "Events": cat, "Onsets": len(on), "Onsets with a valid fit": int(keep.sum()),
                     "Median fit R2": float(np.nanmedian(r2[keep])) if keep.any() else np.nan}
                if keep.sum() >= 10:
                    r.update(phase_tests(ph[keep]))
                    phase_store[(label, ch, ls, cat)] = ph[keep]
                test_rows.append(r)
    return pd.DataFrame(block_rows), pd.DataFrame(test_rows), phase_store


def mission3_outages():
    """Spacing of the observation outages of mission 3."""
    rows, ev, chans, _ = load_mission(3)
    first, last, obs, cum, share = observed_clock(3, chans["Channel"].tolist())
    out = []
    for cat in ("Invalid Segment", "Communication Gap"):
        g = ev[(ev["Category"] == cat) & (ev["onset_ns"] <= last)]
        out += clusters(g["onset_ns"].to_numpy(), g["end_ns"].to_numpy(), cat)
    d0, d1 = (first - DAY_ORIGIN) // DAY_NS, (last - DAY_ORIGIN) // DAY_NS
    days = np.arange(d0, d1 + 1)
    off = days[~obs[d0:d1 + 1]]
    if len(off):
        s = DAY_ORIGIN + off * DAY_NS
        out += clusters(s, s + DAY_NS, "Days of telemetry outage")
    return pd.DataFrame(out)


def phase_figure(store):
    """Figure of the onset phases of one channel and cycle."""
    keys = [k for k in store if k[0] == "about 18 h" and k[1] == "channel_59" and k[2] != "corrected (visible events)"]
    if not keys:
        return
    fig, ax = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.0), sharey=True)
    for a, k in zip(np.atleast_1d(ax), keys):
        ph = store[k]
        a.hist(ph, bins=12, range=(0, 1), weights=np.full(len(ph), 1 / len(ph)), color="0.45", edgecolor="white")
        a.axhline(1 / 12, color="black", lw=0.8, ls="--")
        a.set_title(f"{k[3]} (n = {len(ph)})", fontsize=9)
        a.set_xlabel("Phase in the 18 h cycle (0 = maximum)")
    np.atleast_1d(ax)[0].set_ylabel("Share of onsets")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "esa_mission1_onset_phase.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    out3 = mission3_outages()
    write_table(out3, "esa_mission3_outage_clusters",
                "ESA-ADB mission 3: clusters of Invalid Segments, Communication Gaps and telemetry outage days",
                f"Label set: original labels. Members less than {MERGE_DAYS} days apart form one cluster. "
                "Communication Gaps after the last telemetry sample are left out. Outage day = day on which "
                "less than half of the channels have data.")
    print(out3.to_string(), flush=True)
    blocks, tests, store = mission1_phases()
    write_table(blocks, "esa_mission1_cycle_stability",
                "ESA-ADB mission 1: period of the telemetry cycles in 90-day blocks",
                "Label set: none (telemetry only). 120 s bins; period refined on the zero-padded periodogram "
                "within 10% of the nominal period; power ratio against the median power between half and "
                "twice the nominal frequency. Blocks with less than 70% of bins with data are left out.")
    write_table(tests, "esa_mission1_onset_phase",
                "ESA-ADB mission 1: phase of fault onsets within the telemetry cycles",
                f"Label sets as stated. Phase from a sinusoid plus linear trend fitted to the reference channel "
                f"over the three cycles before each onset; fits with R2 below {MIN_R2} are left out. Random "
                "times are the control: their phases should be uniform.")
    phase_figure(store)
    s = blocks.groupby(["Cycle", "Reference channel"])["Period (min)"].describe()
    print(s.to_string())
    print(tests.to_string())
