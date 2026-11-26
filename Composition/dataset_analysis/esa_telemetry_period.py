"""ESA-ADB missions 1-3: dominant periods of the telemetry, as a candidate orbital period.

For each mission a few regularly sampled numeric channels, spread over the subsystems, are
read one at a time. A stretch of 30 fully observed days near the middle of the mission is
averaged into 120 s bins, empty bins are filled by linear interpolation, and the Welch
periodogram (5-day segments, linear detrending) is searched for its strongest peaks between
20 minutes and 2.5 days. The strongest peak is refined on the zero-padded periodogram of the whole stretch.
A period shared by several channels of different subsystems is a candidate orbital period.
"""
import os
import pickle
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from scipy import signal

from common import DATASETS, NS, TABLES, write_table
from esa_common import DAY_NS, DAY_ORIGIN, channel_order, observed_clock

BIN_S = 120
STRETCH_DAYS = 30
PER_MISSION = 12
P_MIN_S, P_MAX_S = 20 * 60, 2.5 * 86400


def pick_channels(m):
    """Regularly sampled channels with a median step between 10 s and 120 s, spread over subsystems."""
    t = pd.read_csv(os.path.join(TABLES, "esa_channels_scan.csv"))
    t = t[(t["Mission"] == m) & t["Median step (s)"].between(10, 120)]
    t = t.sort_values("Share of steps within 1% of median", ascending=False)
    picked, subs = [], {}
    for _, r in t.iterrows():
        subs.setdefault(r["Subsystem"], []).append(r["Channel"])
    while len(picked) < PER_MISSION and any(subs.values()):
        for s in sorted(subs):
            if subs[s] and len(picked) < PER_MISSION:
                picked.append(subs[s].pop(0))
    return picked


def stretch_start(m, chans):
    """First day of a stretch of STRETCH_DAYS fully observed days, as close as possible to mid-mission."""
    first, last, obs, cum, share = observed_clock(m, chans)
    d0, d1 = (first - DAY_ORIGIN) // DAY_NS, (last - DAY_ORIGIN) // DAY_NS
    full = share >= 0.95
    mid = (d0 + d1) // 2
    for k in range(0, (d1 - d0) // 2):
        for s in (mid + k, mid - k):
            if d0 <= s and s + STRETCH_DAYS <= d1 and full[s:s + STRETCH_DAYS].all():
                return DAY_ORIGIN + s * DAY_NS
    raise RuntimeError(f"no fully observed stretch in mission {m}")


def read_stretch(m, ch, t0, t1):
    """Times (int64 ns) and numeric values of one channel between t0 and t1."""
    d = os.path.join(DATASETS, f"ESA-Mission{m}", "channels")
    if m == 1:
        lo = str(np.datetime64(int(t0), "ns"))[:19]
        hi = str(np.datetime64(int(t1), "ns"))[:19]
        parts = []
        for chunk in pd.read_csv(os.path.join(d, ch + ".csv"), chunksize=2_000_000, dtype={"datetime": "object"}):
            ts = chunk.iloc[:, 0]
            if ts.iloc[-1][:19] < lo:
                continue
            if ts.iloc[0][:19] > hi:
                break
            parts.append(chunk)
        df = pd.concat(parts)
        t = pd.to_datetime(df.iloc[:, 0], format="ISO8601", utc=True).dt.tz_convert(None)
        t = t.to_numpy().astype("datetime64[ns]").astype(np.int64)
        v = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
    else:
        with zipfile.ZipFile(os.path.join(d, ch + ".zip")) as z:
            with z.open(z.infolist()[0]) as f:
                df = pickle.load(f)
        t = df.index.to_numpy().astype("datetime64[ns]").astype(np.int64)
        v = pd.to_numeric(pd.Series(df.iloc[:, 0].to_numpy()), errors="coerce").to_numpy(dtype=float)
    keep = (t >= t0) & (t < t1) & np.isfinite(v)
    return t[keep], v[keep]


def peaks(t, v, t0):
    """Binned series and its strongest periodogram peaks in the searched band."""
    n_bins = STRETCH_DAYS * 86400 // BIN_S
    idx = ((t - t0) // (BIN_S * NS)).astype(np.int64)
    cnt = np.bincount(idx, minlength=n_bins)[:n_bins]
    tot = np.bincount(idx, weights=v, minlength=n_bins)[:n_bins]
    filled = cnt > 0
    out = {"Bins with data": float(filled.mean()), "Distinct values": int(len(np.unique(v)))}
    if filled.mean() < 0.7 or out["Distinct values"] < 3:
        return out
    x = np.interp(np.arange(n_bins), np.flatnonzero(filled), tot[filled] / cnt[filled])
    fs = 1.0 / BIN_S
    f, p = signal.welch(x, fs=fs, nperseg=int(5 * 86400 / BIN_S), detrend="linear")
    band = (f >= 1 / P_MAX_S) & (f <= 1 / P_MIN_S)
    fb, pb = f[band], p[band]
    med = np.median(pb)
    loc, _ = signal.find_peaks(pb)
    loc = loc[np.argsort(pb[loc])[::-1]][:3]
    for k, i in enumerate(loc, 1):
        out[f"Peak {k} period (min)"] = 1 / fb[i] / 60
        out[f"Peak {k} power / median power"] = pb[i] / med
    if len(loc):
        ff, pp = signal.periodogram(x, fs=fs, window="hann", detrend="linear", nfft=16 * n_bins)
        f1 = fb[loc[0]]
        near = (ff > 0.9 * f1) & (ff < 1.1 * f1)
        out["Peak 1 refined on 30 days (min)"] = 1 / ff[near][np.argmax(pp[near])] / 60
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    rows = []
    for m in (1, 2, 3):
        allc = channel_order(pd.read_csv(os.path.join(DATASETS, f"ESA-Mission{m}", "channels.csv")))
        t0 = stretch_start(m, allc["Channel"].tolist())
        t1 = t0 + STRETCH_DAYS * DAY_NS
        sub = dict(zip(allc["Channel"], allc["Subsystem"]))
        for ch in pick_channels(m):
            tic = time.time()
            t, v = read_stretch(m, ch, t0, t1)
            r = {"Mission": m, "Channel": ch, "Subsystem": sub[ch],
                 "Stretch start": str(np.datetime64(int(t0), "ns"))[:10], "Samples in stretch": len(t)}
            r.update(peaks(t, v, t0))
            rows.append(r)
            print(f"mission {m} {ch}: {time.time() - tic:.0f} s", {k: v for k, v in r.items() if "Peak 1" in k},
                  flush=True)
            sys.stdout.flush()
    t = pd.DataFrame(rows)
    write_table(t, "esa_telemetry_periods",
                "ESA-ADB: strongest periods in the telemetry of selected channels (candidate orbital period)",
                "Label set: none (telemetry only). 30 fully observed days near mid-mission, 120 s bins, Welch "
                "periodogram with 5-day segments, peaks between 20 min and 2.5 days. Power ratio = peak power / "
                "median power in the band. Channels with less than 70% of bins with data, or fewer than 3 "
                "distinct values, have no peaks.")
    print(t.to_string())
