"""Scan every raw ESA-ADB channel (missions 1, 2 and 3) once and store per-channel statistics.

For each channel the script records the number of samples, the number of missing
values, the time span, the distribution of the sampling step, the data gaps longer
than one hour, the number of samples per day, and the number of samples that fall
inside the labeled intervals (original labels.csv), per label row and per category
(union of the intervals of that category on the channel).

The raw files are only read. Results are cached per channel in cache/scan so that
the scan can be resumed; aggregate tables are written by summarize_esa_scan.py.

Usage: python scan_esa_channels.py [n_workers]
"""
import glob
import json
import os
import pickle
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets")
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache", "scan")
CATEGORIES = ["Anomaly", "Rare Event", "Communication Gap", "Invalid Segment"]
DAY_ORIGIN = np.datetime64("1999-01-01T00:00:00", "ns").astype(np.int64)
N_DAYS = 6940  # covers 1999-01-01 to 2017-12-31
NS = 1_000_000_000
GAP_LONG_NS = 3600 * NS  # gaps longer than one hour are listed individually


def load_labels(mission):
    """Return the label rows of a mission joined with their category, times in int64 ns."""
    d = os.path.join(ROOT, f"ESA-Mission{mission}")
    lab = pd.read_csv(os.path.join(d, "labels.csv"))
    types = pd.read_csv(os.path.join(d, "anomaly_types.csv"))
    lab = lab.merge(types[["ID", "Category"]], on="ID", how="left")
    s = pd.to_datetime(lab["StartTime"], utc=True, format="ISO8601").dt.tz_convert(None)
    e = pd.to_datetime(lab["EndTime"], utc=True, format="ISO8601").dt.tz_convert(None)
    s = s.astype("datetime64[ns]").astype(np.int64).to_numpy()
    e = e.astype("datetime64[ns]").astype(np.int64).to_numpy()
    rev = e < s
    lab["Reversed"] = rev
    lab["s_ns"] = np.where(rev, e, s)
    lab["e_ns"] = np.where(rev, s, e)
    lab["Row"] = np.arange(len(lab))
    return lab


def read_channel(path):
    """Return (timestamps in int64 ns, number of missing values, value dtype) of one raw channel file."""
    if path.endswith(".csv"):
        parts_t, n_missing, dtype = [], 0, ""
        for chunk in pd.read_csv(path, chunksize=3_000_000, dtype={"datetime": "object"}):
            t = pd.to_datetime(chunk.iloc[:, 0], format="ISO8601")
            parts_t.append(t.to_numpy().astype("datetime64[ns]").astype(np.int64))
            n_missing += int(chunk.iloc[:, 1].isna().sum())
            dtype = str(chunk.iloc[:, 1].dtype)
        return np.concatenate(parts_t), n_missing, dtype
    with zipfile.ZipFile(path) as z:
        with z.open(z.infolist()[0]) as f:
            df = pickle.load(f)
    t = df.index.to_numpy().astype("datetime64[ns]").astype(np.int64)
    col = df.iloc[:, 0]
    return t, int(col.isna().sum()), str(col.dtype)


def merged_count(t, starts, ends):
    """Number of samples of the sorted array t inside the union of the closed intervals."""
    if len(starts) == 0:
        return 0
    order = np.argsort(starts, kind="stable")
    s, e = starts[order], ends[order]
    total = 0
    cur_s, cur_e = s[0], e[0]
    for a, b in zip(s[1:], e[1:]):
        if a <= cur_e:
            cur_e = max(cur_e, b)
        else:
            total += np.searchsorted(t, cur_e, "right") - np.searchsorted(t, cur_s, "left")
            cur_s, cur_e = a, b
    total += np.searchsorted(t, cur_e, "right") - np.searchsorted(t, cur_s, "left")
    return int(total)


def scan_one(job):
    """Scan one channel and write its cached statistics; return a short log line."""
    mission, path, rows = job
    channel = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(CACHE, f"M{mission}_{channel}.npz")
    if os.path.exists(out):
        return f"M{mission} {channel}: cached"
    t0 = time.time()
    t, n_nan_v, value_dtype = read_channel(path)
    n = len(t)
    n_nan_t = 0
    d = np.diff(t)
    n_nonmono = int((d < 0).sum())
    if n_nonmono:
        t = np.sort(t)
        d = np.diff(t)
    n_dup = int((d == 0).sum())
    dpos = d[d > 0].astype(np.float64) / NS
    med = float(np.median(dpos)) if len(dpos) else float("nan")
    q = np.percentile(dpos, [1, 5, 25, 50, 75, 95, 99]) if len(dpos) else [np.nan] * 7
    steps_ms = np.round(dpos * 1000).astype(np.int64)
    uniq, cnt = np.unique(steps_ms, return_counts=True)
    top = np.argsort(cnt)[::-1][:5]
    within1 = float(np.mean(np.abs(dpos - med) <= 0.01 * med)) if len(dpos) else float("nan")
    gap3 = d > 3 * med * NS
    # A long gap lasts more than one hour and more than three median steps, so that
    # channels sampled more slowly than hourly are not counted as interrupted.
    long_gap = d > max(GAP_LONG_NS, 3 * med * NS)
    gi = np.flatnonzero(long_gap)
    gaps = np.stack([t[gi], t[gi + 1]], axis=1) if len(gi) else np.zeros((0, 2), dtype=np.int64)
    day_idx = (t - DAY_ORIGIN) // (86400 * NS)
    out_of_range = int(((day_idx < 0) | (day_idx >= N_DAYS)).sum())
    day_counts = np.bincount(np.clip(day_idx, 0, N_DAYS - 1), minlength=N_DAYS).astype(np.int64)
    # Labeled samples per label row and per category (union of intervals).
    row_ids = np.array([r[0] for r in rows], dtype=np.int64)
    row_s = np.array([r[1] for r in rows], dtype=np.int64)
    row_e = np.array([r[2] for r in rows], dtype=np.int64)
    row_cat = np.array([r[3] for r in rows], dtype=object)
    row_n = (np.searchsorted(t, row_e, "right") - np.searchsorted(t, row_s, "left")).astype(np.int64)
    cat_n = {}
    for c in CATEGORIES:
        m = row_cat == c
        cat_n[c] = merged_count(t, row_s[m], row_e[m])
    fault = (row_cat == "Anomaly") | (row_cat == "Rare Event")
    cat_n["Anomaly or Rare Event"] = merged_count(t, row_s[fault], row_e[fault])
    cat_n["Any label"] = merged_count(t, row_s, row_e)
    stats = {
        "mission": mission, "channel": channel, "n_samples": int(n), "n_nan_values": n_nan_v,
        "value_dtype": value_dtype,
        "n_nan_times": n_nan_t, "n_nonmonotonic": n_nonmono, "n_duplicate_times": n_dup,
        "t_first": int(t[0]), "t_last": int(t[-1]),
        "step_median_s": med, "step_mean_s": float(dpos.mean()) if len(dpos) else float("nan"),
        "step_p01_s": float(q[0]), "step_p05_s": float(q[1]), "step_p25_s": float(q[2]),
        "step_p75_s": float(q[4]), "step_p95_s": float(q[5]), "step_p99_s": float(q[6]),
        "step_max_s": float(dpos.max()) if len(dpos) else float("nan"),
        "share_steps_within_1pct_of_median": within1, "n_distinct_steps_ms": int(len(uniq)),
        "top_steps_ms": [int(uniq[i]) for i in top], "top_steps_share": [float(cnt[i] / len(dpos)) for i in top],
        "n_gaps_over_3_median": int(gap3.sum()), "time_in_gaps_over_3_median_s": float(d[gap3].sum() / NS),
        "n_gaps_over_1h": int(long_gap.sum()), "time_in_gaps_over_1h_s": float(d[long_gap].sum() / NS),
        "samples_out_of_day_range": out_of_range, "labeled_samples": cat_n,
    }
    np.savez_compressed(out, stats=json.dumps(stats), gaps=gaps, day_counts=day_counts,
                        row_ids=row_ids, row_n=row_n)
    return f"M{mission} {channel}: {n} samples, step {med:.3f} s, {time.time() - t0:.1f} s"


def build_jobs():
    """List the channel files of the three missions with their label intervals, largest first."""
    jobs = []
    for mission in (1, 2, 3):
        lab = load_labels(mission)
        # Label rows without a channel (Invalid Segments of mission 3) apply to every channel.
        no_channel = lab["Channel"].isna()
        pattern = "*.csv" if mission == 1 else "*.zip"
        for path in glob.glob(os.path.join(ROOT, f"ESA-Mission{mission}", "channels", pattern)):
            ch = os.path.splitext(os.path.basename(path))[0]
            sub = lab[(lab["Channel"] == ch) | no_channel]
            rows = list(zip(sub["Row"].tolist(), sub["s_ns"].tolist(), sub["e_ns"].tolist(),
                            sub["Category"].tolist()))
            jobs.append((os.path.getsize(path), (mission, path, rows)))
    jobs.sort(key=lambda j: -j[0])
    return [j[1] for j in jobs]


if __name__ == "__main__":
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    os.makedirs(CACHE, exist_ok=True)
    jobs = build_jobs()
    print(f"{len(jobs)} channels, {n_workers} workers", flush=True)
    t_start = time.time()
    with Pool(n_workers, maxtasksperchild=4) as pool:
        for i, msg in enumerate(pool.imap_unordered(scan_one, jobs), 1):
            print(f"[{i}/{len(jobs)} {time.time() - t_start:.0f} s] {msg}", flush=True)
    print("done", flush=True)
