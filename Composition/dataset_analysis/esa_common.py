"""Loaders shared by the ESA-ADB analyses: events with both label sets, channel order and steps."""
import json
import os

import numpy as np
import pandas as pd

from common import CACHE, NS, RELABEL, event_table, load_esa_labels

SCAN = os.path.join(CACHE, "scan")
DAY_ORIGIN = np.datetime64("1999-01-01T00:00:00", "ns").astype(np.int64)
DAY_NS = 86400 * NS
FAULTS = ("Anomaly", "Rare Event")


def channel_order(chans):
    """Channel table sorted by subsystem, group and channel number, with a position column."""
    c = chans.copy()
    c["num"] = c["Channel"].str.split("_").str[1].astype(int)
    c["sub_num"] = c["Subsystem"].str.split("_").str[1].astype(int)
    c = c.sort_values(["sub_num", "Group", "num"]).reset_index(drop=True)
    c["pos"] = np.arange(len(c))
    return c


def load_mission(m):
    """Label rows, event table and channel table of one mission, with the corrected view.

    Corrected view (relabel study, event-anchored windows): an event is visible when at
    least one of its anchored windows is marked visible; a pair (event, channel) is
    visible when one of the anchored windows of that event on that channel is visible.
    """
    rows, types, chans = load_esa_labels(m)
    ev = event_table(rows)
    anc = pd.read_csv(os.path.join(RELABEL, f"Dataset_AI_anchored_M{m}", "metadata.csv"),
                      usecols=["Channel", "EventID", "Visible"])
    g = anc.groupby("EventID")["Visible"]
    ev["Anchored windows"] = ev["ID"].map(g.size()).fillna(0).astype(int)
    ev["Visible"] = ev["ID"].map(g.max()).fillna(0).astype(int) == 1
    pair_vis = anc.groupby(["EventID", "Channel"])["Visible"].max().to_dict()
    rows["PairVisible"] = [bool(pair_vis.get((i, c), 0)) for i, c in zip(rows["ID"], rows["Channel"])]
    missing_ids = sorted(set(types["ID"]) - set(rows["ID"]))
    return rows, ev, channel_order(chans), missing_ids


def scan_stats(m, channels):
    """Cached scan statistics of the channels of one mission (None for channels not scanned)."""
    out = {}
    for ch in channels:
        p = os.path.join(SCAN, f"M{m}_{ch}.npz")
        if not os.path.exists(p):
            out[ch] = None
            continue
        with np.load(p) as z:
            out[ch] = {"stats": json.loads(str(z["stats"])), "day_counts": z["day_counts"].copy(),
                       "gaps": z["gaps"].copy()}
    return out


def channel_steps(m, channels):
    """Median sampling step (s) of every channel: from the scan, else from the relabel metadata."""
    steps = {}
    sc = scan_stats(m, channels)
    for ch, v in sc.items():
        if v is not None:
            steps[ch] = v["stats"]["step_median_s"]
    if len(steps) < len(channels):
        md = pd.read_csv(os.path.join(RELABEL, f"Dataset_AI_relabel_M{m}", "metadata.csv"),
                         usecols=["Channel", "ChannelStepSeconds"])
        rel = md.groupby("Channel")["ChannelStepSeconds"].median().to_dict()
        for ch in channels:
            if ch not in steps and ch in rel:
                steps[ch] = float(rel[ch])
    return steps


def scan_complete(m, channels):
    """True when every channel of the mission has a cached scan."""
    return all(os.path.exists(os.path.join(SCAN, f"M{m}_{c}.npz")) for c in channels)


def observed_clock(m, channels, min_share=0.5):
    """Observed days of a mission and a map from time to observed-day clock.

    A day is observed when at least min_share of the channels have one sample or more
    on that day. Returns (first_ns, last_ns, observed mask over days, cumulative count of
    observed days before each day, per-day share of channels with data).
    """
    sc = scan_stats(m, channels)
    have = None
    first, last = None, None
    for ch, v in sc.items():
        if v is None:
            raise RuntimeError(f"channel {ch} of mission {m} not scanned")
        dc = v["day_counts"] > 0
        have = dc.astype(np.int64) if have is None else have + dc
        st = v["stats"]
        first = st["t_first"] if first is None else min(first, st["t_first"])
        last = st["t_last"] if last is None else max(last, st["t_last"])
    share = have / len(channels)
    d0 = (first - DAY_ORIGIN) // DAY_NS
    d1 = (last - DAY_ORIGIN) // DAY_NS
    obs = share >= min_share
    obs[:d0] = False
    obs[d1 + 1:] = False
    cum = np.concatenate([[0], np.cumsum(obs)])
    return first, last, obs, cum, share


def to_observed_days(t_ns, obs, cum):
    """Position of times on the observed-day clock (days of telemetry outage removed)."""
    t_ns = np.asarray(t_ns, dtype=np.int64)
    day = (t_ns - DAY_ORIGIN) // DAY_NS
    frac = ((t_ns - DAY_ORIGIN) % DAY_NS) / DAY_NS
    day = np.clip(day, 0, len(obs) - 1)
    return cum[day] + np.where(obs[day], frac, 0.0)
