"""
Event sequence of the real ESA Mission 1 channels in window units.

The relabeled Mission 1 metadata (relabel/Dataset_AI_relabel_M1/metadata.csv)
lists every window of every channel: 10000 samples with a stride of 8000,
each resampled on its own uniform time grid. Window starts and ends give the
time of the samples (i-1)*8000 and (i-1)*8000+9999; between these knots the
sample index is interpolated linearly in time. The resulting coordinate u
(in samples, one sample per grid point of a window) is the time axis of the
synthetic streams, so durations and inter-arrivals of the labeled intervals
are expressed in the units the windows show them in.

Outputs (longrun/cache):
  real_M1_windows.csv   channel, window, label, visible, start sample, step
  real_M1_events.csv    channel, event id, category, u_start, u_end
  real_M1_channels.csv  channel, number of windows, length in samples, median step

Usage: python real_events.py
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
DS = os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets")
META = os.path.join(os.path.dirname(HERE), "relabel", "Dataset_AI_relabel_M1", "metadata.csv")
WINDOW, STRIDE = 10000, 8000
CATEGORIES = {"Anomaly": "Anomaly", "Rare Event": "Rare_Event", "Communication Gap": "Comm_Gap"}


def seconds(s):
    """Seconds since the Unix epoch for a series of ISO timestamps."""
    return pd.to_datetime(s, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9


def labels(mission=1):
    """ESA labels of one mission joined with the anomaly categories."""
    d = os.path.join(DS, f"ESA-Mission{mission}")
    lab = pd.read_csv(os.path.join(d, "labels.csv"))
    typ = pd.read_csv(os.path.join(d, "anomaly_types.csv"))
    lab = lab.merge(typ[["ID", "Category"]], on="ID", how="inner")
    t0, t1 = seconds(lab.StartTime), seconds(lab.EndTime)
    lab["t0"], lab["t1"] = np.minimum(t0, t1), np.maximum(t0, t1)
    return lab[lab.Category.isin(CATEGORIES)].assign(cat=lambda x: x.Category.map(CATEGORIES))


def main():
    """Build the event sequence of the Mission 1 channels in window units."""
    os.makedirs(CACHE, exist_ok=True)
    m = pd.read_csv(META)
    m["ts"], m["te"] = seconds(m.StartTime), seconds(m.EndTime)
    lab = labels(1)
    win_rows, ev_rows, ch_rows = [], [], []
    for ch, d in m.sort_values(["Channel", "Window"]).groupby("Channel"):
        assert np.all(np.diff(d.Window.values) == 1)
        knots_t = np.column_stack([d.ts.values, d.te.values]).ravel()
        knots_u = np.column_stack([d.StartSample.values - 1, d.EndSample.values - 1]).ravel().astype(float)
        order = np.argsort(knots_t, kind="stable")
        knots_t, knots_u = knots_t[order], knots_u[order]
        keep = np.r_[True, np.diff(knots_t) > 0]
        knots_t, knots_u = knots_t[keep], np.maximum.accumulate(knots_u[keep])
        n_u = int(d.EndSample.values[-1])
        ch_rows.append(dict(channel=ch, n_windows=len(d), n_samples=n_u, step_s=float(np.median(d.StepSeconds))))
        for r in d.itertuples():
            win_rows.append(dict(channel=ch, window=r.Window, start=r.StartSample - 1, label=r.Label,
                                 visible=int(r.Visible), step_s=r.StepSeconds,
                                 cover_anomaly=r.CoverAnomaly, cover_rare=r.CoverRare, cover_gap=r.CoverGap))
        e = lab[(lab.Channel == ch) & (lab.t1 >= knots_t[0]) & (lab.t0 <= knots_t[-1])]
        for r in e.itertuples():
            u0, u1 = np.interp([r.t0, r.t1], knots_t, knots_u)
            ev_rows.append(dict(channel=ch, id=r.ID, cat=r.cat, u0=float(u0), u1=float(u1),
                                hours=(r.t1 - r.t0) / 3600.0))
    pd.DataFrame(win_rows).to_csv(os.path.join(CACHE, "real_M1_windows.csv"), index=False)
    ev = pd.DataFrame(ev_rows)
    ev.to_csv(os.path.join(CACHE, "real_M1_events.csv"), index=False)
    ch = pd.DataFrame(ch_rows)
    ch.to_csv(os.path.join(CACHE, "real_M1_channels.csv"), index=False)
    print(f"{len(ch)} channels, {len(win_rows)} windows, {len(ev)} channel-intervals", flush=True)
    ev["du"] = ev.u1 - ev.u0
    print(ev.groupby("cat").du.describe(percentiles=[.1, .5, .9]).round(1), flush=True)


if __name__ == "__main__":
    main()
