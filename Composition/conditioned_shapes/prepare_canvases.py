"""
Training examples of the shape generator conditioned on the time plan.

Every labeled channel-event of the available datasets becomes one or two
canvases of CANVAS points on the native sample grid of its source, without
stretching the event to a fixed length:

  resolution  f is the smallest power of two such that the event spans at
              most EVENT_MAX points (f = 1 keeps the native samples). A canvas
              therefore covers CANVAS * f samples; blocks of f samples are
              reduced by their mean, or, for Spikes, by the sample of largest
              deviation from the canvas median
  position    the onset falls at a random point between CTX_MIN and CTX_MAX
              (fewer when the source has no room); the event mask marks the
              event points and the valid mask the points that hold data
  parts       when the event fits the canvas, one canvas holds it whole
              ("whole"); otherwise one canvas holds the onset ("onset") and
              one the end ("end"), with the event open on the other side
  values      min-max normalization over the valid points of the canvas

Sources and sample grids:
  ESA missions 1, 2, 3   relabeled dataset windows (10000 samples, each on its
                         own uniform grid); event times of labels.csv mapped
                         onto the window grid; a canvas never leaves its window,
                         so f is capped at F_MAX_ESA
  NASA SMAP, MSL         test series (channel 0) of the original archive,
                         labeled sequences of labeled_anomalies.csv, class of
                         the event-anchored relabel (unclassified events left
                         out)
  other domains          the kept channel-events of cross_domain (CATS,
                         Tennessee Eastman, Marine, ALFA, RflyMAD), read with
                         the readers of cross_domain/extract_segments.py

Each canvas keeps the incident identifier (ESA event, NASA channel event,
CATS event, run or flight), so that every channel of one incident falls in the
same split: HELDOUT of the incidents of every (domain, class) are held out for
the copying test.

Outputs (conditioned_shapes/data):
  canvases.npy      (N, CANVAS) float32, values in [0, 1]
  event_mask.npy    (N, CANVAS) int8
  valid_mask.npy    (N, CANVAS) int8
  canvases_meta.csv domain, class, incident, channel, part, f, duration in
                    samples, onset and end points (may fall outside the
                    canvas), split, visibility of the source window
  tables/counts_*.csv

Usage: python -I prepare_canvases.py [esa|nasa|other|all|merge]
       (merge concatenates the outputs of esa, nasa and other)
       (the other domains are read from Datasets_Esterni, hence -I)
"""
import ast
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, BS)
DATA = os.path.join(HERE, "data")
TABLES = os.path.join(HERE, "tables")
DS = os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets")
NASA_LABELS = os.path.join(DS, "Scripts", "labeled_anomalies.csv")
NASA_ANCHORED = os.path.join(BS, "relabel", "Dataset_SMAP_MSL_anchored", "metadata.csv")

CANVAS = 512
EVENT_MAX = 256
CTX_MIN, CTX_MAX = 32, 192
F_MAX_ESA = 16
WINDOW = 10000
HELDOUT = 0.2
SEED = 0
ESA_CATS = {"Anomaly": "Anomalies", "Rare Event": "Rare_Events", "Communication Gap": "Comm_Gaps"}
CLASSES = ["Anomalies", "Rare_Events", "Comm_Gaps", "Bias", "Drifting", "Erratic_Behavior", "Spikes"]


# ------------------------------------------------------------------------------------------------ canvas

def resolution(d, f_max=None):
    """Smallest power of two f such that ceil(d / f) <= EVENT_MAX, optionally capped."""
    f = 1
    while int(np.ceil(d / f)) > EVENT_MAX and (f_max is None or f < f_max):
        f *= 2
    return f


def reduce_blocks(x, f, cls):
    """Blocks of f samples reduced to one point (mean; largest deviation from the median for Spikes)."""
    if f == 1:
        return x.copy()
    blk = x.reshape(-1, f)
    if cls == "Spikes":
        med = np.nanmedian(x)
        dev = np.abs(np.nan_to_num(blk - med, nan=-1.0))
        return blk[np.arange(len(blk)), np.argmax(dev, axis=1)]
    with np.errstate(all="ignore"):
        return np.nanmean(blk, axis=1)


def canvas_of(x, lo, hi, s, e, f, cls, anchor, rng):
    """
    One canvas of series x (float, NaN where missing) for the event [s, e] (inclusive samples).

    lo, hi bound the samples the canvas may use. anchor is "onset" (the onset at a random point
    in [CTX_MIN, CTX_MAX]) or "end" (the end at a random point in [CANVAS - CTX_MAX, CANVAS - CTX_MIN]).
    Points outside [lo, hi] are invalid.
    """
    span = CANVAS * f
    if anchor == "onset":
        p = int(rng.integers(CTX_MIN, CTX_MAX + 1))
        a = s - p * f
    else:
        p = int(rng.integers(CANVAS - CTX_MAX, CANVAS - CTX_MIN + 1))
        a = e - p * f
    # Shift into the allowed range when the source leaves room; otherwise keep the anchor and pad.
    if a < lo and a + span - 1 <= hi:
        a = min(lo, hi - span + 1)
    elif a + span - 1 > hi and a > lo:
        a = max(hi - span + 1, lo)
    idx = a + np.arange(span)
    ok = (idx >= lo) & (idx <= hi)
    raw = np.full(span, np.nan)
    raw[ok] = x[idx[ok]]
    y = reduce_blocks(raw, f, cls)
    valid = np.isfinite(y)
    if valid.sum() < CANVAS // 4:
        return None
    g = np.arange(CANVAS)
    y = np.interp(g, g[valid], y[valid])
    v = y[valid]
    rng_v = float(v.max() - v.min())
    y = (y - v.min()) / rng_v if rng_v > 0 else np.full(CANVAS, 0.5)
    p0 = (s - a) / f
    p1 = (e - a) / f
    ev = (g >= np.floor(p0)) & (g <= np.ceil(p1))
    if not (ev & valid).any():
        return None
    return dict(canvas=y.astype(np.float32), event=ev.astype(np.int8), valid=valid.astype(np.int8),
                p0=float(p0), p1=float(p1), start=int(a), flat=int(rng_v == 0))


def canvases_of(x, lo, hi, s, e, cls, rng, f_max=None):
    """Whole canvas when the event fits, onset and end canvases otherwise."""
    d = e - s + 1
    f = resolution(d, f_max)
    out = []
    if int(np.ceil(d / f)) <= EVENT_MAX:
        c = canvas_of(x, lo, hi, s, e, f, cls, "onset", rng)
        if c is not None:
            out.append(dict(c, part="whole"))
    else:
        for anchor, part in (("onset", "onset"), ("end", "end")):
            c = canvas_of(x, lo, hi, s, e, f, cls, anchor, rng)
            if c is not None:
                out.append(dict(c, part=part))
    for c in out:
        c.update(f=f, duration=int(d))
    return out


# ------------------------------------------------------------------------------------------------ ESA

def seconds(s):
    """Seconds since the Unix epoch for a series of ISO timestamps."""
    return pd.to_datetime(s, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9


def esa_labels(mission):
    """ESA labels of one mission joined with the anomaly categories."""
    d = os.path.join(DS, f"ESA-Mission{mission}")
    lab = pd.read_csv(os.path.join(d, "labels.csv"))
    typ = pd.read_csv(os.path.join(d, "anomaly_types.csv"))
    lab = lab.merge(typ[["ID", "Category"]], on="ID", how="inner")
    lab = lab[lab.Category.isin(ESA_CATS)].copy()
    t0, t1 = seconds(lab.StartTime), seconds(lab.EndTime)
    lab["t0"], lab["t1"] = np.minimum(t0, t1), np.maximum(t0, t1)
    lab["cls"] = lab.Category.map(ESA_CATS)
    # Every row is one interval; several rows may share channel and identifier.
    lab["interval"] = lab.groupby(["Channel", "ID"]).cumcount()
    return lab.reset_index(drop=True)


def esa(mission, rng):
    """Canvases of the ESA events of one mission with their time plan."""
    meta = pd.read_csv(os.path.join(BS, "relabel", f"Dataset_AI_relabel_M{mission}", "metadata.csv"))
    meta = meta[meta.EventIDs.notna()].copy()
    meta["ts"], meta["te"] = seconds(meta.StartTime), seconds(meta.EndTime)
    lab = esa_labels(mission)
    by_key = {k: g for k, g in lab.groupby(["Channel", "ID"])}
    # For every interval: the windows holding its onset and its end, with the position on each grid.
    onset_w, end_w = {}, {}
    for r in meta.itertuples():
        step = (r.te - r.ts) / (WINDOW - 1)
        if step <= 0:
            continue
        for eid in str(r.EventIDs).split(";"):
            g = by_key.get((r.Channel, eid))
            if g is None:
                continue
            for q in g.itertuples():
                s = (q.t0 - r.ts) / step
                e = (q.t1 - r.ts) / step
                key = q.Index
                if 0 <= s <= WINDOW - 1:
                    room = min(s, WINDOW - 1 - s)
                    if key not in onset_w or room > onset_w[key][0]:
                        onset_w[key] = (room, r.Filename, s, e, int(r.Visible))
                if 0 <= e <= WINDOW - 1:
                    room = min(e, WINDOW - 1 - e)
                    if key not in end_w or room > end_w[key][0]:
                        end_w[key] = (room, r.Filename, s, e, int(r.Visible))
    rows, n_missing = [], 0
    for key in sorted(set(onset_w) | set(end_w)):
        q = lab.loc[key]
        base = dict(domain=f"ESA mission {mission}", cls=q.cls, incident=f"M{mission}:{q.ID}", channel=q.Channel,
                    interval=int(q.interval))
        src = onset_w.get(key) or end_w.get(key)
        _, fn, s, e, vis = src
        d_s = e - s + 1
        f = resolution(d_s, F_MAX_ESA)
        fits = int(np.ceil(d_s / f)) <= EVENT_MAX
        jobs = []
        if fits and key in onset_w and onset_w[key][3] <= WINDOW - 1:
            jobs.append(("whole", onset_w[key]))
        else:
            if key in onset_w:
                jobs.append(("onset", onset_w[key]))
            if key in end_w:
                jobs.append(("end", end_w[key]))
        for part, (_, fn, s, e, vis) in jobs:
            x = np.load(fn).astype(np.float64).ravel()
            s_i, e_i = int(np.floor(s)), int(np.ceil(e))
            anchor = "end" if part == "end" else "onset"
            c = canvas_of(x, 0, WINDOW - 1, s_i, e_i, f, base["cls"], anchor, rng)
            if c is None:
                n_missing += 1
                continue
            rows.append(dict(base, **c, part=part, f=f, duration=int(round(d_s)), visible=vis))
    print(f"ESA mission {mission}: {len(lab)} intervals, {len(rows)} canvases, {n_missing} canvases without data",
          flush=True)
    return rows


# ------------------------------------------------------------------------------------------------ NASA

def nasa(rng):
    """Canvases of the NASA anomalies with their time plan."""
    lab = pd.read_csv(NASA_LABELS)
    craft = dict(zip(lab.chan_id, lab.spacecraft))
    seqs = {r.chan_id: {tuple(q) for q in ast.literal_eval(r.anomaly_sequences)} for r in lab.itertuples()}
    anc = pd.read_csv(NASA_ANCHORED)
    # The anchored relabel numbers events in file order and stores 1-based bounds; the bounds are used directly.
    rows, other_bounds, n_events = [], 0, 0
    for ch, g in anc.groupby("Channel"):
        x = np.load(os.path.join(DS, "data", "test", f"{ch}.npy"))[:, 0].astype(np.float64)
        for ev, h in g.groupby("Event"):
            label = h.Label.iloc[0]
            if label not in CLASSES:
                continue
            s, e = int(h.EventStart.iloc[0]) - 1, int(h.EventEnd.iloc[0]) - 1
            other_bounds += int((s, e) not in seqs[ch])
            n_events += 1
            for c in canvases_of(x, 0, len(x) - 1, s, e, label, rng):
                rows.append(dict(c, domain=f"NASA {craft[ch]}", cls=label, incident=f"{ch}:{int(ev)}",
                                 channel=ch, interval=0, visible=int(h.Visible.max())))
    print(f"NASA: {n_events} classified events, {len(rows)} canvases, {other_bounds} events with bounds not in the "
          f"label file", flush=True)
    return rows


# ------------------------------------------------------------------------------------------------ other domains

def other(rng):
    """Canvases of the segments from the datasets of other sectors."""
    sys.path.insert(0, os.path.join(BS, "cross_domain"))
    import extract_segments as X

    meta = pd.read_csv(os.path.join(BS, "cross_domain", "segments_new_meta.csv"))
    sel = meta[["Dataset", "Group", "Class", "Event", "Channel", "Start", "End"]].drop_duplicates().reset_index(drop=True)
    # The mixed-type table stores the CATS event numbers as text; the CATS reader compares them as integers.
    sel["Event"] = sel["Event"].astype(object)
    cats = sel["Dataset"] == "CATS"
    sel.loc[cats, "Event"] = [int(float(v)) for v in sel.loc[cats, "Event"]]

    def segments_of(x, s, e, cls, lmax, lo_lim=None, hi_lim=None):
        """Segments of a sequence between the given limits."""
        x = np.asarray(x, dtype=np.float64)
        lo = 0 if lo_lim is None else int(lo_lim)
        hi = len(x) - 1 if hi_lim is None else int(hi_lim)
        return [dict(c, _cls=cls) for c in canvases_of(x, lo, hi, int(s), int(e), cls, rng)]

    class SerialPool:
        """In-process stand-in for the process pool: child processes would import the unpatched reader."""

        def __init__(self, *args, **kwargs):
            """Serial stand-in for a process pool."""
            pass

        def __enter__(self):
            """Return the pool itself."""
            return self

        def __exit__(self, *exc):
            """Do not suppress exceptions."""
            return False

        def map(self, fn, jobs, chunksize=1):
            """Apply the function to every job in order."""
            return [fn(j) for j in jobs]

    # The readers of extract_segments call the module-level segments_of; it is replaced here, and the
    # RflyMAD flights are read in this process so that the replacement applies and the draws stay ordered.
    X.segments_of = segments_of
    X.Pool = SerialPool
    out = X.extract(sel, X.nasa_median_length())
    rows = []
    for o in out:
        rows.append(dict(canvas=o["canvas"], event=o["event"], valid=o["valid"], p0=o["p0"], p1=o["p1"],
                         start=o["start"], flat=o["flat"], part=o["part"], f=o["f"], duration=o["duration"],
                         domain=o["Dataset"], cls=o["Class"], incident=f"{o['Dataset']}:{o['Event']}",
                         channel=str(o["Channel"]), interval=0, visible=-1))
    print(f"other domains: {len(sel)} channel-events, {len(rows)} canvases", flush=True)
    return rows


# ------------------------------------------------------------------------------------------------ main

def assign_split(meta):
    """HELDOUT of the incidents of every (domain, class) go to the held-out split."""
    split = np.array(["train"] * len(meta), dtype=object)
    for (dom, cls), g in meta.groupby(["domain", "cls"]):
        inc = np.array(sorted(g.incident.unique()))
        # A stable key: the built-in string hash differs between interpreter runs.
        r = np.random.default_rng([SEED, sum(map(ord, dom + "|" + cls))])
        n_out = int(round(HELDOUT * len(inc))) if len(inc) >= 5 else 0
        out = set(r.permutation(inc)[:n_out])
        split[g.index[g.incident.isin(out).values]] = "heldout"
    return split


def save(rows, tag):
    """Save canvases, masks and metadata of one part."""
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(TABLES, exist_ok=True)
    np.save(os.path.join(DATA, f"canvases{tag}.npy"), np.stack([r["canvas"] for r in rows]))
    np.save(os.path.join(DATA, f"event_mask{tag}.npy"), np.stack([r["event"] for r in rows]))
    np.save(os.path.join(DATA, f"valid_mask{tag}.npy"), np.stack([r["valid"] for r in rows]))
    cols = ["domain", "cls", "incident", "channel", "interval", "part", "f", "duration", "p0", "p1", "start", "flat",
            "visible"]
    meta = pd.DataFrame([{k: r[k] for k in cols} for r in rows])
    return meta


def merge():
    """Concatenation of the esa, nasa and other parts (the split is decided inside every (domain, class))."""
    parts = ("_esa", "_nasa", "_other")
    for name in ("canvases", "event_mask", "valid_mask"):
        np.save(os.path.join(DATA, f"{name}.npy"), np.concatenate([np.load(os.path.join(DATA, f"{name}{p}.npy"))
                                                                   for p in parts]))
    meta = pd.concat([pd.read_csv(os.path.join(DATA, f"canvases_meta{p}.csv")) for p in parts], ignore_index=True)
    meta.to_csv(os.path.join(DATA, "canvases_meta.csv"), index=False, lineterminator="\n")
    return meta


def main(which):
    """Build the canvases of one part, or merge the parts into the training set."""
    if which == "merge":
        meta, tag = merge(), ""
    else:
        rows = []
        if which in ("esa", "all"):
            for m in (1, 2, 3):
                rows += esa(m, np.random.default_rng([SEED, m]))
        if which in ("nasa", "all"):
            rows += nasa(np.random.default_rng([SEED, 10]))
        if which in ("other", "all"):
            rows += other(np.random.default_rng([SEED, 20]))
        tag = "" if which == "all" else f"_{which}"
        meta = save(rows, tag)
        meta["split"] = assign_split(meta)
        meta.to_csv(os.path.join(DATA, f"canvases_meta{tag}.csv"), index=False, lineterminator="\n")
    cnt = meta.groupby(["domain", "cls"]).agg(canvases=("part", "size"), incidents=("incident", "nunique"),
                                              channel_events=("channel", lambda c: len(set(zip(
                                                  meta.loc[c.index, "incident"], c, meta.loc[c.index, "interval"])))),
                                              heldout=("split", lambda s: int((s == "heldout").sum())),
                                              median_duration=("duration", "median"),
                                              median_f=("f", "median"),
                                              whole=("part", lambda p: int((p == "whole").sum()))).reset_index()
    cnt.to_csv(os.path.join(TABLES, f"counts_by_domain_class{tag}.csv"), index=False, lineterminator="\n")
    print(cnt.to_string(), flush=True)
    fcnt = meta.groupby(["cls", "f"]).size().unstack(fill_value=0)
    fcnt.to_csv(os.path.join(TABLES, f"counts_by_class_resolution{tag}.csv"), lineterminator="\n")
    print(fcnt.to_string(), flush=True)
    print(meta.groupby("cls").size().reindex(CLASSES, fill_value=0).to_string(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
