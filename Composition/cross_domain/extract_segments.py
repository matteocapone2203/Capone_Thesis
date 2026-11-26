"""Training segments of the four NASA shape classes from the fault datasets of other domains.

The extraction repeats the NASA procedure: windows of 250 samples with stride 100 on the channel
series, min-max normalization over the series, the class detector of the official pipeline on the
window resampled to 10000 samples, and the detected interval resampled to 250 samples.

Differences that the other datasets require:
- Time scale. When a labeled interval is longer than the median NASA labeled interval, the series
  is reduced by block averaging (block of the largest deviation from the series median for Spikes)
  until the interval fits that length, so that a window shows a comparable part of the event.
  The factor never leaves fewer samples than one window (short runs keep a longer interval).
- Normalization span. Runs and flights are normalized over the whole run; the single CATS series is
  normalized over the event with up to 4000 samples on each side, without crossing other events.
- Windows per event. At most four overlapping windows per event, evenly spaced and always including
  the first one, so that long events do not outweigh short ones.

Groups are kept only when the expected false share (control share over real share of the class)
is below 0.25. Spikes are kept only above the 95th percentile of the fault-free Spikes peaks.

Outputs (this folder): segments_new.npy (N, 250), segments_new_meta.csv, tables/*.csv,
figures/fig_new_segments_examples.png.
"""
import ast
import glob
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
NEW = os.path.join(BS, "new_datasets_analysis")
sys.path.insert(0, NEW)
sys.path.insert(0, os.path.join(os.path.dirname(BS), "Scripts", "Utils"))
import common_utils_V3 as cu3  # noqa: E402
from new_common import CACHE, contiguous  # noqa: E402
from taxonomy_rules import classify_corrected  # noqa: E402

TABLES = os.path.join(HERE, "tables")
FIGURES = os.path.join(HERE, "figures")
WIN, STRIDE, L_DET, SEG = 250, 100, 10000, 250
CAP = 4
CTX = 4000
MAX_FALSE = 0.25
WORKERS = 4
SHAPE = ["Bias", "Drifting", "Erratic_Behavior", "Spikes"]
NASA_LABELS = os.path.join(os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets"), r"Scripts\labeled_anomalies.csv")

# Groups of the plan: (dataset, group, class). Spikes groups use the peak threshold.
PLAN = [("CATS", "root-cause channel", c) for c in ["Bias", "Drifting", "Erratic_Behavior", "Spikes"]] + \
       [("Tennessee Eastman", "process variables", c) for c in ["Bias", "Erratic_Behavior", "Spikes"]] + \
       [("Marine Engine Fault", "engine channels", "Drifting")] + \
       [("ALFA", "navigation channels", c) for c in ["Drifting", "Erratic_Behavior"]] + \
       [("RflyMAD", "barometer, fault on the barometer", c) for c in ["Bias", "Drifting", "Erratic_Behavior"]] + \
       [("RflyMAD", "motor outputs, fault on the motor", c) for c in ["Bias", "Drifting"]] + \
       [("RflyMAD", "magnetometer, fault on the magnetometer", "Erratic_Behavior")]


def nasa_median_length():
    """Median length of the NASA labeled anomalies, in samples."""
    lab = pd.read_csv(NASA_LABELS)
    lens = [b - a + 1 for s in lab["anomaly_sequences"] for a, b in ast.literal_eval(s)]
    return int(np.median(lens))


def reduce_series(x, s, e, cls, lmax):
    """Series reduced by an integer factor so that the interval [s, e] spans at most lmax samples."""
    # The factor is capped so that the reduced series still holds one full window (short runs).
    f = min(int(np.ceil((e - s + 1) / lmax)), max(1, len(x) // WIN))
    if f <= 1:
        return x, s, e, 1
    n = len(x) // f * f
    blk = x[:n].reshape(-1, f)
    if cls == "Spikes":
        dev = np.abs(blk - np.median(x))
        y = blk[np.arange(len(blk)), np.argmax(dev, axis=1)]
    else:
        y = blk.mean(axis=1)
    return y, s // f, min(e // f, len(y) - 1), f


def segments_of(x, s, e, cls, lmax, lo_lim=None, hi_lim=None):
    """Windows and segments of one labeled interval [s, e] of series x (0-based, inclusive)."""
    x = np.asarray(x, dtype=np.float64)
    if lo_lim is not None:
        # Single long series: keep the event with context, without other events.
        a = max(lo_lim, s - CTX * max(1, int(np.ceil((e - s + 1) / lmax))))
        b = min(hi_lim, e + CTX * max(1, int(np.ceil((e - s + 1) / lmax))))
        x, s, e = x[a:b + 1], s - a, e - a
    y, s1, e1, f = reduce_series(x, s, e, cls, lmax)
    if len(y) < WIN:
        return []
    gmin, gmax = float(np.min(y)), float(np.max(y))
    if gmax - gmin <= 0:
        return []
    starts = np.arange(0, len(y) - WIN + 1, STRIDE)
    over = [st for st in starts if max(st, s1) <= min(st + WIN - 1, e1)]
    if not over:
        return []
    pick = sorted(set(np.round(np.linspace(0, len(over) - 1, min(CAP, len(over)))).astype(int)))
    out = []
    for i in pick:
        st = over[i]
        w = y[st:st + WIN]
        if np.std(w) < 1e-10:
            continue
        wn = (w - gmin) / (gmax - gmin)
        wl = np.interp(np.linspace(0, 1, L_DET), np.linspace(0, 1, WIN), wn).astype(np.float32)
        lo, hi = cu3.detect_anomaly_segment(wl, cls)
        seg = np.interp(np.linspace(0, 1, SEG), np.linspace(0, 1, hi - lo + 1), wl[lo:hi + 1]).astype(np.float32)
        out.append(dict(seg=seg, win=wn.astype(np.float32), Factor=f, WinStart=int(st), SegLo=int(lo), SegHi=int(hi)))
    return out


def peak_of(x, ranges, k):
    """Peak excursion of one labeled range relative to its reference level and scale."""
    c = classify_corrected(x, ranges, k)
    s, e = ranges[k]
    return float(np.max(np.abs(np.asarray(x[s:e + 1], dtype=float) - c["mu_ref"])) / c["scale"])


def q95(dataset, group):
    """Upper 95 percent quantile of the control peaks of one dataset group."""
    p = pd.read_csv(os.path.join(CACHE, "noise_peaks.csv"))
    c = p[(p["Dataset"] == dataset) & (p["Group"] == group) & (p["Kind"] == "control") & (p["Class"] == "Spikes")]
    return float(np.quantile(c["Peak"], 0.95)), len(c), int((c["Peak"] > np.quantile(c["Peak"], 0.95)).sum())


# ---------------------------------------------------------------------------------------------
# Real and control rows of each group
# ---------------------------------------------------------------------------------------------

def group_rows():
    """Real and control channel-event tables per (dataset, group)."""
    g = {}
    ev, ct = pd.read_csv(os.path.join(CACHE, "cats_events.csv")), pd.read_csv(os.path.join(CACHE, "cats_control.csv"))
    g[("CATS", "root-cause channel")] = (ev[ev["Role"] == "root cause"], ct[ct["Role"] == "root cause"])
    g[("Tennessee Eastman", "process variables")] = (pd.read_csv(os.path.join(CACHE, "tep_events.csv")),
                                                     pd.read_csv(os.path.join(CACHE, "tep_control.csv")))
    g[("Marine Engine Fault", "engine channels")] = (pd.read_csv(os.path.join(CACHE, "marine_events.csv")),
                                                     pd.read_csv(os.path.join(CACHE, "marine_control.csv")))
    g[("ALFA", "navigation channels")] = (pd.read_csv(os.path.join(CACHE, "alfa_events.csv")),
                                          pd.read_csv(os.path.join(CACHE, "alfa_control.csv")))
    ev, ct = pd.read_csv(os.path.join(CACHE, "rfly_events.csv")), pd.read_csv(os.path.join(CACHE, "rfly_control.csv"))
    for tg, name in (("barometer", "barometer, fault on the barometer"), ("motor", "motor outputs, fault on the motor"),
                     ("magnetometer", "magnetometer, fault on the magnetometer")):
        g[("RflyMAD", name)] = (ev[(ev["Role"] == "target") & (ev["Target"] == tg)], ct[ct["Group"] == tg])
    return g


# ---------------------------------------------------------------------------------------------
# Signal readers
# ---------------------------------------------------------------------------------------------

def rfly_job(job):
    """Segments of the selected events of one RflyMAD flight."""
    from rfly_classify import CHANNELS, ROOT, read_topic
    zname, prefix, rows, lmax = job
    col = {name: (topic, c) for topic, c, name, _ in CHANNELS}
    out = []
    with zipfile.ZipFile(os.path.join(ROOT, zname)) as z:
        cache = {}
        for r in rows:
            topic, c = col[r["Channel"]]
            if topic not in cache:
                cache[topic] = read_topic(z, prefix, topic, [cc for tp, cc, _, _ in CHANNELS if tp == topic])
            d = cache[topic]
            x, _ = contiguous(d[c].to_numpy())
            for q in segments_of(x, int(r["Start"]), int(r["End"]), r["Class"], lmax):
                out.append({**r, **q})
    return out


def extract(sel, lmax):
    """Segments of every selected channel-event, one list of dicts."""
    out = []
    # CATS: one series, other events bound the context.
    s = sel[sel["Dataset"] == "CATS"]
    if len(s):
        m = sio.loadmat(os.path.join(CACHE, "cats_data.mat"))
        names = [str(n[0]) if not isinstance(n, str) else n for n in m["numeric_names"].ravel()]
        X = pd.DataFrame(m["X"], columns=names)
        allev = pd.read_csv(os.path.join(CACHE, "cats_events.csv"))[["Event", "Start", "End"]].drop_duplicates()
        allev = allev.sort_values("Start").reset_index(drop=True)
        for _, r in s.iterrows():
            k = int(np.flatnonzero(allev["Event"].to_numpy() == r["Event"])[0])
            lo = int(allev["End"].iloc[k - 1]) + 1 if k > 0 else 0
            hi = int(allev["Start"].iloc[k + 1]) - 1 if k + 1 < len(allev) else len(X) - 1
            x = X[r["Channel"]].to_numpy(dtype=float)
            for q in segments_of(x, int(r["Start"]), int(r["End"]), r["Class"], lmax, lo, hi):
                out.append({**r.to_dict(), **q})
        del X, m
    # Tennessee Eastman: one run per event.
    s = sel[sel["Dataset"] == "Tennessee Eastman"]
    if len(s):
        f = np.load(os.path.join(CACHE, "tep_faulty_testing.npz"))
        names = [str(n) for n in f["names"]]
        fi = {f"fault{int(a)}-run{int(b)}": i for i, (a, b) in enumerate(zip(f["fault"], f["run"]))}
        X = f["X"]
        for _, r in s.iterrows():
            x = X[fi[r["Event"]]][:, names.index(r["Channel"])].astype(float)
            for q in segments_of(x, int(r["Start"]), int(r["End"]), r["Class"], lmax):
                out.append({**r.to_dict(), **q})
    # Marine: one run per event.
    s = sel[sel["Dataset"] == "Marine Engine Fault"]
    if len(s):
        from marine_classify import ROOT, read
        files = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(ROOT, "*", "*.csv"))}
        for ev_name, g in s.groupby("Event"):
            d = read(files[ev_name])
            for _, r in g.iterrows():
                x, _ = contiguous(pd.to_numeric(d[r["Channel"]], errors="coerce").to_numpy())
                for q in segments_of(x, int(r["Start"]), int(r["End"]), r["Class"], lmax):
                    out.append({**r.to_dict(), **q})
    # ALFA: one flight per event.
    s = sel[sel["Dataset"] == "ALFA"]
    if len(s):
        from alfa_classify import CHANNELS, ROOT
        col = {label: (name, c) for name, c, label in CHANNELS}
        for _, r in s.iterrows():
            name, c = col[r["Channel"]]
            d = pd.read_csv(glob.glob(os.path.join(ROOT, r["Event"], f"*mavros-{name}.csv"))[0])
            x, _ = contiguous(d[c].to_numpy())
            for q in segments_of(x, int(r["Start"]), int(r["End"]), r["Class"], lmax):
                out.append({**r.to_dict(), **q})
    # RflyMAD: flights read from the zip archives in parallel.
    s = sel[sel["Dataset"] == "RflyMAD"]
    if len(s):
        idx = pd.read_csv(os.path.join(CACHE, "rfly_index.csv"))
        loc = {r.Flight: (r.Zip, r.LogPrefix) for r in idx.itertuples()}
        jobs = [(loc[fl][0], loc[fl][1], [r.to_dict() for _, r in g.iterrows()], lmax) for fl, g in s.groupby("Event")]
        with Pool(WORKERS) as pool:
            for rr in pool.map(rfly_job, jobs, chunksize=2):
                out += rr
    return out


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------

def main():
    """Extract the segments of the four NASA shape classes from the other-sector datasets."""
    os.makedirs(TABLES, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    lmax = nasa_median_length()
    print("median NASA labeled interval:", lmax, flush=True)
    groups = group_rows()

    # Spikes peaks above the fault-free 95th percentile (CATS root channel, Tennessee Eastman).
    spikes_keep = {}
    m = sio.loadmat(os.path.join(CACHE, "cats_data.mat"))
    names = [str(n[0]) if not isinstance(n, str) else n for n in m["numeric_names"].ravel()]
    X = pd.DataFrame(m["X"], columns=names)
    allev = pd.read_csv(os.path.join(CACHE, "cats_events.csv"))[["Event", "Start", "End"]].drop_duplicates().sort_values("Event")
    rlist = list(zip(allev["Start"].astype(int), allev["End"].astype(int)))
    kidx = {int(e): i for i, e in enumerate(allev["Event"])}
    real, _ = groups[("CATS", "root-cause channel")]
    thr, nc, nc_above = q95("CATS", "root-cause channel")
    rs = real[real["Class"] == "Spikes"]
    pk = np.array([peak_of(X[r["Channel"]].to_numpy(dtype=float), rlist, kidx[int(r["Event"])]) for _, r in rs.iterrows()])
    spikes_keep[("CATS", "root-cause channel")] = (rs.index[pk > thr], thr, nc_above)
    print("CATS Spikes peaks:", len(pk), "above", int((pk > thr).sum()), flush=True)
    del X, m
    f = np.load(os.path.join(CACHE, "tep_faulty_testing.npz"))
    tnames = [str(n) for n in f["names"]]
    fi = {f"fault{int(a)}-run{int(b)}": i for i, (a, b) in enumerate(zip(f["fault"], f["run"]))}
    # The archive member is decompressed once; every f["X"] access would read it again.
    TX = f["X"]
    real, _ = groups[("Tennessee Eastman", "process variables")]
    thr, nc, nc_above = q95("Tennessee Eastman", "process variables")
    rs = real[real["Class"] == "Spikes"]
    pk = np.array([peak_of(TX[fi[r["Event"]]][:, tnames.index(r["Channel"])].astype(float),
                           [(int(r["Start"]), int(r["End"]))], 0) for _, r in rs.iterrows()])
    spikes_keep[("Tennessee Eastman", "process variables")] = (rs.index[pk > thr], thr, nc_above)
    print("Tennessee Eastman Spikes peaks:", len(pk), "above", int((pk > thr).sum()), flush=True)
    del TX

    # Expected false share per planned group.
    frows, sel = [], []
    for ds, grp, cls in PLAN:
        real, ctrl = groups[(ds, grp)]
        n_r, n_c = len(real), len(ctrl)
        if cls == "Spikes":
            keep_idx, thr, c_above = spikes_keep[(ds, grp)]
            k_r, k_c = len(keep_idx), c_above
            rows = real.loc[keep_idx]
            note = f"peak above the fault-free 95th percentile ({thr:.1f} scale units)"
        else:
            k_r, k_c = int((real["Class"] == cls).sum()), int((ctrl["Class"] == cls).sum())
            rows = real[real["Class"] == cls]
            note = ""
        p, pc = k_r / n_r, k_c / n_c
        se = np.sqrt(p * (1 - p) / n_r + pc * (1 - pc) / n_c)
        false = min(pc / p, 1.0) if p > 0 else np.nan
        kept = bool(p > 0 and false < MAX_FALSE)
        frows.append({"Dataset": ds, "Channels": grp, "Class": cls, "Real channel-events": n_r, "Real with class": k_r,
                      "Control channel-events": n_c, "Control with class": k_c, "Real share": p, "Control share": pc,
                      "Above control": bool(p - pc > 2 * se), "Expected false share": false, "Kept": kept, "Note": note})
        if kept:
            sel.append(rows.assign(Dataset=ds, Group=grp, Class=cls))
    ft = pd.DataFrame(frows)
    ft.to_csv(os.path.join(TABLES, "false_share_by_group.csv"), index=False, lineterminator="\n")
    print(ft[["Dataset", "Channels", "Class", "Real with class", "Control with class", "Expected false share", "Kept"]]
          .to_string(), flush=True)
    sel = pd.concat(sel, ignore_index=True)
    keepcols = ["Dataset", "Group", "Class", "Event", "Channel", "Start", "End"]
    sel = sel[keepcols]

    out = extract(sel, lmax)
    segs = np.stack([o["seg"] for o in out])
    wins = np.stack([o["win"] for o in out])
    meta = pd.DataFrame([{k: v for k, v in o.items() if k not in ("seg", "win")} for o in out])
    ok = np.all(np.isfinite(segs), axis=1)
    segs, wins, meta = segs[ok], wins[ok], meta[ok].reset_index(drop=True)
    np.save(os.path.join(HERE, "segments_new.npy"), segs)
    np.save(os.path.join(HERE, "windows_new.npy"), wins)
    meta.to_csv(os.path.join(HERE, "segments_new_meta.csv"), index=False, lineterminator="\n")

    meta["ChannelEvent"] = meta["Event"].astype(str) + " | " + meta["Channel"].astype(str)
    cnt = meta.groupby(["Class", "Dataset", "Group"]).agg(Events=("ChannelEvent", "nunique"),
                                                          Segments=("Event", "size"),
                                                          ReductionFactorMedian=("Factor", "median")).reset_index()
    cnt.to_csv(os.path.join(TABLES, "segments_by_group.csv"), index=False, lineterminator="\n")
    tot = meta.groupby("Class").size().reindex(SHAPE, fill_value=0)
    print(cnt.to_string(), flush=True)
    print(tot.to_string(), flush=True)

    # Shape statistics against the NASA segments of the same class.
    nas = np.load(os.path.join(BS, "cache", "segments.npy"))
    pm = pd.read_csv(os.path.join(BS, "cache", "pool_meta.csv"))
    srows = []
    for c in SHAPE:
        for name, s in (("NASA", nas[pm["cls"].values == c]), ("other domains", segs[meta["Class"].values == c])):
            if len(s) == 0:
                continue
            rng = s.max(1) - s.min(1)
            d1 = np.abs(np.diff(s, axis=1)).mean(1)
            srows.append({"Class": c, "Source": name, "Segments": len(s), "Median range": float(np.median(rng)),
                          "Median level": float(np.median(s.mean(1))),
                          "Median mean absolute step": float(np.median(d1))})
    pd.DataFrame(srows).to_csv(os.path.join(TABLES, "segment_shape_stats.csv"), index=False, lineterminator="\n")
    print(pd.DataFrame(srows).to_string(), flush=True)
    figure(segs, meta, nas, pm)


def figure(segs, meta, nas, pm):
    """Figure of example extracted segments next to NASA segments."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(7)
    ncol = 6
    fig, axes = plt.subplots(len(SHAPE) * 2, ncol, figsize=(12, 13), sharey=True)
    t = np.arange(SEG)
    for ci, c in enumerate(SHAPE):
        for row, (label, s, m) in enumerate((("NASA", nas[pm["cls"].values == c], None),
                                             ("other domains", segs[meta["Class"].values == c],
                                              meta[meta["Class"].values == c].reset_index(drop=True)))):
            ax_row = axes[2 * ci + row]
            pick = rng.choice(len(s), size=min(ncol, len(s)), replace=False) if len(s) else []
            for j, ax in enumerate(ax_row):
                ax.tick_params(labelsize=6)
                if j >= len(pick):
                    ax.axis("off")
                    continue
                ax.plot(t, s[pick[j]], lw=0.8, color="#1f4e79" if row == 0 else "#b45309")
                ax.set_ylim(-0.05, 1.05)
                title = f"{c}, {label}" if j == 0 else ""
                if m is not None:
                    title = (title + "\n" if title else "") + m.loc[pick[j], "Dataset"]
                ax.set_title(title, fontsize=7)
    fig.suptitle("Training segments drawn at random: NASA (blue) and the datasets of other domains (orange)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "fig_new_segments_examples.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
