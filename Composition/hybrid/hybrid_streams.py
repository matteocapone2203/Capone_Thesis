"""
Long synthetic streams of the held-out ESA Mission 1 channels with the hybrid
event layer, against the same streams with the channel renewal layer.

The composition is the one of longrun/stream_compose.py (background from the
window parameters of a source channel, satellite signal of a long run of the
satellite model, adopted shapes scaled and tilted with the raw scale and
steps of a source interval, acquisition texture), with two differences:

  marks     the raw scale and steps of the source intervals are matched to
            the intervals by position. In stream_compose.py they are looked
            up by event identifier, which repeats rows when a channel holds
            several intervals of one event (48 of the 58 channels), so the
            scale and steps of a placed shape could come from another
            interval of the same channel. Both layers below use the
            positional match.
  layers    renewal   the intervals and sources of stream_compose.py (same
                      random stream, so the same intervals)
            hybrid    the incident plan of hybrid_events.py (first draw of the
                      full variant); the source of a held-out channel is its
                      fitting partner, and every interval takes the scale and
                      steps of the source interval it was copied from

The comparator of independent windows is not composed. Window statistics and
real-half ratios are those of stream_compose.py. For seed 0 the descriptors
and labels of every held-out channel are stored, and the sliding-window
detector of timing_model/timing_metrics.py is run on the real held-out
channels, on both layers and on the stored streams of stream_compose.py.

Outputs (hybrid/results):
  hybrid_stream_seeds_<layer><tag>.csv     distances per seed and statistic
  hybrid_stream_table_<layer><tag>.csv     mean distances and ratios
  hybrid_stream_channels_<layer><tag>.npz  descriptors and labels, seed 0
  hybrid_stream_windows_<layer><tag>.npz   normalized windows of seed 0 (up to
                                           40 labeled and as many nominal per
                                           channel), with index and label
  hybrid_detector_channels.csv, hybrid_detector_table.csv,
  hybrid_detector_distances.csv            detector metrics (seed 0)

Usage: python hybrid_streams.py <renewal|hybrid> [run.mat]
       python hybrid_streams.py smoke <renewal|hybrid> [run.mat]
       python hybrid_streams.py detector
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
LONGRUN = os.path.join(BS, "longrun")
sys.path.insert(0, LONGRUN)
sys.path.insert(0, BS)
sys.path.insert(0, os.path.join(BS, "timing_model"))
import event_process as EP  # noqa: E402
import stream_compose as SC  # noqa: E402

OUT = os.path.join(HERE, "results")
WORKERS = 3
SEEDS = range(3)
SAVE_LABELED = 40


def positional_marks():
    """Category, raw scale and signed steps of every real interval, in the onset order of event_process.load."""
    ev = pd.read_csv(os.path.join(SC.CACHE, "real_M1_events.csv"))
    steps = pd.read_csv(os.path.join(SC.CACHE, "real_M1_event_steps.csv"))
    marks = {}
    for c, e in ev.groupby("channel"):
        s = steps[steps.channel == c].reset_index(drop=True)
        assert len(s) == len(e) and (s.id.values == e.id.values).all(), c
        s.index = e.index
        s = s.loc[e.sort_values("u0").index]
        marks[c] = (s.cat.map(EP.CATS.index).values, s.scale.values, s.jl.values, s.jr.values)
    return marks


_ORIG_WINDOWS_OUT = SC.windows_out
_W = {}


def windows_out_saving(x, st):
    """Descriptors of stream_compose.windows_out; the windows listed in _W['keep'] are also kept, normalized."""
    feat, ov = _ORIG_WINDOWS_OUT(x, st)
    for k in _W.get("keep", ()):
        w = x[st[k]:st[k] + SC.WINDOW]
        _W["out"][k] = ((w - w.min()) / max(float(np.ptp(w)), SC.FLOOR)).astype(np.float16)
    return feat, ov


def init(run_path):
    """Initialize the composition state of a worker process with the positional marks."""
    SC.init(run_path)
    SC._G["marks"] = positional_marks()
    SC.windows_out = windows_out_saving


def chosen_windows(task):
    """Up to SAVE_LABELED labeled windows and as many nominal windows of the stream (seed 0 only)."""
    if task["seed"] != 0:
        return []
    lab = EP.window_view(task["starts"], task["cat"], task["u0"], task["u1"])[0]
    rng = np.random.default_rng([task["seed"], task["key"], 3])
    a, b = np.flatnonzero(lab < EP.NOMINAL), np.flatnonzero(lab == EP.NOMINAL)
    a = rng.choice(a, min(len(a), SAVE_LABELED), replace=False) if len(a) else a
    b = rng.choice(b, min(len(b), max(len(a), 5)), replace=False) if len(b) else b
    return sorted(np.r_[a, b].astype(int).tolist())


def compose(task):
    """Compose the stream of one channel task and keep the chosen windows."""
    t0 = time.time()
    rng = np.random.default_rng([task["seed"], task["key"], 1])
    _W["keep"], _W["out"] = chosen_windows(task), {}
    feat = SC.stream(task, rng)
    return dict(channel=task["channel"], stream=feat, windows=dict(_W["out"]), seconds=time.time() - t0)


def hybrid_tasks(seed, ref, fit, starts):
    """Channel tasks of the streams built from the hybrid incident plan of one seed."""
    plan = pd.read_csv(os.path.join(OUT, f"hybrid_plan_seed{seed}.csv"))
    partner = pd.read_csv(os.path.join(OUT, f"hybrid_mapping_seed{seed}.csv")).set_index("channel").source
    tasks = []
    for i, c in enumerate(ref):
        p = plan[plan.channel == c].sort_values("u0")
        src = partner[c]
        assert (p.source == src).all(), c
        tasks.append(dict(channel=c, source=src, fit=list(fit), starts=starts[c],
                          cat=p.cat.map(EP.CATS.index).values.astype(int), u0=p.u0.values, u1=p.u1.values,
                          src=p.position.values.astype(int), seed=seed, key=i))
    return tasks


def main(layer, run_path, smoke=False):
    """Compose the long streams of one layer, optionally as a short smoke test."""
    os.makedirs(OUT, exist_ok=True)
    ch, starts, events = EP.load()
    win = SC.window_table()
    params = {c: d for c, d in win.groupby("channel")}
    names = np.unique(ch.index.values)
    rows, store, wins = [], {}, {}
    for s in ([0] if smoke else SEEDS):
        rs = np.random.default_rng(s)
        half = set(rs.choice(names, len(names) // 2, replace=False))
        ref = [c for c in names if c in half]
        fit = [c for c in names if c not in half]
        rng = np.random.default_rng(5000 + s)
        if layer == "renewal":
            tasks = SC.tasks_for(s, ref, fit, ch, starts, events, rng)
        else:
            tasks = hybrid_tasks(s, ref, fit, starts)
        if smoke:
            keep = set(sorted(ref, key=lambda c: len(starts[c]))[:2])
            tasks = [t for t in tasks if t["channel"] in keep]
            ref = [c for c in ref if c in keep]
        SC.build_shapes(tasks, s, rng)
        t0 = time.time()
        res = {}
        with Pool(min(WORKERS, len(tasks)), initializer=init, initargs=(run_path,)) as p:
            for r in p.imap_unordered(compose, tasks):
                res[r["channel"]] = r
                print(f"{layer} seed {s} {r['channel']:12s} {len(starts[r['channel']]):5d} windows {r['seconds']:6.0f}s "
                      f"({len(res)}/{len(tasks)}, {time.time() - t0:.0f}s)", flush=True)
        labels = {t["channel"]: EP.window_view(starts[t["channel"]], t["cat"], t["u0"], t["u1"])[0] for t in tasks}
        real_ref = SC.statistics(SC.real_channels(ref, starts, events, params))
        sets = {"real (other half)": SC.statistics(SC.real_channels(fit, starts, events, params)),
                f"stream, {layer} layer": SC.statistics([(*res[c]["stream"], labels[c], starts[c].astype(int)) for c in ref])}
        for g, st in sets.items():
            for k, v in SC.distances(st, real_ref).items():
                rows.append(dict(seed=s, generator=g, statistic=k, W1=v))
        if s == 0:
            for c in ref:
                p = params[c]
                store[f"{c}__real"] = np.column_stack([p[SC.FEATURES].values, EP.window_view(starts[c], *events[c])[0]])
                store[f"{c}__stream"] = np.column_stack([res[c]["stream"][0], labels[c]])
                kk = sorted(res[c]["windows"])
                if kk:
                    wins[f"{c}__index"] = np.array(kk, dtype=int)
                    wins[f"{c}__label"] = labels[c][kk]
                    wins[f"{c}__x"] = np.stack([res[c]["windows"][k] for k in kk])
    r = pd.DataFrame(rows)
    same = os.path.normcase(os.path.abspath(run_path)) == os.path.normcase(SC.RUN)
    tag = ("_smoke" if smoke else "") + ("" if same else "_" + os.path.splitext(os.path.basename(run_path))[0])
    r.to_csv(os.path.join(OUT, f"hybrid_stream_seeds_{layer}{tag}.csv"), index=False)
    m = r.groupby(["statistic", "generator"]).W1.mean().reset_index()
    base = m[m.generator == "real (other half)"].set_index("statistic").W1
    m["ratio"] = m.W1 / m.statistic.map(base)
    m.to_csv(os.path.join(OUT, f"hybrid_stream_table_{layer}{tag}.csv"), index=False)
    np.savez(os.path.join(OUT, f"hybrid_stream_channels_{layer}{tag}.npz"), **store)
    np.savez_compressed(os.path.join(OUT, f"hybrid_stream_windows_{layer}{tag}.npz"), **wins)
    pd.set_option("display.width", 200)
    print(m.pivot(index="statistic", columns="generator", values="ratio").round(2), flush=True)


def detector():
    """Run the sliding-window detector on the streams of the hybrid layer."""
    import timing_metrics as TM
    ch, starts, events = EP.load()
    names = np.unique(ch.index.values)
    half = set(np.random.default_rng(0).choice(names, len(names) // 2, replace=False))
    fit = [c for c in names if c not in half]
    p = pd.read_csv(os.path.join(LONGRUN, "cache", "real_M1_params.csv"), usecols=["channel", "start"] + TM.FEATURES)
    prm = {c: d.sort_values("start") for c, d in p.groupby("channel")}
    sources = {}
    zr = np.load(os.path.join(OUT, "hybrid_stream_channels_renewal.npz"))
    ref = sorted({k.split("__")[0] for k in zr.keys()})
    assert set(ref) == half
    sources["real (held-out half)"] = {c: zr[f"{c}__real"] for c in ref}
    sources["real (other half)"] = {}
    for c in fit:
        d = prm[c]
        sources["real (other half)"][c] = np.column_stack([d[TM.FEATURES].values, EP.window_view(starts[c], *events[c])[0]])
    files = {"stream, renewal layer": "hybrid_stream_channels_renewal.npz",
             "stream, hybrid layer": "hybrid_stream_channels_hybrid.npz"}
    for name, f in files.items():
        z = np.load(os.path.join(OUT, f))
        sources[name] = {c: z[f"{c}__stream"] for c in ref}
    z0 = np.load(os.path.join(LONGRUN, "results", "stream_channels.npz"))
    sources["stream, renewal layer, stored (identifier marks)"] = {c: z0[f"{c}__stream"] for c in ref}
    rows, gaps = [], {}
    for name, chans in sources.items():
        gaps[name] = []
        for c, A in chans.items():
            F, lab = np.nan_to_num(A[:, :len(TM.FEATURES)]), A[:, len(TM.FEATURES)] < EP.NOMINAL
            score, _ = TM.detect(F)
            for zz in (TM.Z,) + TM.Z_SENS:
                met, ia = TM.detector_metrics(score, lab, zz)
                rows.append(dict(source=name, channel=c, z=zz, **met))
                if zz == TM.Z:
                    gaps[name] += ia
        print(f"detector: {name} done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "hybrid_detector_channels.csv"), index=False)
    keys = ["alarm_share", "precision", "recall", "F1", "runs_detected", "delay", "labeled_share"]
    t = d.groupby(["z", "source"])[keys].median()
    main_ = d[d.z == TM.Z]
    ref_rows = main_[main_.source == "real (held-out half)"]
    dist_rows = []
    for name in sources:
        x = main_[main_.source == name]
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
    t.to_csv(os.path.join(OUT, "hybrid_detector_table.csv"))
    dt.to_csv(os.path.join(OUT, "hybrid_detector_distances.csv"))
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())
    print(dt.round(3).to_string())


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "detector":
        detector()
    else:
        smoke = bool(args) and args[0] == "smoke"
        if smoke:
            args = args[1:]
        layer = args[0]
        assert layer in ("renewal", "hybrid")
        main(layer, args[1] if len(args) > 1 else SC.RUN, smoke)
