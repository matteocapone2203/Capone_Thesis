"""
Single command that generates mission 1 long streams with the frozen
configuration, in a size chosen by the caller.

The configuration is the one recorded in generated_stream/adopted_timing.py
and in its manifest: incident onsets of the frozen incident process, marks
generated from scratch with interval lengths in samples of the source channel,
shapes of the generator in use at source amplitude, corrected background of
background_chain/adopted_stream_background.py on a Simulink day run. Nothing
of the generation is reimplemented here: the plan is produced by
generated_plan.main and the streams by stream_background.stream_bg, the same
functions that produced the frozen plans and the evaluated streams.

Size
  splits   channel splits 0 to 5 (held-out half of 38 channels each)
  draws    incident plans per split; draw 0 is the frozen plan, draws 1, 2,
           ... are further samples of the same frozen process (the sequence
           of draws is fixed, so draw d is the same whatever the number of
           draws requested)
  days     Simulink day runs of the satellite model used as slow background
           (1 = longrun/day_seed1.mat, 2 and 3 = day_seed2.mat, day_seed3.mat)
One stream (one split, one draw, one day) holds about 3.7e8 samples, 1.5 GB
in float32.

Random streams
  draw 0   shapes default_rng(5000 + split), composition
           default_rng([split, channel key, 1]), as in the evaluated streams
  draw d   shapes default_rng([5000 + split, d]), composition
           default_rng([split, channel key, 1, d])

Steps
  1 the frozen manifest is verified (adopted_timing.verify); any changed or
    missing file stops the command
  2 plans of every split and draw are generated; draw 0 must be byte
    identical to the frozen plan and mapping, otherwise the command stops
  3 streams are composed in worker processes and written as raw signals
  4 manifest.json records arguments, checks, file sizes and SHA-256 hashes

Outputs (new folder, never overwritten)
  <out>/plans/plan_split<s>_draw<d>.csv, mapping_split<s>_draw<d>.csv
  <out>/split<s>/draw<d>/schedule.csv   injection list: channel, source
        channel, category, u0, u1 (fractional sample positions of the plan),
        first and last sample written, source interval
  <out>/split<s>/draw<d>/windows.csv    dataset windows: channel, window,
        start sample, label (Anomaly, Rare_Event, Comm_Gap, nominal)
  <out>/split<s>/draw<d>/day<k>/<channel>.npy   raw stream of the channel
  <out>/manifest.json

Check (python generate_frozen.py check): for split 0, draw 0 and day 1 the
descriptors and labels of the shortest channels holding at least one planned
interval are recomputed and compared
with the stored stream evaluation of the frozen layer
(background_chain/results/streams/hybrid_stream_channels_<layer>.npz); the
result goes to results/check_<date and time>.json.

Usage:
  python generate_frozen.py generate --out NAME [--splits 0 1] [--draws 1]
                            [--days 1 2 3] [--workers 3] [--dtype float32]
  python generate_frozen.py check [--channels 3]
  python generate_frozen.py estimate [--splits ...] [--draws N] [--days ...]
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
GEN = os.path.join(BS, "generated_stream")
sys.path.insert(0, GEN)
sys.path.insert(0, os.path.join(BS, "background_chain"))
import stream_background as SB  # noqa: E402
import adopted_timing as AT  # noqa: E402

HS, SC = SB.HS, SB.SC
EP = HS.EP
OUTPUT = os.path.join(HERE, "output")
RESULTS = os.path.join(HERE, "results")
DAYS = {1: SC.RUN, 2: os.path.join(BS, "longrun", "day_seed2.mat"), 3: os.path.join(BS, "longrun", "day_seed3.mat")}
STORED = os.path.join(BS, "background_chain", "results", "streams", f"hybrid_stream_channels_{AT.LAYER}.npz")
LABELS = EP.CATS + ["nominal"]
MAX_WORKERS = 3
MIN_FREE_GB = 10.0


def sha256(path):
    """SHA-256 digest of a file, read in blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def split_channels(split, names):
    """Split the channel names into two halves with a fixed seed."""
    half = set(np.random.default_rng(split).choice(names, len(names) // 2, replace=False))
    return [c for c in names if c in half], [c for c in names if c not in half]


def stream_samples(splits, starts, names):
    """Samples of one stream (all held-out channels) for every split."""
    return {s: sum(int(starts[c][-1]) + EP.WINDOW for c in split_channels(s, names)[0]) for s in splits}


# ------------------------------------------------------------------------------------------------- plans

def make_plans(splits, draws, folder):
    """Plans and mappings of every split and draw, through generated_plan.main with the frozen variant."""
    import generated_plan as GP
    import generated_plan_samples as GPS

    os.makedirs(folder)
    calls = [(s, d) for s in splits for d in range(draws)]
    state = {"i": 0}
    original = GPS.place_generated

    def capture(gen, ref, *args, **kwargs):
        """Pairing call that records the drawn source and partner."""
        syn, src, partner = original(gen, ref, *args, **kwargs)
        s, d = calls[state["i"]]
        state["i"] += 1
        plan = [dict(channel=c, source=a, position=p, cat=EP.CATS[k], u0=u0, u1=u1)
                for c in ref for (a, p), k, u0, u1 in zip(src[c], *syn[c])]
        pd.DataFrame(plan, columns=["channel", "source", "position", "cat", "u0", "u1"]).to_csv(
            os.path.join(folder, f"plan_split{s}_draw{d}.csv"), index=False, lineterminator="\n")
        pd.DataFrame(sorted(partner.items()), columns=["channel", "source"]).to_csv(
            os.path.join(folder, f"mapping_split{s}_draw{d}.csv"), index=False, lineterminator="\n")
        return syn, src, partner

    EP.SEEDS, EP.N_DRAWS = list(splits), draws
    GP.OUT = os.path.join(folder, "summary")
    GP.VARIANT_NAMES["betad"] = (GPS.PREFIX, GPS.NAME)
    GP.place_generated = capture
    argv = sys.argv
    sys.argv = [argv[0], "--variant", "betad"]
    try:
        GP.main()
    finally:
        sys.argv = argv
    assert state["i"] == len(calls), (state["i"], len(calls))
    same = {}
    for s in splits:
        for kind, frozen in (("plan", AT.PLAN), ("mapping", AT.MAPPING)):
            same[f"{kind} split {s}"] = (sha256(os.path.join(folder, f"{kind}_split{s}_draw0.csv"))
                                         == sha256(frozen.format(seed=s)))
    return same


def read_tasks(folder, split, draw, ref, fit, starts):
    """Stream tasks of one plan, as generated_streams.generated_tasks builds them from the plan files."""
    plan = pd.read_csv(os.path.join(folder, f"plan_split{split}_draw{draw}.csv"))
    partner = pd.read_csv(os.path.join(folder, f"mapping_split{split}_draw{draw}.csv")).set_index("channel").source
    tasks = []
    for i, c in enumerate(ref):
        p = plan[plan.channel == c].sort_values("u0")
        src = partner[c]
        assert (p.source == src).all(), c
        tasks.append(dict(channel=c, source=src, fit=list(fit), starts=starts[c],
                          cat=p.cat.map(EP.CATS.index).values.astype(int), u0=p.u0.values, u1=p.u1.values,
                          src=p.position.values.astype(int), seed=split, key=i))
    return tasks


def shapes_rng(split, draw):
    """Random generator of the shape draws of one split and draw index."""
    return np.random.default_rng(5000 + split) if draw == 0 else np.random.default_rng([5000 + split, draw])


def schedule_table(tasks):
    """Schedule table of the generated faults of every channel task."""
    rows = []
    for t in tasks:
        length = int(t["starts"][-1]) + EP.WINDOW
        for k, u0, u1, p in zip(t["cat"], t["u0"], t["u1"], t["src"]):
            a, b = SC.span(u0, u1, length)
            rows.append(dict(channel=t["channel"], source_channel=t["source"], category=EP.CATS[k], u0=u0, u1=u1,
                             first_sample=a, last_sample=b, source_interval=int(p)))
    return pd.DataFrame(rows)


def window_table(tasks):
    """Window table with the labels of the generated streams."""
    parts = []
    for t in tasks:
        lab = EP.window_view(t["starts"], t["cat"], t["u0"], t["u1"])[0]
        parts.append(pd.DataFrame(dict(channel=t["channel"], window=np.arange(len(lab)),
                                       start=t["starts"].astype(np.int64), label=np.array(LABELS)[lab])))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------------ workers

def compose_raw(job):
    """One channel stream of stream_background.stream_bg; the raw signal is written, descriptors only on request."""
    task, draw, path, dtype, describe = job
    t0 = time.time()
    seq = [task["seed"], task["key"], 1] + ([draw] if draw else [])
    held = {}

    def keep(y, st):
        """Keep the composed stream and describe its windows when asked."""
        held["y"] = y
        return HS._ORIG_WINDOWS_OUT(y, st) if describe else (None, None)

    HS._W["keep"], HS._W["out"] = [], {}
    SC.windows_out = keep
    feat, _ = SC.stream(task, np.random.default_rng(seq))
    y = held.pop("y")
    out = dict(channel=task["channel"], samples=len(y), feat=feat)
    if path:
        z = y.astype(dtype)
        span = max(float(np.ptp(y)), 1e-300)
        out["cast_error"] = float(np.max(np.abs(z.astype(np.float64) - y)) / span)
        np.save(path, z)
    out["seconds"] = time.time() - t0
    return out


def load_windows(folder, channel, day=1):
    """Dataset windows of one channel of a generated stream: array (windows, WINDOW) read from the memory map, labels."""
    w = pd.read_csv(os.path.join(folder, "windows.csv"))
    w = w[w.channel == channel].sort_values("window")
    x = np.load(os.path.join(folder, f"day{day}", f"{channel}.npy"), mmap_mode="r")
    return np.stack([x[s:s + EP.WINDOW] for s in w.start.values]), w.label.values


# --------------------------------------------------------------------------------------------- commands

def estimate(splits, draws, days, dtype="float32"):
    """Estimate of the number of samples and of the disk size of a generation."""
    ch, starts, _ = EP.load()
    names = np.unique(ch.index.values)
    n = stream_samples(splits, starts, names)
    size = sum(n.values()) * draws * len(days) * np.dtype(dtype).itemsize / 1e9
    streams = len(splits) * draws * len(days)
    return dict(streams=streams, samples_per_stream={int(k): int(v) for k, v in n.items()}, size_gb=round(size, 2),
                free_gb=round(shutil.disk_usage(HERE).free / 1e9, 1), minutes=round(streams * 4.0 + len(splits) * draws * 0.3 + 1, 0))


def generate(args):
    """Generate the long streams with the frozen timing layer into a new output folder."""
    out = os.path.join(OUTPUT, args.out)
    if os.path.exists(out):
        sys.exit(f"{out} exists; outputs are never overwritten, choose a new name.")
    if not set(args.splits) <= set(AT.SEEDS) or not set(args.days) <= set(DAYS) or args.draws < 1:
        sys.exit("splits must be in 0 to 5, days in 1 to 3, draws at least 1.")
    workers = min(args.workers, MAX_WORKERS)
    est = estimate(args.splits, args.draws, args.days, args.dtype)
    print(f"{est['streams']} streams, {est['size_gb']} GB, about {est['minutes']:.0f} min; free {est['free_gb']} GB",
          flush=True)
    if est["free_gb"] - est["size_gb"] < MIN_FREE_GB:
        sys.exit(f"not enough disk space: at least {MIN_FREE_GB} GB must stay free.")
    t_start = time.time()
    if not AT.verify():
        sys.exit("the frozen manifest does not match the files on disk; nothing generated.")
    os.makedirs(out)
    man = dict(created=datetime.datetime.now().isoformat(timespec="seconds"),
               arguments=dict(splits=args.splits, draws=args.draws, days=args.days, dtype=args.dtype,
                              workers=workers),
               configuration=dict(frozen_manifest=AT.rel(AT.MANIFEST), layer=AT.LAYER,
                                  days={k: AT.rel(DAYS[k]) for k in args.days}),
               frozen_manifest_verified=True, estimate=est)
    plans = os.path.join(out, "plans")
    t0 = time.time()
    same = make_plans(args.splits, args.draws, plans)
    man["draw0_identical_to_frozen"] = same
    man["plan_seconds"] = round(time.time() - t0)
    if not all(same.values()):
        with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(man, f, indent=1)
        sys.exit(f"draw 0 differs from the frozen plan: {same}")
    ch, starts, _ = EP.load()
    names = np.unique(ch.index.values)
    streams = []
    for day in args.days:
        with Pool(workers, initializer=SB.init, initargs=(DAYS[day],)) as pool:
            for s in args.splits:
                ref, fit = split_channels(s, names)
                for d in range(args.draws):
                    t1 = time.time()
                    tasks = read_tasks(plans, s, d, ref, fit, starts)
                    folder = os.path.join(out, f"split{s}", f"draw{d}")
                    if day == args.days[0]:
                        os.makedirs(folder)
                        schedule_table(tasks).to_csv(os.path.join(folder, "schedule.csv"), index=False,
                                                     lineterminator="\n")
                        window_table(tasks).to_csv(os.path.join(folder, "windows.csv"), index=False,
                                                   lineterminator="\n")
                    SC.build_shapes(tasks, s, shapes_rng(s, d))
                    target = os.path.join(folder, f"day{day}")
                    os.makedirs(target)
                    jobs = [(t, d, os.path.join(target, f"{t['channel']}.npy"), args.dtype, False) for t in tasks]
                    res = list(pool.imap_unordered(compose_raw, jobs))
                    files = {r["channel"]: os.path.join(target, f"{r['channel']}.npy") for r in res}
                    streams.append(dict(split=s, draw=d, day=day, channels=len(res),
                                        samples=int(sum(r["samples"] for r in res)),
                                        max_cast_error=max(r["cast_error"] for r in res),
                                        seconds=round(time.time() - t1),
                                        files={AT.rel(p): sha256(p) for _, p in sorted(files.items())}))
                    print(f"split {s} draw {d} day {day}: {len(res)} channels, "
                          f"{streams[-1]['samples']:.3e} samples, {streams[-1]['seconds']} s "
                          f"(total {time.time() - t_start:.0f} s)", flush=True)
    man["streams"] = streams
    man["size_gb"] = round(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out) for f in fs) / 1e9, 2)
    man["seconds"] = round(time.time() - t_start)
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=1)
    print(f"done: {len(streams)} streams, {man['size_gb']} GB, {man['seconds']} s", flush=True)


def check(args):
    """Descriptors and labels of split 0, draw 0, day 1 against the stored evaluation of the frozen layer."""
    if not AT.verify():
        sys.exit("the frozen manifest does not match the files on disk.")
    ch, starts, _ = EP.load()
    names = np.unique(ch.index.values)
    ref, fit = split_channels(0, names)
    plan = pd.read_csv(AT.PLAN.format(seed=0))
    partner = pd.read_csv(AT.MAPPING.format(seed=0)).set_index("channel").source
    tasks = []
    for i, c in enumerate(ref):
        p = plan[plan.channel == c].sort_values("u0")
        tasks.append(dict(channel=c, source=partner[c], fit=list(fit), starts=starts[c],
                          cat=p.cat.map(EP.CATS.index).values.astype(int), u0=p.u0.values, u1=p.u1.values,
                          src=p.position.values.astype(int), seed=0, key=i))
    SC.build_shapes(tasks, 0, shapes_rng(0, 0))
    # Shortest channels that hold at least one planned interval, so that placed shapes are compared as well.
    with_intervals = [t["channel"] for t in tasks if len(t["u0"])]
    chosen = set(sorted(with_intervals, key=lambda c: len(starts[c]))[:args.channels])
    jobs = [(t, 0, None, None, True) for t in tasks if t["channel"] in chosen]
    with Pool(min(MAX_WORKERS, len(jobs)), initializer=SB.init, initargs=(DAYS[1],)) as pool:
        res = list(pool.imap_unordered(compose_raw, jobs))
    stored = np.load(STORED)
    nf = len(SC.FEATURES)
    rows = []
    for r in sorted(res, key=lambda x: x["channel"]):
        t = next(t for t in tasks if t["channel"] == r["channel"])
        lab = EP.window_view(t["starts"], t["cat"], t["u0"], t["u1"])[0]
        A = stored[f"{r['channel']}__stream"]
        rows.append(dict(channel=r["channel"], windows=len(lab),
                         descriptors_equal=bool(np.array_equal(A[:, :nf], r["feat"], equal_nan=True)),
                         max_abs_difference=float(np.nanmax(np.abs(A[:, :nf] - r["feat"]))),
                         labels_equal=bool(np.array_equal(A[:, nf].astype(int), lab)),
                         labeled_windows=int((lab < EP.NOMINAL).sum()), seconds=round(r["seconds"])))
    os.makedirs(RESULTS, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULTS, f"check_{stamp}.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(created=stamp, stored=AT.rel(STORED), channels=rows), f, indent=1)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print(f"written {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["generate", "check", "estimate"])
    ap.add_argument("--out")
    ap.add_argument("--splits", type=int, nargs="+", default=[0])
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--days", type=int, nargs="+", default=[1])
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    ap.add_argument("--channels", type=int, default=3)
    a = ap.parse_args()
    if a.command == "generate":
        if not a.out:
            sys.exit("--out NAME is required.")
        generate(a)
    elif a.command == "check":
        check(a)
    else:
        print(json.dumps(estimate(a.splits, a.draws, a.days, a.dtype), indent=1))
