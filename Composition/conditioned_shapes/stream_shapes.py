"""
Long ESA Mission 1 streams with the shapes of the plan-conditioned generator.

The streams are those of hybrid/hybrid_streams_samples.py (incident plan with
matched channel pairing and interval durations in samples, Simulink satellite
signal, background and acquisition texture of longrun/stream_compose.py); only
the shape of every interval changes. stream_compose.build_shapes is replaced:

  plan        every interval of the plan becomes the event mask of one canvas
              (CANVAS points, resolution f = smallest power of two with the
              event within EVENT_MAX points, capped at F_MAX_ESA as for the ESA
              training canvases), with the onset at a random point in
              [CTX_MIN, CTX_MAX]; an interval longer than EVENT_MAX * F_MAX_ESA
              samples becomes an onset canvas and an end canvas. Class of the
              interval, domain "ESA mission 1"
  shape       the event points of the generated canvas, linearly interpolated
              from the block centres back to the samples of the interval. For
              two parts, the onset part fills the first half and the end part
              the second; where both reach, they are cross-faded after the end
              part is shifted to the onset part over the overlap; where neither
              reaches, the gap is bridged linearly
  amplitude   the generator returns values normalized over its canvas, so the
              event is rescaled to the peak-to-peak amplitude, in window units,
              of the source interval whose duration, raw scale and steps the
              plan already copies (window holding most of the interval, as in
              stream_compose.event_steps)

Control layer "pool_amplitude": the shapes of the generator in use
(stream_compose.build_shapes, same random stream) rescaled to the same source
amplitudes, so that the two layers differ only in the waveform.

Stages:
  plan            CPU: intervals, canvas layout and source amplitudes of seeds
                  0, 1, 2 (cache/stream_plan_seed<s>.csv)
  generate <tag>  GPU: canvases of every planned interval
                  (generated/stream_<tag>_seed<s>.npz)
  streams <tag>   CPU: streams with the conditioned shapes, layer
                  "conditioned_<tag>"
  control         CPU: streams of the control layer
Outputs of the streams (results/streams): the files of hybrid_streams.main,
named hybrid_stream_*_<layer>.

Usage: python stream_shapes.py plan
       python stream_shapes.py generate <tag>
       python stream_shapes.py streams <tag>
       python stream_shapes.py control
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
HYB = os.path.join(BS, "hybrid")
sys.path.insert(0, HYB)
sys.path.insert(0, os.path.join(BS, "longrun"))
sys.path.insert(0, BS)

CANVAS = 512
EVENT_MAX = 256
CTX_MIN, CTX_MAX = 32, 192
F_MAX_ESA = 16
DOMAIN = "ESA mission 1"
SEEDS = (0, 1, 2)
BATCH = 256
GEN_SEED = 11
CACHE = os.path.join(HERE, "cache")
GEN = os.path.join(HERE, "generated")
STREAMS = os.path.join(HERE, "results", "streams")
FLAT = 1e-6


def resolution(d):
    """Downsampling factor that keeps an event within the canvas length."""
    f = 1
    while int(np.ceil(d / f)) > EVENT_MAX and f < F_MAX_ESA:
        f *= 2
    return f


# ------------------------------------------------------------------------------------------------ plan

def source_amplitudes():
    """Peak-to-peak amplitude, in units of the window scale, of every real interval, in the positional order."""
    import stream_compose as SC
    path = os.path.join(CACHE, "source_amplitude.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    win = SC.window_table()
    ev = pd.read_csv(os.path.join(SC.CACHE, "real_M1_events.csv"))
    rows = []
    for c, e in ev.groupby("channel"):
        e = e.sort_values("u0").reset_index(drop=True)
        w = win[win.channel == c]
        st, scale, files = w.start.values.astype(float), w.scale.values, w.Filename.values
        loaded = {}
        for pos, r in enumerate(e.itertuples()):
            k = int(np.argmax(np.minimum(r.u1, st + SC.WINDOW - 1) - np.maximum(r.u0, st)))
            if k not in loaded:
                loaded[k] = np.nan_to_num(np.load(files[k]).astype(np.float64).ravel())
            lo = max(int(np.floor(r.u0 - st[k])), 0)
            hi = min(int(np.ceil(r.u1 - st[k])), SC.WINDOW - 1)
            seg = loaded[k][lo:hi + 1] if hi >= lo else loaded[k][lo:lo + 1]
            rows.append(dict(channel=c, position=pos, id=r.id, cat=r.cat, amplitude=float(np.ptp(seg)) / scale[k]))
        print(f"amplitude {c:12s} {len(e):4d} intervals", flush=True)
    out = pd.DataFrame(rows)
    os.makedirs(CACHE, exist_ok=True)
    out.to_csv(path, index=False, lineterminator="\n")
    return out


def seed_tasks(seed):
    """Tasks of hybrid_streams_samples for one seed, as hybrid_streams.main builds them."""
    import hybrid_streams as HS
    import hybrid_streams_samples as HSS
    ch, starts, _ = HS.EP.load()
    names = np.unique(ch.index.values)
    half = set(np.random.default_rng(seed).choice(names, len(names) // 2, replace=False))
    ref = [c for c in names if c in half]
    fit = [c for c in names if c not in half]
    return HSS.samples_tasks(seed, ref, fit, starts)


def plan():
    """Time plan of the stream events with the source amplitudes, cached per seed."""
    import stream_compose as SC
    amp = source_amplitudes().set_index(["channel", "position"]).amplitude
    os.makedirs(CACHE, exist_ok=True)
    for s in SEEDS:
        tasks = seed_tasks(s)
        rng = np.random.default_rng([GEN_SEED, s])
        rows = []
        for t, task in enumerate(tasks):
            length = int(task["starts"][-1]) + SC.WINDOW
            for e, (c, u0, u1, i) in enumerate(zip(task["cat"], task["u0"], task["u1"], task["src"])):
                a, b = SC.span(u0, u1, length)
                d = b - a + 1
                f = resolution(d)
                m = int(np.ceil(d / f))
                base = dict(task=t, event=e, channel=task["channel"], source=task["source"], position=int(i),
                            cls=SC.CLASSES[int(c)], duration=d, f=f, amplitude=float(amp[(task["source"], int(i))]))
                if m <= EVENT_MAX:
                    p0 = int(rng.integers(CTX_MIN, CTX_MAX + 1))
                    rows.append(dict(base, part="whole", p0=p0, p1=p0 + m - 1))
                else:
                    p0 = int(rng.integers(CTX_MIN, CTX_MAX + 1))
                    p1 = int(rng.integers(CANVAS - CTX_MAX, CANVAS - CTX_MIN + 1))
                    rows.append(dict(base, part="onset", p0=p0, p1=CANVAS - 1))
                    rows.append(dict(base, part="end", p0=0, p1=p1))
        p = pd.DataFrame(rows)
        p.to_csv(os.path.join(CACHE, f"stream_plan_seed{s}.csv"), index=False, lineterminator="\n")
        n_int = p.groupby(["task", "event"]).ngroups
        print(f"seed {s}: {len(tasks)} channels, {n_int} intervals, {len(p)} canvases "
              f"({int((p.part == 'onset').sum())} intervals in two parts)", flush=True)


# ------------------------------------------------------------------------------------------------ generate

def generate(tag):
    """Generate the shapes of the stream plan with one checkpoint."""
    import torch
    from shape_model import CLASSES, PARTS, load, sample
    device = torch.device("cpu" if os.environ.get("SHAPES_CPU", "") == "1" or not torch.cuda.is_available() else "cuda")
    model, st = load(os.path.join(HERE, "models", f"{tag}.pth"), device)
    os.makedirs(GEN, exist_ok=True)
    for s in SEEDS:
        out = os.path.join(GEN, f"stream_{tag}_seed{s}.npz")
        if os.path.exists(out):
            print("already generated", out, flush=True)
            continue
        p = pd.read_csv(os.path.join(CACHE, f"stream_plan_seed{s}.csv"))
        g = np.arange(CANVAS)
        ev = ((g[None, :] >= p.p0.values[:, None]) & (g[None, :] <= p.p1.values[:, None])).astype(np.float32)
        cls = torch.tensor([CLASSES.index(c) for c in p.cls])
        dom = torch.full((len(p),), st["domains"].index(DOMAIN), dtype=torch.long)
        part = torch.tensor([PARTS.index(q) for q in p.part])
        lf = torch.tensor(np.round(np.log2(p.f.to_numpy())).astype(int))
        evt = torch.from_numpy(ev)
        gen = torch.Generator(device=device)
        gen.manual_seed(GEN_SEED * 100 + s)
        res, t0 = [], time.time()
        for i in range(0, len(p), BATCH):
            sl = slice(i, i + BATCH)
            res.append(sample(model, evt[sl], cls[sl], dom[sl], part[sl], lf[sl], generator=gen))
            print(f"seed {s}: {min(i + BATCH, len(p))}/{len(p)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        np.savez(out + ".tmp.npz", canvases=np.concatenate(res).astype(np.float32))
        os.replace(out + ".tmp.npz", out)
        print("saved", out, flush=True)


# ------------------------------------------------------------------------------------------------ shapes

def to_samples(vals, f, n):
    """Event points (block means of f samples) interpolated back to n samples."""
    if len(vals) == 1:
        return np.full(n, float(vals[0]))
    centres = (np.arange(len(vals)) + 0.5) * f - 0.5
    return np.interp(np.arange(n), centres, vals)


def interval_shape(rows, canv):
    """Shape of one interval from its one or two canvases, before the amplitude."""
    r0 = rows[0]
    d, f = int(r0.duration), int(r0.f)
    if r0.part == "whole":
        vals = canv[0][int(r0.p0):int(r0.p1) + 1]
        return to_samples(vals, f, d)
    on = next(i for i, r in enumerate(rows) if r.part == "onset")
    en = next(i for i, r in enumerate(rows) if r.part == "end")
    a = to_samples(canv[on][int(rows[on].p0):], f, (CANVAS - int(rows[on].p0)) * f)
    b = to_samples(canv[en][:int(rows[en].p1) + 1], f, (int(rows[en].p1) + 1) * f)
    y = np.empty(d)
    la, lb = min(len(a), d), min(len(b), d)
    if la + lb >= d:
        lo, hi = d - lb, la
        ov = hi - lo
        b = b[len(b) - lb:]
        if ov > 0:
            b = b - np.median(b[:ov]) + np.median(a[lo:hi])
            w = (np.arange(ov) + 0.5) / ov
            y[:lo] = a[:lo]
            y[lo:hi] = (1 - w) * a[lo:hi] + w * b[:ov]
            y[hi:] = b[ov:]
        else:
            y[:la] = a[:la]
            y[la:] = b
    else:
        y[:la] = a
        y[d - lb:] = b[len(b) - lb:]
        y[la:d - lb] = np.interp(np.arange(la, d - lb), [la - 1, d - lb], [a[la - 1], b[len(b) - lb]])
    return y


def rescale(y, amplitude):
    """Rescale a shape to the given peak-to-peak amplitude; flat shapes become zero."""
    r = float(np.ptp(y))
    if r < FLAT or amplitude <= 0:
        return np.zeros(len(y))
    return (y - y.min()) / r * amplitude


def conditioned_builder(tag):
    """Shape builder that places the conditioned shapes on the stream plan."""
    def build_shapes(tasks, seed, rng):
        """Fault shapes of the plan from the conditioned generator."""
        p = pd.read_csv(os.path.join(CACHE, f"stream_plan_seed{seed}.csv"))
        canv = np.load(os.path.join(GEN, f"stream_{tag}_seed{seed}.npz"))["canvases"]
        assert len(canv) == len(p), "plan and generated canvases differ"
        for task in tasks:
            task["shapes"] = [None] * len(task["cat"])
        for (t, e), g in p.groupby(["task", "event"]):
            rows = list(g.itertuples())
            assert tasks[t]["channel"] == rows[0].channel
            y = interval_shape(rows, canv[g.index.to_numpy()])
            tasks[t]["shapes"][e] = rescale(y, rows[0].amplitude)
        missing = sum(sh is None for task in tasks for sh in task["shapes"])
        assert missing == 0, f"{missing} intervals without a shape"
    return build_shapes


def control_builder(original):
    """Control builder: shapes from the generator in use, rescaled as in the conditioned builder."""
    def build_shapes(tasks, seed, rng):
        """Fault shapes of the plan in use, kept for comparison."""
        original(tasks, seed, rng)
        p = pd.read_csv(os.path.join(CACHE, f"stream_plan_seed{seed}.csv"))
        amp = p.drop_duplicates(["task", "event"]).set_index(["task", "event"]).amplitude
        for t, task in enumerate(tasks):
            task["shapes"] = [rescale(sh, amp[(t, e)]) for e, sh in enumerate(task["shapes"])]
    return build_shapes


def run_streams(layer, builder):
    """Compose the long streams of one layer with a given shape builder."""
    import hybrid_streams as HS
    import hybrid_streams_samples as HSS
    import stream_compose as SC
    plans_dir = HS.OUT

    def tasks(seed, ref, fit, starts):
        """Channel tasks read from the plan folder of this layer."""
        out, HS.OUT = HS.OUT, plans_dir
        try:
            return HSS.samples_tasks(seed, ref, fit, starts)
        finally:
            HS.OUT = out

    os.makedirs(STREAMS, exist_ok=True)
    HS.OUT = STREAMS
    HS.hybrid_tasks = tasks
    SC.build_shapes = builder(SC.build_shapes) if builder is control_builder else builder
    HS.main(layer, SC.RUN)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "plan":
        plan()
    elif args[0] == "generate":
        generate(args[1])
    elif args[0] == "streams":
        run_streams(f"conditioned_{args[1]}", conditioned_builder(args[1]))
    elif args[0] == "control":
        run_streams("pool_amplitude", control_builder)
    else:
        raise SystemExit(__doc__)
