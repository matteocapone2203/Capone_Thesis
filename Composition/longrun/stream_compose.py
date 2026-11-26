"""
Long synthetic streams of the ESA Mission 1 channels and the statistics of
their windows.

For every channel of the held-out half (split of event_process.py) a stream
as long as the channel is composed in raw units on the window grid of that
channel, cut into the dataset windows (10000 samples, stride 8000, dataset
normalization (x - min) / max(range, 0.02)) and labeled with the original
rule. One channel of the fitting half, the source, is drawn per stream and
feeds both layers:

  intervals   channel renewal of the source (event_process.py): inter-arrival
              times resampled from the source, each interval with the
              category and duration of a source interval
  background  window parameters of the source in blocks of BLOCK_W
              consecutive windows from random positions: line and spread of
              the slow part (real_params.py), raw minimum and scale
              (real_raw.py), with the detrended satellite signal in place of
              the real slow part; consecutive windows are cross-faded over
              their overlap
  satellite   body angular velocity of the long nominal run of the satellite
              model after the initial transient, 1.5 orbits per window as in
              tc_sat; the run is shorter than a stream, so it is reused in
              blocks of BLOCK_ORBITS orbits with a random axis and start,
              cross-faded over JOIN samples
  shapes      adopted segments of the class of each interval (Anomalies,
              Rare_Events, Comm_Gaps), one segment per window length,
              stretched with the spike-preserving stretch and chained; the
              shape is scaled by the raw scale of the real window holding the
              source interval and tilted so that both ends meet the stream
              with the signed raw steps of the source interval
  texture     acquisition chain of the adopted composition (block bootstrap
              of the calm residual and tc_core.apply_texture without AR(1)
              noise) with the parameters of the source window, applied on the
              part of the stream each window owns (boundaries at the overlap
              midpoints)

Comparator (independent windows): the same grid, intervals and shapes, every
window composed alone from a random window of a random fitting channel, an
independent satellite chunk, and the scale and steps of a random interval of
the same category of that channel.

Statistics on the window descriptors of real_params.py (mean, std, range,
lag-1 and lag-100 autocorrelation), for the real fitting half, the streams
and the independent windows, each against the real held-out half:
  <descriptor> nominal / labeled   W1 between the descriptor distributions
  <descriptor> persistence         per channel, lag-1 correlation of the
                                   descriptor over consecutive windows; W1
                                   between the channel values
  <descriptor> channel share       share of the descriptor variance explained
                                   by the channel; absolute difference
  overlap                          correlation of the 2000 samples shared by
                                   consecutive windows; W1
Every distance is divided by the distance between the two real halves.
The overlap statistic is reported but not comparable: each real window is
resampled on its own uniform time grid, so under irregular sampling the
samples shared by consecutive real windows are not the same instants (in a
sample of 1520 pairs, 48% are identical, 15% identical one sample apart and
37% not identical at any offset up to 60 samples), while the stream windows
share exact samples.

Outputs (longrun/results):
  stream_seeds.csv        distances per seed, statistic and generator
  stream_table.csv        mean distances and ratios
  stream_channels.npz     descriptors and labels per held-out channel (seed 0),
                          real, stream and independent windows
Cache (longrun/cache):
  real_M1_event_steps.csv raw scale and signed raw steps of every real interval

Usage: python stream_compose.py [run.mat]
       python stream_compose.py smoke [run.mat]   two short channels, seed 0, timings
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import wasserstein_distance

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, BS)
import event_process as EP  # noqa: E402
import real_params as RP  # noqa: E402
import tc_core as T  # noqa: E402

CACHE = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "results")
RUN = os.path.join(HERE, "day_seed1.mat")
WINDOW, STRIDE, NOMINAL = EP.WINDOW, EP.STRIDE, EP.NOMINAL
FLOOR = 0.02
CYCLES = 1.5
SKIP_ORBITS = 0.05
BLOCK_ORBITS = 6.0
JOIN = 500
BLOCK_W = 100
STEP_W = 20
CALM_BLOCK = 200
MIN_PAIRS = 20
SEEDS = range(3)
WORKERS = 3
CLASSES = ("Anomalies", "Rare_Events", "Comm_Gaps")
PARAMS = list(T.TEX_KEYS + T.IMP_KEYS)
FEATURES = RP.FEATURES


# ----------------------------------------------------------------------------------------------- data

def window_table():
    """Every Mission 1 window: start, file, raw minimum and scale, background and texture parameters."""
    p = pd.read_csv(os.path.join(CACHE, "real_M1_params.csv"))
    r = pd.read_csv(os.path.join(CACHE, "real_M1_raw.csv"), usecols=["channel", "window", "raw_min", "raw_max"])
    m = pd.read_csv(RP.META, usecols=["Filename", "Channel", "Window"]).rename(columns={"Channel": "channel", "Window": "window"})
    d = p.merge(r, on=["channel", "window"]).merge(m, on=["channel", "window"])
    d["scale"] = np.maximum(d.raw_max - d.raw_min, FLOOR)
    d[PARAMS] = d[PARAMS].fillna(0.0)
    return d.sort_values(["channel", "window"]).reset_index(drop=True)


def ordered_events(c):
    """Real intervals of channel c in the order of event_process.load."""
    ev = pd.read_csv(os.path.join(CACHE, "real_M1_events.csv"))
    return ev[ev.channel == c].sort_values("u0")


def event_steps(win):
    """Raw scale of the window holding most of each real interval, and the signed raw steps at the interval ends."""
    import exp22_edges as X22
    path = os.path.join(CACHE, "real_M1_event_steps.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    ev = pd.read_csv(os.path.join(CACHE, "real_M1_events.csv"))
    rows = []
    for c, e in ev.groupby("channel"):
        w = win[win.channel == c]
        st, scale, files = w.start.values.astype(float), w.scale.values, w.Filename.values
        loaded = {}

        def window(k):
            """Window of one file, loaded once and kept."""
            if k not in loaded:
                loaded[k] = np.nan_to_num(np.load(files[k]).astype(np.float64).ravel())
            return loaded[k]

        for r in e.itertuples():
            k = int(np.argmax(np.minimum(r.u1, st + WINDOW - 1) - np.maximum(r.u0, st)))
            jumps = []
            # Each step is read in the window where that end lies closest to the centre.
            for side, end in enumerate((r.u0, r.u1)):
                kk = int(np.argmin(np.abs(end - (st + WINDOW / 2))))
                if not st[kk] <= end <= st[kk] + WINDOW - 1:
                    jumps.append(0.0)
                    continue
                lo = max(int(np.floor(r.u0 - st[kk])), 0)
                hi = min(int(np.ceil(r.u1 - st[kk])), WINDOW - 1)
                jumps.append(float(X22.edge_jumps(window(kk), lo, hi)[side]) * scale[kk])
            rows.append(dict(channel=c, id=r.id, cat=r.cat, scale=scale[k], jl=jumps[0], jr=jumps[1]))
        print(f"steps {c:12s} {len(e):4d} intervals", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def stationary_run(path):
    """Body angular velocity of the long run after the transient, and the samples per orbit."""
    d = loadmat(path)
    T_orb, dt = float(d["T_orb"].item()), float(d["t"][1, 0] - d["t"][0, 0])
    per_orbit = T_orb / dt
    return d["w"][int(SKIP_ORBITS * per_orbit):].astype(np.float64), per_orbit


# ------------------------------------------------------------------------------------ worker state

_G = {}


def init(run_path):
    """Initialize the composition state: windows, event steps, events and source banks."""
    win = window_table()
    steps = pd.read_csv(os.path.join(CACHE, "real_M1_event_steps.csv"))
    ev = pd.read_csv(os.path.join(CACHE, "real_M1_events.csv"))
    src, marks = {}, {}
    for c, w in win.groupby("channel"):
        w = w[np.isfinite(w.level)]
        src[c] = dict(raw_min=w.raw_min.values, scale=w.scale.values, level=w.level.values, slope=w.slope.values,
                      dev=w.dev.values, tex=w[PARAMS].values, files=w.Filename.values)
    for c, e in ev.groupby("channel"):
        s = steps[steps.channel == c].set_index("id").loc[e.sort_values("u0").id]
        marks[c] = (s.cat.map(EP.CATS.index).values, s.scale.values, s.jl.values, s.jr.values)
    _G.update(src=src, marks=marks, sat=stationary_run(run_path))


# ---------------------------------------------------------------------------------------- composition

def unit(x):
    """Zero-mean unit-spread x after removing its linear fit (tc_sat._unit); zeros when x is flat."""
    t = np.arange(len(x))
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    s = x.std()
    return x / s if s > 1e-12 else np.zeros_like(x)


def satellite(length, rng):
    """Satellite signal on `length` stream samples: blocks of the stationary run, random axis and start, cross-faded."""
    w, per_orbit = _G["sat"]
    step = CYCLES * per_orbit / WINDOW
    n_run = int((len(w) - 1) / step)
    n_blk = min(int(BLOCK_ORBITS / CYCLES * WINDOW), n_run)
    grid = np.arange(len(w))
    out = np.empty(length, dtype=np.float32)
    fade = (np.arange(JOIN) + 0.5) / JOIN
    k = 0
    while k < length:
        a = max(k - JOIN, 0)
        m = min(n_blk, length - a)
        s0 = rng.integers(0, n_run - m + 1)
        blk = np.interp((s0 + np.arange(m)) * step, grid, w[:, rng.integers(w.shape[1])])
        if k:
            blk[:JOIN] = (1.0 - fade) * out[a:k] + fade * blk[:JOIN]
        out[a:a + m] = blk
        k = a + m
    return out


def calm_noise(path, per_a, per_p, n, rng):
    """Block bootstrap of the calm residual of a real window (exp10_noise.calm_residual and resampled_noise); None without calm runs."""
    x = np.nan_to_num(np.load(path).astype(np.float64).ravel())
    r = x - T.slow_part(x)
    if per_a > 0 and per_p > 0:
        r = r - T.sinusoid_fit(r, per_p)
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    thr = max(5.0 * max(mad, T.noise_spread(x)), 0.02 * float(np.ptp(x)), 1e-12)
    starts, ends = T._spans(np.abs(r) <= thr)
    runs = [r[s:e] - np.mean(r[s:e]) for s, e in zip(starts, ends) if e - s >= CALM_BLOCK]
    if not runs:
        return None
    lens = np.array([len(q) - CALM_BLOCK + 1 for q in runs], dtype=float)
    out, k = np.empty(n), 0
    while k < n:
        q = runs[rng.choice(len(runs), p=lens / lens.sum())]
        s = rng.integers(len(q) - CALM_BLOCK + 1)
        blk = q[s:s + CALM_BLOCK]
        m = min(CALM_BLOCK, n - k)
        out[k:k + m] = blk[:m] - blk.mean()
        k += m
    return out


def texture(z, src, j, rng, share=1.0):
    """Acquisition chain of source window j on z (normalized units of that window); impulse counts scaled by `share`."""
    tex = dict(zip(PARAMS, src["tex"][j]))
    for key in ("imp_n_up", "imp_n_dn"):
        v = tex[key] * share
        tex[key] = float(np.floor(v) + (rng.random() < v - np.floor(v)))
    noise = calm_noise(src["files"][j], tex["per_a"], tex["per_p"], len(z), rng)
    if noise is None:
        return T.apply_texture(z, tex, rng)
    return T.apply_texture(z + noise, {**tex, "sigma": 0.0}, rng)


def background(src, j, chunk):
    """Background of one window from the source parameters and the Simulink chunk."""
    t = np.arange(len(chunk))
    return src["raw_min"][j] + src["scale"][j] * (src["level"][j] + src["slope"][j] * t + src["dev"][j] * unit(chunk))


def place(y, a, piece, jl, jr, left, right):
    """Writes piece on y[a:a+len(piece)], tilted so that its local levels meet y outside with the steps jl, jr."""
    n = len(piece)
    b = a + n - 1
    w = min(STEP_W, n)
    pl, pr = np.median(piece[:w]), np.median(piece[-w:])
    tl = np.median(y[max(a - STEP_W, 0):a]) + jl if left and a > 0 else None
    tr = np.median(y[b + 1:b + 1 + STEP_W]) + jr if right and b + 1 < len(y) else None
    if tl is not None and tr is not None:
        t = np.arange(n) / max(n - 1, 1)
        off = (tl - pl) * (1.0 - t) + (tr - pr) * t
    elif tl is not None:
        off = tl - pl
    elif tr is not None:
        off = tr - pr
    else:
        off = np.median(y[a:b + 1]) - np.median(piece)
    y[a:b + 1] = piece + off


def span(u0, u1, length):
    """Integer sample range of an interval, clipped to the stream length."""
    a = min(max(int(np.floor(u0)), 0), length - 1)
    return a, min(max(int(np.ceil(u1)), a), length - 1)


def windows_out(x, st):
    """Descriptors and overlap correlation of the dataset windows cut from x at the starts st."""
    feat = np.zeros((len(st), len(FEATURES)))
    ov = np.full(len(st), np.nan)
    prev = None
    for k, s in enumerate(st):
        w = x[s:s + WINDOW]
        z = ((w - w.min()) / max(float(np.ptp(w)), FLOOR)).astype(np.float32).astype(np.float64)
        feat[k] = RP.features(z)[0]
        if prev is not None and s - st[k - 1] == STRIDE:
            ov[k - 1] = RP.overlap_corr(prev, z)
        prev = z
    return feat, ov


def stream(task, rng):
    """Compose the long stream of one channel task."""
    st = task["starts"].astype(int)
    n, length = len(st), int(st[-1]) + WINDOW
    src = _G["src"][task["source"]]
    nf = len(src["level"])
    j = np.concatenate([(rng.integers(nf) + np.arange(BLOCK_W)) % nf for _ in range(int(np.ceil(n / BLOCK_W)))])[:n]
    sat = satellite(length, rng)
    y = np.zeros(length)
    wt = np.zeros(length, dtype=np.float32)
    for k in range(n):
        ov_prev = max(0, st[k - 1] + WINDOW - st[k]) if k else 0
        ov_next = max(0, st[k] + WINDOW - st[k + 1]) if k + 1 < n else 0
        ramp = np.ones(WINDOW)
        if ov_prev:
            ramp[:ov_prev] = np.minimum(ramp[:ov_prev], (np.arange(ov_prev) + 0.5) / ov_prev)
        if ov_next:
            ramp[WINDOW - ov_next:] = np.minimum(ramp[WINDOW - ov_next:], 1.0 - (np.arange(ov_next) + 0.5) / ov_next)
        y[st[k]:st[k] + WINDOW] += ramp * background(src, j[k], sat[st[k]:st[k] + WINDOW].astype(np.float64))
        wt[st[k]:st[k] + WINDOW] += ramp
    del sat
    cov = wt > 0
    y[cov] /= wt[cov]
    if not cov.all():
        y[~cov] = np.interp(np.flatnonzero(~cov), np.flatnonzero(cov), y[cov])
    del wt
    _, sc, jl, jr = _G["marks"].get(task["source"], (None,) * 4)
    for e, (u0, u1, i) in enumerate(zip(task["u0"], task["u1"], task["src"])):
        a, _ = span(u0, u1, length)
        place(y, a, task["shapes"][e] * sc[i], jl[i], jr[i], True, True)
    # Each window owns the stream up to the midpoints of its overlaps.
    lb = np.array([(st[k] + st[k - 1] + WINDOW) // 2 if k and st[k] < st[k - 1] + WINDOW else st[k] for k in range(n)])
    rb = np.array([lb[k + 1] if k + 1 < n and st[k + 1] < st[k] + WINDOW else st[k] + WINDOW for k in range(n)])
    for k in range(n):
        if rb[k] <= lb[k]:
            continue
        z = (y[lb[k]:rb[k]] - src["raw_min"][j[k]]) / src["scale"][j[k]]
        z = texture(z, src, j[k], rng, (rb[k] - lb[k]) / WINDOW)
        y[lb[k]:rb[k]] = src["raw_min"][j[k]] + src["scale"][j[k]] * z
    return windows_out(y, st)


def independent(task, rng):
    """Compose a stream from independent windows, used as control."""
    st = task["starts"].astype(int)
    length = int(st[-1]) + WINDOW
    fit = task["fit"]
    a_all = np.array([span(u0, u1, length)[0] for u0, u1 in zip(task["u0"], task["u1"])], dtype=int)
    b_all = a_all + np.array([len(s) for s in task["shapes"]]) - 1
    feat = np.zeros((len(st), len(FEATURES)))
    ov = np.full(len(st), np.nan)
    prev = None
    pooled = {}
    for k, s in enumerate(st):
        f = fit[rng.integers(len(fit))]
        src = _G["src"][f]
        jj = rng.integers(len(src["level"]))
        y = background(src, jj, satellite(WINDOW, rng).astype(np.float64))
        for e in np.flatnonzero((a_all <= s + WINDOW - 1) & (b_all >= s)):
            cat_f, sc, jl, jr = _G["marks"].get(f, (np.zeros(0, int),) * 4)
            same = np.flatnonzero(cat_f == task["cat"][e])
            if len(same):
                i = same[rng.integers(len(same))]
                scale, l_step, r_step = sc[i], jl[i], jr[i]
            else:
                if task["cat"][e] not in pooled:
                    pooled[task["cat"][e]] = [(g, i) for g in fit for i in np.flatnonzero(_G["marks"].get(g, (np.zeros(0, int),))[0] == task["cat"][e])]
                g, i = pooled[task["cat"][e]][rng.integers(len(pooled[task["cat"][e]]))]
                scale, l_step, r_step = (_G["marks"][g][q][i] for q in (1, 2, 3))
            la = a_all[e] - s
            i0, i1 = max(0, -la), min(len(task["shapes"][e]), WINDOW - la)
            place(y, la + i0, task["shapes"][e][i0:i1] * scale, l_step, r_step, i0 == 0, la + i1 - 1 == b_all[e] - s)
        z = texture((y - src["raw_min"][jj]) / src["scale"][jj], src, jj, rng)
        w = src["raw_min"][jj] + src["scale"][jj] * z
        z = ((w - w.min()) / max(float(np.ptp(w)), FLOOR)).astype(np.float32).astype(np.float64)
        feat[k] = RP.features(z)[0]
        if prev is not None and s - st[k - 1] == STRIDE:
            ov[k - 1] = RP.overlap_corr(prev, z)
        prev = z
    return feat, ov


def compose_channel(task):
    """Compose one channel task and collect its stream and windows."""
    t0 = time.time()
    rng = np.random.default_rng([task["seed"], task["key"], 1])
    out = dict(channel=task["channel"], stream=stream(task, rng))
    out["independent"] = independent(task, np.random.default_rng([task["seed"], task["key"], 2]))
    out["seconds"] = time.time() - t0
    return out


# -------------------------------------------------------------------------------- intervals and shapes

def renewal(ev, length, n_samples, rng):
    """Channel renewal of event_process.Generators, also returning the index of the source interval of each draw."""
    cat, u0, u1 = ev
    if len(cat) == 0:
        return np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0, int)
    gaps = np.diff(np.sort(u0))
    if len(gaps) < 2:
        on = np.sort(rng.uniform(0, length, rng.poisson(len(cat) / n_samples * length)))
    else:
        on = [rng.uniform() * gaps[rng.integers(len(gaps))]]
        while on[-1] < length:
            on.append(on[-1] + gaps[rng.integers(len(gaps))])
        on = np.array(on[:-1])
    j = rng.integers(len(cat), size=len(on))
    return cat[j], on, np.minimum(on + (u1 - u0)[j], length - 1), j


def draw_segments(cname, seed, n, rng):
    """n segments of the adopted pool of the class, with the constant share of the real segments (tc_eval.segments_for)."""
    import adopted as A
    import ConditionalDiffusionUNet_Unified as U
    pool = np.load(A.pool_path(cname, seed))
    bank = pd.read_csv(os.path.join(BS, "cache", f"bank_{cname}{T.BANK_TAG}.csv"), usecols=["pool_index"])
    real_seg = np.load(os.path.join(BS, "cache", "segments.npy"), mmap_mode="r")[bank.pool_index.values]
    share = float((real_seg.std(axis=1) < U.CONSTANT_TOL).mean())
    constant = pool.std(axis=1) < U.CONSTANT_TOL
    # With one mode only, match_constant_fraction returns the first n segments; here n may exceed the pool.
    if constant.all() or not constant.any():
        return U.snap_constant_segments(pool[rng.integers(len(pool), size=n)])
    return U.snap_constant_segments(U.match_constant_fraction(pool, n, share, rng))


def build_shapes(tasks, seed, rng):
    """Shape of every interval, in normalized units: one segment per window length, stretched and chained."""
    import exp22_edges as X22
    need = []
    for t, task in enumerate(tasks):
        length = int(task["starts"][-1]) + WINDOW
        for e, (c, u0, u1) in enumerate(zip(task["cat"], task["u0"], task["u1"])):
            a, b = span(u0, u1, length)
            need.append((t, e, int(c), b - a + 1))
        task["shapes"] = [None] * len(task["cat"])
    for k, cname in enumerate(CLASSES):
        items = [x for x in need if x[2] == k]
        n_seg = [max(1, int(np.ceil(d / WINDOW))) for *_, d in items]
        segs = draw_segments(cname, seed, sum(n_seg), rng)
        pos = 0
        for (t, e, _, d), m in zip(items, n_seg):
            parts, end = [], 0.0
            for seg, ln in zip(segs[pos:pos + m], [len(q) for q in np.array_split(np.arange(d), m)]):
                p = X22.segment_slow_sp(seg, ln)
                parts.append(p - p[0] + end)
                end = parts[-1][-1]
            tasks[t]["shapes"][e] = np.concatenate(parts)
            pos += m


# --------------------------------------------------------------------------------------------- statistics

def statistics(chans):
    """chans: list of (descriptors, overlap, label, starts) per channel."""
    feat = np.vstack([c[0] for c in chans])
    lab = np.concatenate([c[2] for c in chans])
    out = {}
    for i, f in enumerate(FEATURES):
        out[f"{f} nominal"] = feat[lab == NOMINAL, i]
        out[f"{f} labeled"] = feat[lab < NOMINAL, i]
        pers = []
        for F, _, _, st in chans:
            ok = np.flatnonzero(np.diff(st) == STRIDE)
            a, b = F[ok, i], F[ok + 1, i]
            if len(ok) >= MIN_PAIRS and a.std() > 1e-9 and b.std() > 1e-9:
                pers.append(np.corrcoef(a, b)[0, 1])
        out[f"{f} persistence"] = np.array(pers)
        total = ((feat[:, i] - feat[:, i].mean()) ** 2).sum()
        within = sum(((F[:, i] - F[:, i].mean()) ** 2).sum() for F, *_ in chans)
        out[f"{f} channel share"] = np.array([1.0 - within / total if total > 0 else 0.0])
    ov = np.concatenate([c[1] for c in chans])
    out["overlap"] = ov[np.isfinite(ov)]
    return out


def distances(a, b):
    """Wasserstein distance of each statistic between two stream sets."""
    return {k: wasserstein_distance(a[k], b[k]) if len(a[k]) and len(b[k]) else np.nan for k in a}


def real_channels(names, starts, events, params):
    """Statistics of the real channels used as reference."""
    out = []
    for c in names:
        p = params[c]
        assert np.array_equal(p.start.values.astype(float), starts[c]), c
        label, _, _ = EP.window_view(starts[c], *events[c])
        out.append((p[FEATURES].values, p.overlap.values, label, p.start.values.astype(int)))
    return out


# ----------------------------------------------------------------------------------------------------- main

def tasks_for(seed, ref, fit, ch, starts, events, rng):
    """Channel tasks of one seed, each with a random source channel from the fitting half."""
    tasks = []
    for i, c in enumerate(ref):
        f = fit[rng.integers(len(fit))]
        length = float(starts[c][-1] + WINDOW)
        cat, u0, u1, j = renewal(events[f], length, float(ch.loc[f, "n_samples"]), rng)
        tasks.append(dict(channel=c, source=f, fit=list(fit), starts=starts[c], cat=cat, u0=u0, u1=u1, src=j,
                          seed=seed, key=i))
    return tasks


def main(run_path, smoke=False):
    """Compose the long streams of every seed and compare them with the real ones."""
    os.makedirs(OUT, exist_ok=True)
    ch, starts, events = EP.load()
    win = window_table()
    event_steps(win)
    params = {c: d for c, d in win.groupby("channel")}
    names = np.unique(ch.index.values)
    rows, store = [], {}
    for s in ([0] if smoke else SEEDS):
        rs = np.random.default_rng(s)
        half = set(rs.choice(names, len(names) // 2, replace=False))
        ref = [c for c in names if c in half]
        fit = [c for c in names if c not in half]
        if smoke:
            ref = sorted(ref, key=lambda c: len(starts[c]))[:2]
        rng = np.random.default_rng(5000 + s)
        tasks = tasks_for(s, ref, fit, ch, starts, events, rng)
        build_shapes(tasks, s, rng)
        t0 = time.time()
        res = {}
        with Pool(min(WORKERS, len(tasks)), initializer=init, initargs=(run_path,)) as p:
            for r in p.imap_unordered(compose_channel, tasks):
                res[r["channel"]] = r
                print(f"seed {s} {r['channel']:12s} {len(starts[r['channel']]):5d} windows {r['seconds']:6.0f}s "
                      f"({len(res)}/{len(tasks)}, {time.time() - t0:.0f}s)", flush=True)
        labels = {t["channel"]: EP.window_view(starts[t["channel"]], t["cat"], t["u0"], t["u1"])[0] for t in tasks}
        real_ref = statistics(real_channels(ref, starts, events, params))
        sets = {"real (other half)": statistics(real_channels(fit, starts, events, params))}
        for g in ("stream", "independent"):
            sets[g] = statistics([(*res[c][g], labels[c], starts[c].astype(int)) for c in ref])
        for g, st in sets.items():
            for k, v in distances(st, real_ref).items():
                rows.append(dict(seed=s, generator=g, statistic=k, W1=v))
        if s == 0:
            for c in ref:
                p = params[c]
                store[f"{c}__real"] = np.column_stack([p[FEATURES].values, EP.window_view(starts[c], *events[c])[0]])
                for g in ("stream", "independent"):
                    store[f"{c}__{g}"] = np.column_stack([res[c][g][0], labels[c]])
    r = pd.DataFrame(rows)
    same = os.path.normcase(os.path.abspath(run_path)) == os.path.normcase(RUN)
    tag = ("_smoke" if smoke else "") + ("" if same else "_" + os.path.splitext(os.path.basename(run_path))[0])
    r.to_csv(os.path.join(OUT, f"stream_seeds{tag}.csv"), index=False)
    m = r.groupby(["statistic", "generator"]).W1.mean().reset_index()
    base = m[m.generator == "real (other half)"].set_index("statistic").W1
    m["ratio"] = m.W1 / m.statistic.map(base)
    m.to_csv(os.path.join(OUT, f"stream_table{tag}.csv"), index=False)
    np.savez(os.path.join(OUT, f"stream_channels{tag}.npz"), **store)
    pd.set_option("display.width", 200)
    print(m.pivot(index="statistic", columns="generator", values="ratio").round(2), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    smoke = bool(args) and args[0] == "smoke"
    if smoke:
        args = args[1:]
    main(args[0] if args else RUN, smoke)
