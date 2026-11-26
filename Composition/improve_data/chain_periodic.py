"""
Periodic slow wave of the acquisition chain, selected on the fitting half.

Motivation: on mission 1 about 37% of the bank windows of channels 13, 18, 19, 25, 26,
27, 35 and 36 hold a regular wave of about 716 samples (14 cycles per window; one
sinusoid explains 83% of the detrended variance, cycle-to-cycle correlation .93).
The period is longer than the 201-sample running median of the slow part, so the
wave is counted in the slow deviation dev and reaches the composed window only
through the shaping filter of the Simulink signal, whose mean spectrum mixes windows
with and without the wave: every composed window gets a narrow-band random wobble
(variance explained .35, cycle-to-cycle correlation .61, half the amplitude), and the
slow-part gain halves it again.

Here the wave is a component of the chain. For every bank window whose detrended
signal has a dominant period between 400 samples and a quarter of the window holding
at least 30% of the spectral power (the rule of the Sine Wave block of tc_core,
extended to longer periods), the waveform folded on that period (64 phase bins) is
stored when it explains at least half of the detrended variance; the window's slow deviation is rescaled to the slow part without the wave,
the calm residual is taken without the wave and the shaping filter is fitted on the
slow parts without the wave. In the stream the waveform of the bank window is added
with a phase that runs continuously in stream time (one random phase per channel),
so overlapping windows of one block stay coherent. Windows without the wave get none.
In Simulink this is a Repeating Sequence Interpolated block (or a 1-D Lookup Table on
a clock modulo the period) with per-window table values, added to the slow signal
before the texture.

The rest is the saturated chain of chain_range_clip.py with the slow-part gain flat or
by distance. Measures, real reference and outputs as in chain_distance_gain.py (new
names in improve_data/results/periodic). The held-out half is not used.
Usage: python chain_periodic.py <day> [variant,variant,...]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_distance_gain as CDG  # noqa: E402
import chain_range_clip as CRC  # noqa: E402

FD, SB, SC, BV, HS, W, EP = CDG.FD, CDG.SB, CDG.SC, CDG.BV, CDG.HS, CDG.W, CDG.EP
T = SC.T
OUT = os.path.join(HERE, "results", "periodic")
# name: (gain near, gain far, decay scale, saturation margin, periodic wave on)
VARIANTS = {
    "per_clip_flat050": (0.5, 0.5, 3.0, 0.0, 1),
    "per_clip_n150f010s3": (1.5, 0.10, 3.0, 0.0, 1),
    # The same with the fast sinusoid (Sine Wave block) at a phase continuous in stream time.
    "perfast_clip_n150f010s3": (1.5, 0.10, 3.0, 0.0, 1, 1),
    # Stronger gain near the planned intervals, with slower and faster decay.
    "perfast_clip_n200f010s3": (2.0, 0.10, 3.0, 0.0, 1, 1),
    "perfast_clip_n200f010s1": (2.0, 0.10, 1.0, 0.0, 1, 1),
    "perfast_clip_n300f010s1": (3.0, 0.10, 1.0, 0.0, 1, 1),
    # Distance gain on the slow component of the Simulink signal only.
    "split_clip_n150f010s3": (1.5, 0.10, 3.0, 0.0, 1, 1, 1),
    "split_clip_n200f010s3": (2.0, 0.10, 3.0, 0.0, 1, 1, 1),
    "split_clip_n300f010s3": (3.0, 0.10, 3.0, 0.0, 1, 1, 1),
    "split_clip_n400f010s3": (4.0, 0.10, 3.0, 0.0, 1, 1, 1),
    # Reduced amplitude of the periodic wave (a Gain block after the Repeating Sequence Interpolated block).
    "perfast_clip_n200f010s1_w050": (2.0, 0.10, 1.0, 0.0, 1, 1, 0, 0.5),
    "perfast_clip_n200f010s1_w025": (2.0, 0.10, 1.0, 0.0, 1, 1, 0, 0.25),
    # Continuous-phase fast sinusoid without the periodic wave.
    "fast_clip_n200f010s1": (2.0, 0.10, 1.0, 0.0, 0, 1),
}
MIN_PERIOD = 400.0
MIN_SHARE = 0.3
BINS = 64
MIN_EXPLAINED = 0.5
_WAVE = {}
_SHAPE = {}
_PATH = {}


def detect(x):
    """Period and folded waveform (BINS values, zero mean) of the slow wave of x, or (0, None)."""
    n = len(x)
    t = np.arange(n)
    d = x - np.polyval(np.polyfit(t, x, 1), t)
    a, p = T.fit_periodic(d, min_period=MIN_PERIOD, max_period=n / 4.0, min_share=MIN_SHARE)
    if a <= 0 or p <= 0:
        return 0.0, None
    b = np.minimum((np.mod(t / p, 1.0) * BINS).astype(int), BINS - 1)
    cnt = np.bincount(b, minlength=BINS)
    if (cnt == 0).any():
        return 0.0, None
    tmpl = np.bincount(b, weights=d, minlength=BINS) / cnt
    tmpl = tmpl - tmpl.mean()
    # A waveform that explains less than half of the detrended variance is not a regular wave.
    if 1.0 - np.var(d - evaluate(tmpl, p, t)) / max(np.var(d), 1e-30) < MIN_EXPLAINED:
        return 0.0, None
    return float(p), tmpl


def evaluate(tmpl, p, t, phase=0.0):
    """Periodic linear interpolation of the folded waveform at times t (phase in cycles)."""
    u = np.mod(t / p + phase, 1.0) * BINS - 0.5
    i0 = np.floor(u).astype(int)
    f = u - i0
    return (1.0 - f) * tmpl[i0 % BINS] + f * tmpl[(i0 + 1) % BINS]


def line_resid_std(s):
    """Spread of the residual after removing a straight line."""
    t = np.arange(len(s))
    return float((s - np.polyval(np.polyfit(t, s, 1), t)).std())


def waves(c):
    """Per bank window of source c: period, waveform and slow-deviation ratio (cached per process)."""
    if c in _WAVE:
        return _WAVE[c]
    src = SC._G["src"][c]
    nf = len(src["files"])
    per = np.zeros(nf)
    tm = [None] * nf
    ratio = np.ones(nf)
    t = np.arange(SC.WINDOW)
    for j, f in enumerate(src["files"]):
        x = np.nan_to_num(np.load(f).astype(np.float64).ravel())
        p, tmpl = detect(x)
        if tmpl is None:
            continue
        w = evaluate(tmpl, p, np.arange(len(x)))
        s0 = line_resid_std(T.slow_part(x))
        s1 = line_resid_std(T.slow_part(x - w))
        per[j], tm[j] = p, tmpl
        ratio[j] = s1 / s0 if s0 > 1e-12 else 1.0
        _PATH[f] = (p, tmpl)
    _WAVE[c] = (per, tm, ratio)
    del t
    return _WAVE[c]


def calm_noise_nowave(path, per_a, per_p, n, rng):
    """stream_compose.calm_noise on the source window without its slow wave."""
    if path not in _PATH:
        return _CALM(path, per_a, per_p, n, rng)
    p, tmpl = _PATH[path]
    x = np.nan_to_num(np.load(path).astype(np.float64).ravel())
    x = x - evaluate(tmpl, p, np.arange(len(x)))
    # Same steps as stream_compose.calm_noise, on the window without its slow wave.
    r = x - T.slow_part(x)
    if per_a > 0 and per_p > 0:
        r = r - T.sinusoid_fit(r, per_p)
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    thr = max(5.0 * max(mad, T.noise_spread(x)), 0.02 * float(np.ptp(x)), 1e-12)
    starts, ends = T._spans(np.abs(r) <= thr)
    runs = [r[s:e] - np.mean(r[s:e]) for s, e in zip(starts, ends) if e - s >= SC.CALM_BLOCK]
    if not runs:
        return None
    lens = np.array([len(q) - SC.CALM_BLOCK + 1 for q in runs], dtype=float)
    out, k = np.empty(n), 0
    while k < n:
        q = runs[rng.choice(len(runs), p=lens / lens.sum())]
        s = rng.integers(len(q) - SC.CALM_BLOCK + 1)
        blk = q[s:s + SC.CALM_BLOCK]
        m = min(SC.CALM_BLOCK, n - k)
        out[k:k + m] = blk[:m] - blk.mean()
        k += m
    return out


_CALM = None
_LOAD = np.load


def shaping_nowave(c):
    """background_variants.shaping_fir with the slow parts measured without the slow wave."""
    if c in _SHAPE:
        return _SHAPE[c]
    n = SC.WINDOW
    if "sat_spec" not in _SHAPE:
        rs = np.random.default_rng([BV.SPLIT, 71])
        _SHAPE["sat_spec"] = np.mean([np.abs(np.fft.rfft(s - s.mean())) for s in
                                      (SC.satellite(n, rs).astype(np.float64) for _ in range(200))], axis=0)
    sat_spec = _SHAPE["sat_spec"]
    src = SC._G["src"][c]
    rc = np.random.default_rng([BV.SPLIT, 72, sum(map(ord, c))])
    t = np.arange(n)
    sp = []
    for jj in rc.choice(len(src["files"]), min(30, len(src["files"])), replace=False):
        x = np.nan_to_num(_LOAD(src["files"][jj]).astype(np.float64).ravel())[:n]
        if len(x) < n:
            continue
        p, tmpl = detect(x)
        if tmpl is not None:
            x = x - evaluate(tmpl, p, t)
        s = T.slow_part(x)
        sp.append(np.abs(np.fft.rfft(s - np.polyval(np.polyfit(t, s, 1), t))))
    H = np.mean(sp, axis=0) / (sat_spec + 0.01 * sat_spec.max())
    h = np.roll(np.fft.irfft(H, n=n), n // 2) * np.hanning(n)
    _SHAPE[c] = h
    return h


def stream_periodic(task, rng):
    """chain_range_clip.stream_clip with the slow wave of the bank windows as a chain component."""
    st = task["starts"].astype(int)
    n, length = len(st), int(st[-1]) + SC.WINDOW
    src = SC._G["src"][task["source"]]
    nf = len(src["level"])
    j = np.concatenate([(rng.integers(nf) + np.arange(SC.BLOCK_W)) % nf
                        for _ in range(int(np.ceil(n / SC.BLOCK_W)))])[:n]
    sat = SC.satellite(length, rng).astype(np.float64)
    on = _P["wave"]
    sat = BV.fftconvolve(sat, shaping_nowave(task["source"]) if on else BV.shaping_fir(task["source"]), mode="same")
    g = CDG.gains(task)
    margin = CDG._P["margin"]
    per, tm, ratio = waves(task["source"]) if on else (None, None, None)
    # One phase per channel stream, drawn from a separate generator so that every other draw is unchanged.
    prng = np.random.default_rng([BV.SPLIT, 73, sum(map(ord, task["channel"]))])
    phase = float(prng.uniform())
    fast = None
    if _P["fast"]:
        ia, ip = SC.PARAMS.index("per_a"), SC.PARAMS.index("per_p")
        tx = np.asarray(src["tex"])
        has = tx[:, ia] > 0
        if has.any():
            # One period per channel (median over its periodic bank windows) and a phase continuous in stream time.
            fast = (float(np.median(tx[has, ip])), float(prng.uniform()))
    t = np.arange(SC.WINDOW)
    y = np.zeros(length)
    wt = np.zeros(length, dtype=np.float32)
    for k in range(n):
        ov_prev = max(0, st[k - 1] + SC.WINDOW - st[k]) if k else 0
        ov_next = max(0, st[k] + SC.WINDOW - st[k + 1]) if k + 1 < n else 0
        ramp = np.ones(SC.WINDOW)
        if ov_prev:
            ramp[:ov_prev] = np.minimum(ramp[:ov_prev], (np.arange(ov_prev) + 0.5) / ov_prev)
        if ov_next:
            ramp[SC.WINDOW - ov_next:] = np.minimum(ramp[SC.WINDOW - ov_next:],
                                                    1.0 - (np.arange(ov_next) + 0.5) / ov_next)
        chunk = sat[st[k]:st[k] + SC.WINDOW]
        jk = j[k]
        dev = src["dev"][jk] * (ratio[jk] if on else 1.0)
        u = SC.unit(chunk)
        if _P["split"]:
            # Only the slow component (centered moving average of SLOW_KERNEL samples, a Discrete FIR block)
            # takes the distance gain; the fast remainder keeps the far gain.
            ul = uniform_filter1d(u, T.SLOW_KERNEL, mode="nearest")
            zb = src["level"][jk] + src["slope"][jk] * t + dev * (g[k] * ul + CDG._P["params"][1] * (u - ul))
        else:
            zb = src["level"][jk] + src["slope"][jk] * t + g[k] * dev * u
        if on and tm[jk] is not None:
            zb = zb + _P["wamp"] * evaluate(tm[jk], per[jk], st[k] + t, phase)
        b = src["raw_min"][jk] + src["scale"][jk] * zb
        y[st[k]:st[k] + SC.WINDOW] += ramp * b
        wt[st[k]:st[k] + SC.WINDOW] += ramp
    del sat
    cov = wt > 0
    y[cov] /= wt[cov]
    if not cov.all():
        y[~cov] = np.interp(np.flatnonzero(~cov), np.flatnonzero(cov), y[cov])
    del wt
    yb = y.copy()
    _, sc, jl, jr = SC._G["marks"].get(task["source"], (None,) * 4)
    for e, (u0, u1, i) in enumerate(zip(task["u0"], task["u1"], task["src"])):
        a, _ = SC.span(u0, u1, length)
        SC.place(y, a, task["shapes"][e] * sc[i], jl[i], jr[i], True, True)
    lb = np.array([(st[k] + st[k - 1] + SC.WINDOW) // 2 if k and st[k] < st[k - 1] + SC.WINDOW else st[k]
                   for k in range(n)])
    rb = np.array([lb[k + 1] if k + 1 < n and st[k + 1] < st[k] + SC.WINDOW else st[k] + SC.WINDOW
                   for k in range(n)])
    for k in range(n):
        if rb[k] <= lb[k]:
            continue
        lo_raw, s = src["raw_min"][j[k]], src["scale"][j[k]]
        z = (y[lb[k]:rb[k]] - lo_raw) / s
        zb = (yb[lb[k]:rb[k]] - lo_raw) / s
        zin = z
        if fast is not None:
            a = float(src["tex"][j[k]][SC.PARAMS.index("per_a")])
            if a > 0:
                zin = z + a * np.sin(2 * np.pi * (np.arange(lb[k], rb[k]) / fast[0] + fast[1]))
        zt = BV.texture(zin, src, j[k], rng, (rb[k] - lb[k]) / SC.WINDOW, SB.OPT)
        p = float(src["ptp"][j[k]])
        zt = z + np.clip(zb + (zt - z), -margin * p, (1.0 + margin) * p) - zb
        y[lb[k]:rb[k]] = lo_raw + s * zt
    return SC.windows_out(y, st)


_P = {}


def init_worker(run_path, params):
    """Initialize a worker with the periodic-wave parameters."""
    global _CALM
    SB.init(run_path)
    CDG._P["params"] = params[:3]
    CDG._P["margin"] = params[3]
    _P["wave"] = bool(params[4])
    _P["fast"] = len(params) > 5 and bool(params[5])
    _P["split"] = len(params) > 6 and bool(params[6])
    _P["wamp"] = float(params[7]) if len(params) > 7 else 1.0
    if _P["wave"]:
        _CALM = SC.calm_noise
        SC.calm_noise = calm_noise_nowave
    if _P["fast"]:
        # The fast sinusoid is added in the stream with a continuous phase; the chain draws none per owned part.
        apply = T.apply_texture
        T.apply_texture = lambda slow, tex, rng: apply(slow, {**tex, "per_a": 0.0}, rng)
    SC.stream = stream_periodic


if __name__ == "__main__":
    args = sys.argv[1:]
    CDG.OUT = OUT
    CDG.VARIANTS = VARIANTS
    CDG.init_worker = init_worker
    names = args[1].split(",") if len(args) > 1 else list(VARIANTS)
    CDG.main(int(args[0]), names)
    # Rename the outputs so that they never collide with the distance-gain files.
    for f in os.listdir(OUT):
        if f.startswith("distgain_"):
            dst = os.path.join(OUT, "periodic_" + f[len("distgain_"):])
            if os.path.exists(dst):
                stem, ext = os.path.splitext(dst)
                dst = stem + "_" + "_".join(names) + ext
            if not os.path.exists(dst):
                os.replace(os.path.join(OUT, f), dst)
    pd.set_option("display.width", 200)
