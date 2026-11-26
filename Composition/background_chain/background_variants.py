"""
Variants of the background composition of the ESA Mission 1 streams, judged on
nominal windows only with the random forest of nominal_importance.py.

The composition of longrun/stream_compose.py (not modified) is rebuilt here
without fault shapes, with switches for single parts:
  as stream          slow part cross-faded over the overlaps, acquisition
                     chain (calm-noise bootstrap and impulses) on the part each
                     window owns, as stream_compose.stream
further variants are listed in VARIANTS with the switch they change.

For every held-out channel of split 0 a fitting source is drawn (same draw for
every variant) and the windows are cut at the positions of the real held-out
nominal windows used by the forest (background_chain/results/eval/
window_eval_real_index.csv). Only the windows around those positions receive
the acquisition chain, which is local to the window that owns each part.

Statistics per variant and Simulink day run, against the real held-out nominal
windows (six summary features of min-max normalized windows):
  disc       |accuracy - 0.5| of the forest, REPEATS splits
  median_<f> median of feature f

Outputs (background_chain/results): background_variants.csv (per repeat),
background_variants_summary.csv (means and medians)
Usage: python background_variants.py [variant ...] [tag=<output suffix>]
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BS, "longrun"))
sys.path.insert(0, BS)
import event_process as EP  # noqa: E402
import stream_compose as SC  # noqa: E402

OUT = os.path.join(HERE, "results")
SPLIT = 0
WORKERS = 3
REPEATS = 5
FEATURES = ("mean", "std", "min", "max", "range", "lag1")
DAYS = {"day 1": "day_seed1.mat", "day 2": "day_seed2.mat", "day 3": "day_seed3.mat"}
FLOOR = SC.FLOOR
CHANNELS = os.path.join(os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets"), r"ESA-Mission1\channels.csv")

# Switches: crossfade (slow part blended over overlaps), texture ("owned" part
# or "none"), impulses (factor on the impulse counts), down_sign (sign given to
# the relative downward toggles).
#
# tc_core.fit_texture stores amp_dn as a positive magnitude (sgn * median of the
# negative residuals), while tc_core.apply_texture and the Gain block Amp_dn of
# tc_chain.slx add amp_dn * on: relative downward toggles are therefore replayed
# upward, identically in Python and Simulink. down_sign = -1 passes -|amp_dn| to
# the same chain (parameter change only, no block change).
VARIANTS = {
    "as stream": dict(crossfade=True, texture="owned", impulses=1.0, down_sign=1.0),
    "no impulses": dict(crossfade=True, texture="owned", impulses=0.0, down_sign=1.0),
    "no acquisition chain": dict(crossfade=True, texture="none", impulses=1.0, down_sign=1.0),
    "no cross-fade": dict(crossfade=False, texture="owned", impulses=1.0, down_sign=1.0),
    "down toggles downward": dict(crossfade=True, texture="owned", impulses=1.0, down_sign=-1.0),
    "down toggles downward, no cross-fade": dict(crossfade=False, texture="owned", impulses=1.0, down_sign=-1.0),
    "down toggles downward, range gain": dict(crossfade=True, texture="owned", impulses=1.0, down_sign=-1.0, gain=True),
    "range gain": dict(crossfade=True, texture="owned", impulses=1.0, down_sign=1.0, gain=True),
    "down toggles downward, activity-matched source": dict(crossfade=True, texture="owned", impulses=1.0,
                                                          down_sign=-1.0, match=True),
    "down toggles downward, range gain, activity-matched source": dict(crossfade=True, texture="owned", impulses=1.0,
                                                                      down_sign=-1.0, gain=True, match=True),
    "down toggles downward, channel grid": dict(crossfade=True, texture="owned", impulses=1.0, down_sign=-1.0,
                                               grid=True),
    "down toggles downward, channel grid, activity-matched source": dict(crossfade=True, texture="owned",
                                                                        impulses=1.0, down_sign=-1.0, grid=True,
                                                                        match=True),
    "down toggles downward, channel grid, group-matched source": dict(crossfade=True, texture="owned",
                                                                     impulses=1.0, down_sign=-1.0, grid=True,
                                                                     match="group"),
    "down toggles downward, channel grid, own source (fitting channels)": dict(crossfade=True, texture="owned",
                                                                              impulses=1.0, down_sign=-1.0,
                                                                              grid=True, match="own"),
    "full residual noise, channel grid": dict(crossfade=True, texture="owned", impulses=1.0, down_sign=-1.0,
                                              grid=True, noise="full"),
    "full residual noise only, channel grid": dict(crossfade=True, texture="owned", impulses=1.0, down_sign=-1.0,
                                                   grid=True, noise="full only"),
    "full residual noise only, channel grid, group-matched source": dict(crossfade=True, texture="owned",
                                                                         impulses=1.0, down_sign=-1.0, grid=True,
                                                                         noise="full only", match="group"),
    "phase-kept residual, channel grid": dict(crossfade=True, texture="owned", impulses=1.0, down_sign=-1.0,
                                              grid=True, noise="phase"),
    "phase-kept residual, channel grid, group-matched source": dict(crossfade=True, texture="owned", impulses=1.0,
                                                                    down_sign=-1.0, grid=True, noise="phase",
                                                                    match="group"),
    "phase-kept residual, channel grid, sensor low-pass": dict(crossfade=True, texture="owned", impulses=1.0,
                                                              down_sign=-1.0, grid=True, noise="phase",
                                                              lowpass=201),
    "phase-kept residual, channel grid, sensor low-pass, group-matched source": dict(
        crossfade=True, texture="owned", impulses=1.0, down_sign=-1.0, grid=True, noise="phase", lowpass=201,
        match="group"),
    "down toggles downward, channel grid, sensor low-pass": dict(crossfade=True, texture="owned", impulses=1.0,
                                                                 down_sign=-1.0, grid=True, lowpass=201),
    "phase-kept residual, channel grid, no cross-fade": dict(crossfade=False, texture="owned", impulses=1.0,
                                                             down_sign=-1.0, grid=True, noise="phase"),
    "down toggles downward, channel grid, channel shaping filter, group-matched source": dict(
        crossfade=True, texture="owned", impulses=1.0, down_sign=-1.0, grid=True, shaping=True, match="group"),
    "down toggles downward, channel grid, channel shaping filter, own source (fitting channels)": dict(
        crossfade=True, texture="owned", impulses=1.0, down_sign=-1.0, grid=True, shaping=True, match="own"),
}
# shaping = True: the satellite signal passes a fixed linear filter of the source
# channel before it is scaled to the slow deviation of the source window, as the
# transfer function of the sensor and conditioning of that channel (a Discrete
# FIR block before the scaling Gain in a renamed copy of tc_chain.slx, one
# coefficient vector per channel). The gain of the filter at every frequency is
# the mean magnitude spectrum of the detrended slow part of 30 windows of the
# source channel over the mean magnitude spectrum of the satellite signal,
# bounded where the satellite spectrum is weak; the filter is zero phase,
# windowed to WINDOW taps. Only fitting channels serve as sources, so no
# held-out window enters the filter.
_SHAPE = {}
# lowpass = L: the satellite signal passes a moving average of L samples before
# it is scaled to the slow deviation of the source window, as the averaging of
# a sensor with limited bandwidth (a Discrete FIR block before the scaling Gain
# in a renamed copy of tc_chain.slx). The Simulink attitude signal has most of
# its energy near 60 cycles per window, which the running median of the slow
# part (201 samples) removes, so without the filter the slow part of a composed
# window keeps only a fraction of the slow deviation of its source window
# (channel_41: 0.011 against 0.039).
# noise = "phase": the whole residual of the source window, periodic part
# included, centered once on its median; for a periodic window every block
# starts at a position of the source with the phase of the output position, so
# the periodic waveform and its harmonics stay aligned. The fitted sinusoid,
# toggles and impulses are switched off because the residual already holds them.
# A fitted sinusoid plus residual blocks with random phase double the range of
# periodic channels (channel_41: 1.8 against 1.0 of the real windows).
# noise = "full": the noise of every owned part is a block bootstrap of the whole
# residual of the source window (window minus its slow part), blocks centered on
# their median, instead of the calm runs within five robust spreads only; the
# calm runs drop the one-sided tail of the skewed channels and about half of
# their residual spread. Toggles and impulses are still added.
# noise = "full only": the same residual, which already holds the toggles and the
# impulses of the source window, with toggles and impulses switched off. In
# tc_chain.slx the residual enters as the existing noise input (no block change).
# match = "group": the fitting source of each held-out channel is drawn among the
# fitting channels of the same channel group of the mission channel table, then
# of the same subsystem and physical unit, then of the same activity class.
# match = "own": diagnostic upper reference; every fitting channel is composed
# from its own parameters at the positions of its real nominal windows, and its
# windows are compared with the real held-out windows, as the real fitting half.
# grid = True: every owned part is quantized on the converter grid of the source
# channel instead of a grid with a random offset for every owned part. The step
# q of a window times its raw scale is the converter step of the channel
# (constant per channel), and the window minima lie on one common grid; the
# grid is fixed by the median raw step and the minimum of the first quantized
# window of the channel, expressed in normalized units of each window. In
# tc_chain.slx this is tc_q and tc_qoff set per window from the same two
# channel values (parameter change only).
# match = True: the fitting source of each held-out channel is drawn among the
# fitting channels of the same activity class (more than half of the nominal
# windows flat, normalized std below 0.02, or not). The class is a static
# channel feature, as the channel roles of the generated marks.
# gain = True: after the acquisition chain, a gain around the median of the
# owned part sets its range, in normalized units of the source window, to the
# raw range of the source window over its scale (1 unless the window is flat),
# as a Gain block with a per-window parameter.


def init(run_path):
    """Worker state of stream_compose plus the range of every source window."""
    SC.init(run_path)
    w = SC.window_table()
    for c, g in w.groupby("channel"):
        if c in SC._G["src"]:
            g = g[np.isfinite(g.level)]
            SC._G["src"][c]["ptp"] = ((g.raw_max - g.raw_min) / g.scale).values
            p = g[g.q > 0]
            qraw = float((p.q * p.scale).median()) if len(p) else 0.0
            SC._G["src"][c]["qraw"] = qraw
            SC._G["src"][c]["qorigin"] = float(p.raw_min.iloc[0]) if len(p) else 0.0


def shaping_fir(c):
    """Zero-phase FIR coefficients of the shaping filter of source channel c (cached per process)."""
    if c in _SHAPE:
        return _SHAPE[c]
    n = SC.WINDOW
    if "sat_spec" not in _SHAPE:
        rs = np.random.default_rng([SPLIT, 71])
        _SHAPE["sat_spec"] = np.mean([np.abs(np.fft.rfft(s - s.mean())) for s in
                                      (SC.satellite(n, rs).astype(np.float64) for _ in range(200))], axis=0)
    sat_spec = _SHAPE["sat_spec"]
    src = SC._G["src"][c]
    rc = np.random.default_rng([SPLIT, 72, sum(map(ord, c))])
    t = np.arange(n)
    sp = []
    for jj in rc.choice(len(src["files"]), min(30, len(src["files"])), replace=False):
        x = np.nan_to_num(np.load(src["files"][jj]).astype(np.float64).ravel())[:n]
        if len(x) < n:
            continue
        s = SC.T.slow_part(x)
        sp.append(np.abs(np.fft.rfft(s - np.polyval(np.polyfit(t, s, 1), t))))
    H = np.mean(sp, axis=0) / (sat_spec + 0.01 * sat_spec.max())
    h = np.roll(np.fft.irfft(H, n=n), n // 2) * np.hanning(n)
    _SHAPE[c] = h
    return h


def gain(z, src, j, opt):
    """Optional amplitude gain of the slow background piece, scaled on its range."""
    if not opt.get("gain", False):
        return z
    r = float(np.ptp(z))
    if r <= 1e-12:
        return z
    m = float(np.median(z))
    return m + (z - m) * (src["ptp"][j] / r)


def features(w):
    """Six summary features of common_utils.extract_features on one normalized window."""
    z = ((w - w.min()) / max(float(np.ptp(w)), FLOOR)).astype(np.float16).astype(np.float64)
    lag1 = np.corrcoef(z[:-1], z[1:])[0, 1] if z.std() > 1e-8 else 0.0
    return np.array([z.mean(), z.std(), z.min(), z.max(), np.ptp(z), np.nan_to_num(lag1)])


# The real windows are dataset files, already normalized once as
# (raw - raw_min) / max(raw range, FLOOR), and the evaluation normalizes them a
# second time with the same floor; a real window keeps a range below 1 only when
# its raw range is below FLOOR squared (5.5% of the held-out nominal windows),
# while a composed window in raw units normalized once keeps a range below 1
# whenever its raw range is below FLOOR (27% to 36%). With BV_NORM=files the
# composed windows pass the same two normalizations as the real ones.
NORM_FILES = os.environ.get("BV_NORM", "") == "files"


def features_raw(w):
    """Features of a composed window in raw units, normalized as the real dataset files when NORM_FILES is set."""
    if NORM_FILES:
        w = (w - w.min()) / max(float(np.ptp(w)), FLOOR)
    return features(w)


def full_noise(path, per_a, per_p, n, rng):
    """Block bootstrap of the whole residual of a real window, without the calm-run selection of stream_compose."""
    x = np.nan_to_num(np.load(path).astype(np.float64).ravel())
    r = x - SC.T.slow_part(x)
    if per_a > 0 and per_p > 0:
        r = r - SC.T.sinusoid_fit(r, per_p)
    b = min(SC.CALM_BLOCK, len(r))
    out, k = np.empty(n), 0
    while k < n:
        s = rng.integers(len(r) - b + 1)
        blk = r[s:s + b]
        m = min(b, n - k)
        out[k:k + m] = blk[:m] - np.median(blk)
        k += m
    return out


def phase_noise(path, per_a, per_p, n, rng):
    """Block bootstrap of the whole residual including its periodic part; block starts keep the phase of the period."""
    x = np.nan_to_num(np.load(path).astype(np.float64).ravel())
    r = x - SC.T.slow_part(x)
    r = r - np.median(r)
    b = min(SC.CALM_BLOCK, len(r))
    periodic = per_a > 0 and per_p > 0
    phase = rng.uniform(0, per_p) if periodic else 0.0
    out, k = np.empty(n), 0
    while k < n:
        if periodic:
            m = rng.integers(int((len(r) - b) // per_p) + 1)
            s = int(round((phase + k) % per_p + m * per_p))
            s = min(max(s, 0), len(r) - b)
        else:
            s = rng.integers(len(r) - b + 1)
        mlen = min(b, n - k)
        out[k:k + mlen] = r[s:s + mlen]
        k += mlen
    return out


def texture(z, src, j, rng, share, opt):
    """Texture stage of one stream piece: quantizer grid, toggles and noise, as selected by the variant options."""
    grid = opt.get("grid", False)
    noise = opt.get("noise", "calm")
    q = float(src["tex"][j][SC.PARAMS.index("q")])
    if opt["impulses"] != 1.0 or opt["down_sign"] != 1.0 or grid or noise in ("full only", "phase"):
        tex = src["tex"][j].copy()
        for key in ("imp_n_up", "imp_n_dn"):
            tex[SC.PARAMS.index(key)] *= opt["impulses"]
        i = SC.PARAMS.index("amp_dn")
        tex[i] = opt["down_sign"] * abs(tex[i])
        if grid:
            tex[SC.PARAMS.index("q")] = 0.0
        if noise in ("full only", "phase"):
            for key in ("rho_up", "rho_dn", "imp_n_up", "imp_n_dn"):
                tex[SC.PARAMS.index(key)] = 0.0
        if noise == "phase":
            per = (float(tex[SC.PARAMS.index("per_a")]), float(tex[SC.PARAMS.index("per_p")]))
            tex[SC.PARAMS.index("per_a")] = 0.0
        src = {**src, "tex": {j: tex}}
    if noise == "calm":
        z = SC.texture(z, src, j, rng, share)
    else:
        calm = SC.calm_noise
        if noise == "phase":
            SC.calm_noise = lambda path, a, p, n, g: phase_noise(path, per[0], per[1], n, g)
        else:
            SC.calm_noise = full_noise
        try:
            z = SC.texture(z, src, j, rng, share)
        finally:
            SC.calm_noise = calm
    if grid and q > 0 and src.get("qraw", 0.0) > 0:
        # Converter grid of the channel in normalized units of window j.
        qz = src["qraw"] / src["scale"][j]
        off = ((src["qorigin"] - src["raw_min"][j]) / src["scale"][j]) % qz
        z = qz * np.round((z - off) / qz) + off
    return z


def compose(task, opt):
    """Background-only stream of one channel; descriptors of the windows at task['keep']."""
    rng = np.random.default_rng([SPLIT, 93, task["k"]])
    st = task["starts"].astype(int)
    n, length = len(st), int(st[-1]) + SC.WINDOW
    src = SC._G["src"][task["source"]]
    nf = len(src["level"])
    j = np.concatenate([(rng.integers(nf) + np.arange(SC.BLOCK_W)) % nf
                        for _ in range(int(np.ceil(n / SC.BLOCK_W)))])[:n]
    sat = SC.satellite(length, rng)
    if opt.get("lowpass", 0):
        sat = uniform_filter1d(sat.astype(np.float64), int(opt["lowpass"]), mode="nearest")
    if opt.get("shaping", False):
        sat = fftconvolve(sat.astype(np.float64), shaping_fir(task["source"]), mode="same")
    keep = np.asarray(task["keep"], dtype=int)
    if not opt["crossfade"]:
        out = []
        for k in keep:
            b = SC.background(src, j[k], sat[st[k]:st[k] + SC.WINDOW].astype(np.float64))
            if opt["texture"] == "owned":
                z = texture((b - src["raw_min"][j[k]]) / src["scale"][j[k]], src, j[k], rng, 1.0, opt)
                z = gain(z, src, j[k], opt)
                b = src["raw_min"][j[k]] + src["scale"][j[k]] * z
            out.append(features_raw(b))
        return task["channel"], np.array(out)
    y = np.zeros(length)
    wt = np.zeros(length)
    for k in range(n):
        ov_prev = max(0, st[k - 1] + SC.WINDOW - st[k]) if k else 0
        ov_next = max(0, st[k] + SC.WINDOW - st[k + 1]) if k + 1 < n else 0
        ramp = np.ones(SC.WINDOW)
        if ov_prev:
            ramp[:ov_prev] = np.minimum(ramp[:ov_prev], (np.arange(ov_prev) + 0.5) / ov_prev)
        if ov_next:
            ramp[SC.WINDOW - ov_next:] = np.minimum(ramp[SC.WINDOW - ov_next:],
                                                    1.0 - (np.arange(ov_next) + 0.5) / ov_next)
        y[st[k]:st[k] + SC.WINDOW] += ramp * SC.background(src, j[k], sat[st[k]:st[k] + SC.WINDOW].astype(np.float64))
        wt[st[k]:st[k] + SC.WINDOW] += ramp
    cov = wt > 0
    y[cov] /= wt[cov]
    if not cov.all():
        y[~cov] = np.interp(np.flatnonzero(~cov), np.flatnonzero(cov), y[cov])
    if opt["texture"] == "owned":
        lb = np.array([(st[k] + st[k - 1] + SC.WINDOW) // 2 if k and st[k] < st[k - 1] + SC.WINDOW else st[k]
                       for k in range(n)])
        rb = np.array([lb[k + 1] if k + 1 < n and st[k + 1] < st[k] + SC.WINDOW else st[k] + SC.WINDOW
                       for k in range(n)])
        # Only the parts that fall inside a kept window are textured.
        need = np.zeros(n, bool)
        for k in keep:
            need |= (rb > st[k]) & (lb < st[k] + SC.WINDOW)
        for k in np.flatnonzero(need):
            if rb[k] <= lb[k]:
                continue
            z = (y[lb[k]:rb[k]] - src["raw_min"][j[k]]) / src["scale"][j[k]]
            z = texture(z, src, j[k], rng, (rb[k] - lb[k]) / SC.WINDOW, opt)
            z = gain(z, src, j[k], opt)
            y[lb[k]:rb[k]] = src["raw_min"][j[k]] + src["scale"][j[k]] * z
    return task["channel"], np.array([features_raw(y[st[k]:st[k] + SC.WINDOW]) for k in keep])


def run_variant(args):
    """Compose the streams of one task with one variant, in a worker process."""
    task, opt = args
    return compose(task, opt)


def real_features():
    """Features of the held-out real nominal windows of Mission 1."""
    idx = pd.read_csv(os.path.join(OUT, "eval", "window_eval_real_index.csv"))
    idx = idx[(idx.set == "held-out") & (idx.labeled == 0)]
    F = np.array([features(np.nan_to_num(np.load(f).astype(np.float64).ravel())) for f in idx.file])
    return idx, F


def forest(Fr, Fg, r):
    """Random forest real-versus-generated accuracy on window features, for one repetition."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    rg = np.random.default_rng([r, 11])
    n = min(len(Fr), len(Fg))
    F = np.concatenate([Fr[rg.choice(len(Fr), n, replace=False)], Fg[rg.choice(len(Fg), n, replace=False)]])
    lab = np.r_[np.ones(n), np.zeros(n)]
    tr, te, ytr, yte = train_test_split(F, lab, test_size=0.3, random_state=r, stratify=lab)
    clf = RandomForestClassifier(n_estimators=100, random_state=r, n_jobs=4).fit(tr, ytr)
    return abs(float((clf.predict(te) == yte).mean()) - 0.5)


def main(names, tag=None):
    """Compose the selected variants, evaluate them against real nominal windows and write the tables."""
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    idx, Fr = real_features()
    ch, starts, events = EP.load()
    allc = np.unique(ch.index.values)
    half = sorted(set(np.random.default_rng(SPLIT).choice(allc, len(allc) // 2, replace=False)))
    fit = [c for c in allc if c not in half]
    wt = SC.window_table()
    nom = wt[wt.label == "Nominal"]
    flat = nom.groupby("channel")["std"].apply(lambda v: bool((v < 0.02).mean() > 0.5)).to_dict()
    table = pd.read_csv(CHANNELS).set_index("Channel")
    idx_all = pd.read_csv(os.path.join(OUT, "eval", "window_eval_real_index.csv"))
    idx_fit = idx_all[(idx_all.set == "fitting") & (idx_all.labeled == 0)]
    feats = {"real held-out": Fr}
    rows, med = [], [dict(day="", variant="real held-out", n=len(Fr),
                          **{f: float(np.median(Fr[:, i])) for i, f in enumerate(FEATURES)})]
    for day, mat in DAYS.items():
        run = os.path.join(BS, "longrun", mat)
        init(run)
        usable = [c for c in fit if c in SC._G["src"]]
        rng = np.random.default_rng([SPLIT, 92])
        rng_m = np.random.default_rng([SPLIT, 94])
        tasks, tasks_m = [], []
        for k, c in enumerate(half):
            keep = idx[idx.channel == c].window.values
            if len(keep):
                tasks.append(dict(k=k, channel=c, source=str(rng.choice(usable)), starts=np.asarray(starts[c]),
                                  keep=np.sort(keep)))
                same = [u for u in usable if flat.get(u, False) == flat.get(c, False)] or usable
                tasks_m.append({**tasks[-1], "source": str(rng_m.choice(same))})
        rng_g = np.random.default_rng([SPLIT, 95])
        tasks_g = []
        for t in tasks:
            c = t["channel"]
            pool_g = ([u for u in usable if table.Group[u] == table.Group[c]]
                      or [u for u in usable if table.Subsystem[u] == table.Subsystem[c]
                          and table["Physical Unit"][u] == table["Physical Unit"][c]]
                      or [u for u in usable if flat.get(u, False) == flat.get(c, False)] or usable)
            tasks_g.append({**t, "source": str(rng_g.choice(pool_g))})
        tasks_o = []
        for k, c in enumerate(fit):
            keep = idx_fit[idx_fit.channel == c].window.values
            if len(keep) and c in usable:
                tasks_o.append(dict(k=1000 + k, channel=c, source=c, starts=np.asarray(starts[c]), keep=np.sort(keep)))
        with Pool(WORKERS, initializer=init, initargs=(run,)) as pool:
            for name in names:
                mode = VARIANTS[name].get("match", False)
                tl = {"group": tasks_g, "own": tasks_o}.get(mode, tasks_m) if mode else tasks
                out = pool.map(run_variant, [(t, VARIANTS[name]) for t in tl])
                Fg = np.concatenate([F for _, F in out])
                feats[f"{day}|{name}"] = Fg
                med.append(dict(day=day, variant=name, n=len(Fg),
                                **{f: float(np.median(Fg[:, i])) for i, f in enumerate(FEATURES)}))
                for r in range(REPEATS):
                    rows.append(dict(day=day, variant=name, repeat=r, disc=forest(Fr, Fg, r)))
                print(f"{day} {name:24s} disc {np.mean([q['disc'] for q in rows[-REPEATS:]]):.3f} "
                      f"std {med[-1]['std']:.3f} mean {med[-1]['mean']:.3f} lag1 {med[-1]['lag1']:.3f} "
                      f"({time.time() - t0:.0f} s)", flush=True)
    d = pd.DataFrame(rows)
    m = pd.DataFrame(med)
    if tag is None:
        tag = "" if names == list(VARIANTS) else "_" + "_".join(n.replace(" ", "-") for n in names)
    d.to_csv(os.path.join(OUT, f"background_variants{tag}.csv"), index=False, encoding="utf-8", lineterminator="\n")
    np.savez_compressed(os.path.join(OUT, f"background_variants_features{tag}.npz"), **feats)
    s = d.groupby("variant", sort=False).disc.agg(disc_mean="mean", disc_std="std").join(
        m[m.variant != "real held-out"].groupby("variant", sort=False)[list(FEATURES)].mean())
    s.loc["real held-out", list(FEATURES)] = m[m.variant == "real held-out"][list(FEATURES)].values[0]
    s.to_csv(os.path.join(OUT, f"background_variants_summary{tag}.csv"), encoding="utf-8", lineterminator="\n")
    pd.set_option("display.width", 220)
    print(s.round(3).to_string())
    print(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("tag=")]
    tags = [a[4:] for a in sys.argv[1:] if a.startswith("tag=")]
    main(args or list(VARIANTS), "_" + tags[0] if tags else None)
