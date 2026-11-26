"""
Telemetry acquisition chain: fit on real windows and generation.

A window is described as slow(t) + texture(t), where slow is a running median of
the signal and texture is what the acquisition chain adds on top of it:
  - first-order autoregressive (AR(1)) Gaussian noise with spread sigma and
    lag-1 coefficient phi,
  - two-sided impulsive toggles (upward and downward excursions of fixed
    amplitude, Bernoulli onsets of rate rho and geometric duration of mean lam),
  - a uniform quantizer of step q.
Every block has a direct Simulink counterpart (Band-Limited White Noise or
Random Number, Discrete Filter, Random Number + Compare To Constant + Gain,
Quantizer), so a fitted parameter vector can be replayed in the model.
"""
import numpy as np
from scipy.ndimage import median_filter

SLOW_KERNEL = 201
SEG_KERNEL = 5
MIN_TOGGLE_RUNS = 20
BANK_TAG = "_v5"
TEX_KEYS = ("sigma", "phi", "rho_up", "amp_up", "lam_up", "abs_up", "lvl_up", "rho_dn", "amp_dn", "lam_dn", "abs_dn", "lvl_dn",
            "q", "per_a", "per_p")
IMP_KEYS = ("imp_n_up", "imp_a_up", "imp_amax_up", "imp_len_up", "imp_n_dn", "imp_a_dn", "imp_amax_dn", "imp_len_dn")


def slow_part(x, kernel=SLOW_KERNEL):
    """Running median used as the slow component of a window."""
    return median_filter(np.asarray(x, dtype=np.float64), size=kernel, mode="nearest")


def _runs(mask):
    """Number of runs and mean run length of the True values of a boolean array."""
    if not mask.any():
        return 0, 0.0
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    starts = np.flatnonzero(np.diff(m) == 1)
    ends = np.flatnonzero(np.diff(m) == -1)
    return len(starts), float(np.mean(ends - starts))


def _spans(mask):
    """Start and end (exclusive) indices of the runs of True values of a boolean array."""
    m = np.concatenate([[0], np.asarray(mask).astype(np.int8), [0]])
    return np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)


def _clusters(starts, ends, gap):
    """Groups of runs separated by fewer than gap samples, as lists of run indices."""
    groups = []
    for i in range(len(starts)):
        if groups and starts[i] - ends[groups[-1][-1]] < gap:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def cluster_gap(n):
    """Separation below which excursions are taken as one burst (0.5 % of the window, at least 3 samples)."""
    return max(3, n // 200)


def quant_step(x, tol=0.15, min_share=0.9):
    """Step of a uniform quantizer consistent with the first differences of x, or 0 when x is not quantized."""
    d = np.abs(np.diff(np.asarray(x, dtype=np.float64)))
    d = d[d > 1e-9]
    if len(d) < 20:
        return 0.0
    q = float(np.percentile(d, 2))
    if q <= 0:
        return 0.0
    k = d / q
    on_grid = np.abs(k - np.round(k)) < tol
    return q if on_grid.mean() >= min_share and np.median(k) < 50 else 0.0


def fit_periodic(r, min_period=3.0, max_period=400.0, min_share=0.3):
    """
    Dominant fast oscillation of a residual (Sine Wave block): amplitude and
    period of the least-squares sinusoid at the strongest spectral peak, or
    (0, 0) when that peak holds less than min_share of the residual power.
    """
    r = np.asarray(r, dtype=np.float64) - np.mean(r)
    n = len(r)
    if n < 4 * min_period or not np.any(r):
        return 0.0, 0.0
    spec = np.abs(np.fft.rfft(r)) ** 2
    k = np.arange(len(spec))
    valid = (k > 0) & (n / np.maximum(k, 1) >= min_period) & (n / np.maximum(k, 1) <= max_period)
    if not valid.any():
        return 0.0, 0.0
    kp = int(np.flatnonzero(valid)[np.argmax(spec[valid])])
    share = spec[max(kp - 2, 1):kp + 3].sum() / max(spec[1:].sum(), 1e-30)
    if share < min_share:
        return 0.0, 0.0
    # Parabolic interpolation of the log spectrum around the peak for a fractional bin.
    if 1 <= kp < len(spec) - 1:
        a, b, c = np.log(spec[kp - 1:kp + 2] + 1e-30)
        den = a - 2 * b + c
        kp = kp + (0.5 * (a - c) / den if den < 0 else 0.0)
    period = n / kp
    t = np.arange(n)
    basis = np.column_stack([np.sin(2 * np.pi * t / period), np.cos(2 * np.pi * t / period)])
    coef = np.linalg.lstsq(basis, r, rcond=None)[0]
    return float(np.hypot(*coef)), float(period)


def sinusoid_fit(r, period):
    """Least-squares sinusoid of the given period fitted to r."""
    t = np.arange(len(r))
    basis = np.column_stack([np.sin(2 * np.pi * t / period), np.cos(2 * np.pi * t / period)])
    return basis @ np.linalg.lstsq(basis, r - np.mean(r), rcond=None)[0]


def fit_texture(x, slow=None, mask=None, return_masks=False):
    """Texture parameters of a window (dict with TEX_KEYS), estimated on the samples flagged by mask; with return_masks also the up and down toggle masks."""
    x = np.asarray(x, dtype=np.float64)
    if slow is None:
        slow = slow_part(x)
    r = x - slow
    if mask is None:
        mask = np.ones(len(x), dtype=bool)
    per_a, per_p = fit_periodic(r[mask])
    if per_a > 0 and mask.all():
        r = r - sinusoid_fit(r, per_p)
    rm = r[mask]
    mad = 1.4826 * np.median(np.abs(rm - np.median(rm))) if len(rm) else 0.0
    # On quantized windows most residuals sit exactly on the running median and the
    # MAD collapses to zero; the spread of the first differences is used instead.
    if len(rm) > 2:
        dr = np.diff(rm)
        lo_q, hi_q = np.percentile(dr, [1, 99])
        dr = dr[(dr >= lo_q) & (dr <= hi_q)]
        mad = max(mad, float(dr.std()) / np.sqrt(2.0) if len(dr) > 2 else 0.0)
    thr = max(5.0 * mad, 0.02 * float(np.ptp(x)), 1e-12)
    up = (r > thr) & mask
    dn = (r < -thr) & mask
    calm = mask & ~up & ~dn
    rc = r[calm]
    sigma = float(rc.std()) if len(rc) > 10 else 0.0
    phi = 0.0
    if sigma > 1e-9 and len(rc) > 10:
        a, b = r[:-1], r[1:]
        both = calm[:-1] & calm[1:]
        if both.sum() > 10:
            phi = float(np.clip(np.corrcoef(a[both], b[both])[0, 1], -0.95, 0.995))
    out = dict(sigma=sigma, phi=phi if np.isfinite(phi) else 0.0, q=quant_step(x[mask]), per_a=per_a, per_p=per_p)
    n = max(int(mask.sum()), 1)
    for key, m, sgn in (("up", up, 1.0), ("dn", dn, -1.0)):
        k, lam = _runs(m)
        # A few isolated excursions or bursts are the event itself, not a recurrent property of the acquisition chain.
        if len(_clusters(*_spans(m), cluster_gap(len(x)))) < MIN_TOGGLE_RUNS:
            k, lam = 0, 1.0
        out[f"rho_{key}"] = k / n
        out[f"lam_{key}"] = max(lam, 1.0)
        out[f"amp_{key}"] = float(sgn * np.median(r[m])) if k else 0.0
        # Toggles that always reach the same value (a code limit) are replayed as an absolute level.
        absolute = False
        if k:
            mad_rel = np.median(np.abs(r[m] - np.median(r[m])))
            mad_abs = np.median(np.abs(x[m] - np.median(x[m])))
            absolute = bool(mad_abs < 0.5 * mad_rel)
        out[f"abs_{key}"] = float(absolute)
        out[f"lvl_{key}"] = float(np.median(x[m])) if k else 0.0
    return (out, up, dn) if return_masks else out


def ar1(n, phi, rng):
    """Unit-variance AR(1) sequence (Discrete Filter sqrt(1-phi^2) / (1 - phi z^-1) driven by white noise)."""
    e = rng.standard_normal(n)
    if abs(phi) < 1e-6:
        return e
    from scipy.signal import lfilter
    y = lfilter([np.sqrt(1.0 - phi * phi)], [1.0, -phi], e)
    # The filter state starts at zero; the first sample is drawn from the stationary law.
    y[0] = e[0]
    return y


def toggles(n, rho, lam, rng):
    """
    0/1 pulse train of a two-state Markov switch: on(k) = onset(k) or
    (on(k-1) and hold(k)), with Bernoulli onsets of probability rho and hold
    probability 1 - 1/lam (Uniform Random Number, Compare To Constant,
    Logical Operator and Unit Delay blocks). Off and on runs are therefore
    geometric with release probability (1 - rho) / lam.
    """
    out = np.zeros(n, dtype=np.float64)
    if rho <= 0:
        return out
    p_off = min(max((1.0 - rho) / max(lam, 1.0), 1e-9), 1.0)
    k, on = 0, False
    while k < n:
        d = int(rng.geometric(p_off if on else rho)) - (0 if on else 1)
        if on:
            out[k:k + d] = 1.0
        k += d
        on = not on
    return out


def apply_texture(slow, tex, rng):
    """Acquisition chain applied to a slow signal: AR(1) noise, periodic component, toggles, isolated impulses and quantizer."""
    n = len(slow)
    y = np.asarray(slow, dtype=np.float64) + tex["sigma"] * ar1(n, tex["phi"], rng)
    if tex.get("per_a", 0.0) > 0 and tex.get("per_p", 0.0) > 0:
        y = y + tex["per_a"] * np.sin(2 * np.pi * np.arange(n) / tex["per_p"] + rng.uniform(0, 2 * np.pi))
    for key in ("up", "dn"):
        if tex[f"rho_{key}"] > 0 and tex[f"amp_{key}"] != 0:
            t = toggles(n, tex[f"rho_{key}"], tex[f"lam_{key}"], rng)
            if tex.get(f"abs_{key}", 0.0) > 0:
                y = np.where(t > 0, tex[f"lvl_{key}"], y)
            else:
                y = y + tex[f"amp_{key}"] * t
    if "imp_n_up" in tex:
        y = y + impulses(n, tex, rng)
    q = tex["q"]
    if q > 0:
        off = rng.random() * q
        y = q * np.round((y - off) / q) + off
    return y


def noise_spread(x):
    """Robust spread of the sample-to-sample noise of x (trimmed first differences / sqrt 2)."""
    d = np.diff(np.asarray(x, dtype=np.float64))
    if len(d) < 3:
        return 0.0
    lo_q, hi_q = np.percentile(d, [1, 99])
    d = d[(d >= lo_q) & (d <= hi_q)]
    return float(d.std()) / np.sqrt(2.0) if len(d) > 2 else 0.0


def fit_impulses(x, base, min_rel=0.05, local_kernel=21):
    """
    Isolated short excursions of x above or below a reference slow signal (the
    composite rebuilt from the extracted segment): number of runs, median and
    maximum peak amplitude, mean run length, per side. Windows with recurrent
    excursions (toggling) are described by the toggle parameters instead.
    """
    x = np.asarray(x, dtype=np.float64)
    r = x - base
    # An excursion must also stand out of the local running median of x, so that a
    # misplaced step of the rebuilt composite is not taken for an impulse.
    r_loc = x - median_filter(x, size=local_kernel, mode="nearest")
    thr = max(6.0 * noise_spread(x), min_rel * float(np.ptp(x)), 1e-12)
    out = {}
    for key, sgn in (("up", 1.0), ("dn", -1.0)):
        m = (sgn * r > thr) & (sgn * r_loc > thr)
        starts, ends = _spans(m)
        groups = _clusters(starts, ends, cluster_gap(len(x)))
        if 0 < len(groups) < MIN_TOGGLE_RUNS:
            peaks = np.array([max(np.max(sgn * r[starts[i]:ends[i]]) for i in g) for g in groups])
            out.update({f"imp_n_{key}": float(len(groups)), f"imp_a_{key}": float(np.median(peaks)),
                        f"imp_amax_{key}": float(peaks.max()), f"imp_len_{key}": float(np.mean(ends - starts))})
        else:
            out.update({f"imp_n_{key}": 0.0, f"imp_a_{key}": 0.0, f"imp_amax_{key}": 0.0, f"imp_len_{key}": 1.0})
    return out


def impulses(n, imp, rng):
    """Isolated excursions at uniform positions: the largest with the maximum fitted peak, the others log-uniform between median and maximum."""
    y = np.zeros(n, dtype=np.float64)
    placed = []
    gap = cluster_gap(n)
    for key, sgn in (("up", 1.0), ("dn", -1.0)):
        k = int(round(imp.get(f"imp_n_{key}", 0.0)))
        if k <= 0:
            continue
        a_med, a_max = max(imp[f"imp_a_{key}"], 1e-12), max(imp[f"imp_amax_{key}"], 1e-12)
        amps = np.exp(rng.uniform(np.log(a_med), np.log(max(a_max, a_med)), k))
        amps[0] = a_max
        anchors = list(placed)
        for i, a in enumerate(amps):
            d = max(1, int(rng.geometric(1.0 / max(imp[f"imp_len_{key}"], 1.0))))
            if anchors:
                # Two-sided bursts: the excursions of the second side follow those of the first one.
                s = int(np.clip(anchors[i % len(anchors)] + rng.integers(-gap, gap + 1), 0, max(n - d, 0)))
            else:
                s = int(rng.integers(0, max(n - d, 1)))
            placed.append(s)
            y[s:s + d] += sgn * a
    return y


def compose_slow(segment, lo, hi, sides, n, slow_kernel=SLOW_KERNEL):
    """
    Slow composite of one window: segment slow part stretched on [lo, hi] and
    linear backgrounds outside it (sides = l_level, l_slope, r_level, r_slope;
    NaN levels hold the interval edge value).
    """
    l_level, l_slope, r_level, r_slope = sides
    y = np.empty(n)
    y[lo:hi + 1] = segment_slow(segment, hi - lo + 1, slow_kernel=slow_kernel)
    if lo > 0:
        y[:lo] = (l_level + l_slope * np.arange(lo)) if np.isfinite(l_level) else y[lo]
    if hi < n - 1:
        y[hi + 1:] = (r_level + r_slope * np.arange(n - hi - 1)) if np.isfinite(r_level) else y[hi]
    return y


def segment_slow(segment, dur, keep=4.0, slow_kernel=SLOW_KERNEL):
    """
    Slow component of a 250-sample segment stretched to dur samples: running
    median of the segment, with the samples that deviate from it by more than
    `keep` robust spreads restored, so that isolated excursions (the event
    itself) survive the smoothing while the small-scale noise is removed.
    """
    s = np.asarray(segment, dtype=np.float64)
    # The kernel spans the same time as the fit-time running median once the segment is stretched to dur samples.
    kernel = max(SEG_KERNEL, int(round(slow_kernel * len(s) / max(dur, 1))) | 1)
    m = median_filter(s, size=min(kernel, len(s) | 1), mode="nearest")
    r = s - m
    spread = 1.4826 * np.median(np.abs(r))
    big = np.abs(r) > max(keep * spread, 1e-3 * max(float(np.ptp(s)), 1e-12))
    m = np.where(big, s, m)
    return np.interp(np.linspace(0.0, 1.0, dur), np.linspace(0.0, 1.0, len(m)), m)


def seg_features_shape(seg):
    """
    Scale-free descriptors of 250-sample segments used to pair a generated
    segment with real windows: the segment is min-max normalized first, since
    the window range is set by the preprocessing of the paired channel.
    """
    seg = np.atleast_2d(np.asarray(seg, dtype=np.float64))
    span = np.ptp(seg, axis=1, keepdims=True)
    u = np.where(span > 1e-12, (seg - seg.min(axis=1, keepdims=True)) / np.maximum(span, 1e-12), 0.0)
    sd = u.std(axis=1)
    d = np.diff(u, axis=1)
    rough = d.std(axis=1) / np.maximum(sd, 1e-6)
    plateau = (np.abs(d) < 1e-3).mean(axis=1)
    sm = median_filter(u, size=(1, SEG_KERNEL), mode="nearest")
    return np.column_stack([u.mean(axis=1), sd, np.minimum(rough, 2.0), plateau,
                            (u - sm).std(axis=1), np.ptp(sm, axis=1), (u > 0.5).mean(axis=1)])


def seg_features(seg):
    """Descriptors of 250-sample segments, in the window-normalized units, used to pair a generated segment with real windows."""
    seg = np.atleast_2d(np.asarray(seg, dtype=np.float64))
    sd = seg.std(axis=1)
    d = np.diff(seg, axis=1)
    rough = d.std(axis=1) / np.maximum(sd, 1e-6)
    plateau = (np.abs(d) < 1e-3).mean(axis=1)
    sm = median_filter(seg, size=(1, SEG_KERNEL), mode="nearest")
    return np.column_stack([seg.mean(axis=1), sd, np.ptp(seg, axis=1), np.minimum(rough, 2.0), plateau,
                            (seg - sm).std(axis=1), np.ptp(sm, axis=1)])


def seg_features_extra(seg):
    """Texture cues kept by the point-sampled segment: lag-1 correlation, share of samples near the maximum and the minimum, clipped kurtosis."""
    seg = np.atleast_2d(np.asarray(seg, dtype=np.float64))
    span = np.maximum(np.ptp(seg, axis=1, keepdims=True), 1e-12)
    u = (seg - seg.min(axis=1, keepdims=True)) / span
    c = seg - seg.mean(axis=1, keepdims=True)
    var = (c ** 2).mean(axis=1)
    lag1 = np.where(var > 1e-14, (c[:, 1:] * c[:, :-1]).mean(axis=1) / np.maximum(var, 1e-30), 0.0)
    kurt = np.where(var > 1e-14, (c ** 4).mean(axis=1) / np.maximum(var, 1e-30) ** 2, 0.0)
    return np.column_stack([lag1, (u > 0.9).mean(axis=1), (u < 0.1).mean(axis=1), np.log1p(np.minimum(kurt, 100.0))])