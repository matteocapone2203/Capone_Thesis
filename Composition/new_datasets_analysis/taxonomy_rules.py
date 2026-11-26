"""Python port of the two NASA taxonomy rules used for the original datasets.

classify_corrected follows relabel/nasa_taxonomy_relabel.m and classify_original follows
relabel/nasa_taxonomy_original.m, with the thresholds of relabel/nasa_relabel_params.m.
Indices are 0-based and inclusive: ranges[k] = (start, end). The MATLAB conventions are
kept where they change results: quantile with the Hazen definition, std with N-1,
running medians centered with shrinking end windows.
"""
import numpy as np
import pandas as pd

P = dict(
    window=250, stride=100, scale_floor=0.01, ref_len_min=250, ref_use_min=50, post_len=100,
    k_exc=3, k_level=3, spike_run_max=50, spike_frac_max=0.2, spike_runs_max=6, ref_q=0.99,
    spike_keep=0.5, flat_frac_min=0.5, drift_r2_min=0.5, drift_len_min=50, erratic_ratio=2.0,
    hf_win=(11, 51), ref_rel=0.5, ref_active_max=0.05, jump_share_min=0.5, step_sharp=0.5,
    step_margin=25, cover_min=0.5, event_len_min=25,
)
ERRATIC_VAR_RATIO_THRESHOLD = 2.0
EPS = np.finfo(float).eps


def movmedian(v, w):
    """Centered running median of odd width w, shrinking at both ends (MATLAB movmedian)."""
    return pd.Series(v).rolling(w, center=True, min_periods=1).median().to_numpy()


def runs(b):
    """Start and end indices (inclusive) of the runs of true values."""
    db = np.diff(np.concatenate(([0], np.asarray(b, dtype=np.int8), [0])))
    return np.column_stack((np.flatnonzero(db == 1), np.flatnonzero(db == -1) - 1))


def step_fit(f, m):
    """Least-squares fit of one level change with at least m samples per side.

    Returns the residual sum of squares, the length of the first level, the size of the
    change and the two levels.
    """
    L = len(f)
    if L < 2 * m:
        return np.inf, 0, 0.0, np.nan, np.nan
    cs = np.cumsum(f)
    cs2 = np.cumsum(f ** 2)
    k = np.arange(m, L - m + 1)
    s1 = cs[k - 1]
    s2 = cs[-1] - s1
    e = (cs2[k - 1] - s1 ** 2 / k) + (cs2[-1] - cs2[k - 1] - s2 ** 2 / (L - k))
    i = int(np.argmin(e))
    c = int(k[i])
    lvl1 = s1[i] / c
    lvl2 = s2[i] / (L - c)
    return float(e[i]), c, abs(lvl2 - lvl1), lvl1, lvl2


def classify_corrected(x, ranges, k, p=P):
    """Corrected fault class of the labeled interval ranges[k] of channel x."""
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    a_s, a_e = int(ranges[k][0]), int(ranges[k][1])
    f = x[a_s:a_e + 1]
    L = len(f)
    ev = dict(cls="Unclassified", branch="", mu_ref=np.nan, scale=np.nan, shift=np.nan,
              flat_frac=np.nan, exc_frac=np.nan, max_run=0, r2=np.nan, trend=np.nan,
              ratio=np.nan, restored=False, r2_step=np.nan, jump=np.nan, jump_share=np.nan,
              ref_active=np.nan, ref_len=0, ref_side="", n_runs=0, n_steps=0, first_exc=-1)

    others = [r for j, r in enumerate(ranges) if j != k]
    len_ref = max(L, p["ref_len_min"])
    lo = max(0, a_s - len_ref)
    prior = [r[1] for r in others if r[0] < a_s]
    if prior:
        lo = max(lo, max(prior) + 1)
    hi = min(n - 1, a_e + len_ref)
    later = [r[0] for r in others if r[1] > a_e]
    if later:
        hi = min(hi, min(later) - 1)
    pre = np.arange(lo, a_s)
    post = np.arange(a_e + 1, hi + 1)
    if len(pre) >= p["ref_use_min"]:
        ref, side = x[pre], "before"
    elif len(post) >= p["ref_use_min"]:
        ref, side = x[post], "after"
    elif max(len(pre), len(post)) >= 10:
        ref, side = (x[pre], "before") if len(pre) >= len(post) else (x[post], "after")
    else:
        ev["branch"] = "no clean reference"
        return ev
    ev["ref_len"], ev["ref_side"] = len(ref), side
    floor_s = p["scale_floor"] * max(np.max(x) - np.min(x), EPS)
    mu = float(np.median(ref))
    s = max(1.4826 * float(np.median(np.abs(ref - mu))), floor_s)
    thr = p["k_level"] * s
    ev["mu_ref"], ev["scale"] = mu, s
    dev_ref = np.abs(ref - mu)

    def quiet(d):
        """True when the reference part stays quiet."""
        return np.mean(dev_ref > p["ref_rel"] * d) <= p["ref_active_max"]

    pl = post[:min(len(post), p["post_len"])]
    lvl_after = np.median(x[pl]) if len(pl) >= 10 else np.median(f[max(0, L - 5):L])
    ev["restored"] = bool(abs(lvl_after - mu) <= thr)

    exc = np.abs(f - mu) > max(p["k_exc"] * s, np.quantile(dev_ref, p["ref_q"], method="hazen"))
    rr = runs(exc) + a_s
    ev["exc_frac"] = np.count_nonzero(exc) / max(L, p["window"])
    if len(rr):
        ev["max_run"] = int(np.max(rr[:, 1] - rr[:, 0] + 1))
        ev["first_exc"] = int(rr[0, 0])
    peak = float(np.max(np.abs(f - mu)))
    ev["ref_active"] = float(np.mean(dev_ref > p["ref_rel"] * peak))

    m_f = float(np.median(f))
    ev["shift"] = abs(m_f - mu)
    ev["flat_frac"] = float(np.mean(np.abs(f - m_f) <= max(0.25 * ev["shift"], 2 * s)))
    sst = max(float(np.sum((f - np.mean(f)) ** 2)), EPS)
    sse_lin = sst
    ev["r2"], ev["trend"] = 0.0, 0.0
    if L >= 3:
        t = np.arange(1, L + 1, dtype=float)
        pf = np.polyfit(t, f, 1)
        sse_lin = float(np.sum((f - np.polyval(pf, t)) ** 2))
        ev["r2"] = 1 - sse_lin / sst
        ev["trend"] = abs(pf[0]) * (L - 1)
    sse_step, c_step, ev["jump"], lvl1, lvl2 = step_fit(f, 5)
    ev["r2_step"] = 1 - sse_step / sst
    fm = movmedian(f, 5)
    d = np.diff(fm)
    big = np.abs(d) > thr
    ev["jump_share"] = float(np.sum(np.abs(d[big])) / max(np.sum(np.abs(d)), EPS))
    jr = runs(big)
    jump_pos = a_s + jr[:, 0] + 1
    jump_size = np.array([abs(np.sum(d[a:b + 1])) for a, b in jr])

    ev["ratio"] = 0.0
    for w in p["hf_win"]:
        res_f = f - movmedian(f, w)
        res_r = ref - movmedian(ref, w)
        sf = np.std(res_f, ddof=1) if L > 1 else 0.0
        sr = np.std(res_r, ddof=1) if len(ref) > 1 else 0.0
        ev["ratio"] = max(ev["ratio"], sf / max(sr, floor_s))

    cand, mag = [], []
    if np.max(f) - np.min(f) < 1e-6:
        if ev["shift"] > thr or np.max(ref) - np.min(ref) >= 1e-6:
            ev["cls"] = "Data_Loss" if abs(np.mean(f)) < 1e-3 else "Stuck"
            ev["branch"] = "constant signal"
        else:
            ev["branch"] = "constant, equal to the reference"
    elif (len(rr) and ev["max_run"] <= p["spike_run_max"] and ev["exc_frac"] <= p["spike_frac_max"]
          and len(rr) * p["window"] / max(L, p["window"]) <= p["spike_runs_max"]
          and ev["restored"] and quiet(peak)):
        ev["cls"], ev["branch"] = "Spikes", "short excursions, level restored"
        lim = max(p["spike_keep"] * peak, float(np.max(dev_ref)))
        rr = np.array([r for r in rr if np.max(np.abs(x[r[0]:r[1] + 1] - mu)) >= lim]).reshape(-1, 2)
    elif ev["shift"] > thr and ev["flat_frac"] >= p["flat_frac_min"] and quiet(ev["shift"]):
        ev["cls"], ev["branch"] = "Bias", "sustained level shift"
        pad = min(L, p["spike_run_max"])
        i0 = max(0, a_s - pad)
        i1 = min(n - 1, a_e + pad)
        off = np.abs(movmedian(x[i0:i1 + 1], 5) - mu) > ev["shift"] / 2
        idx = np.flatnonzero(off)
        if len(idx) and idx[0] > 0:
            cand.append(i0 + idx[0])
        if ev["restored"] and len(idx) and idx[-1] < len(off) - 1:
            cand.append(i0 + idx[-1] + 1)
        mag = [ev["shift"]] * len(cand)
    elif (ev["jump"] > thr and ev["r2_step"] >= p["drift_r2_min"] and sse_step < sse_lin
          and abs(lvl_after - lvl2) < abs(lvl_after - lvl1) and quiet(ev["jump"])):
        ev["cls"], ev["branch"] = "Bias", "level step inside the event"
        cand, mag = [a_s + c_step], [ev["jump"]]
    elif (L >= p["drift_len_min"] and ev["r2"] >= p["drift_r2_min"] and ev["trend"] > thr
          and sse_lin <= sse_step and quiet(ev["trend"])):
        if ev["jump_share"] >= p["jump_share_min"] and not ev["restored"]:
            ev["cls"], ev["branch"] = "Bias", "staircase of level steps"
            cand, mag = list(jump_pos), list(jump_size)
        else:
            ev["cls"], ev["branch"] = "Drifting", "linear trend"
    elif ev["ratio"] > p["erratic_ratio"] and quiet(peak):
        ev["cls"], ev["branch"] = "Erratic_Behavior", "variance increase"
    else:
        ev["branch"] = "no test passed"

    m = p["step_margin"]
    steps = [q for q, g in zip(cand, mag)
             if q - m >= 0 and q + m <= n
             and abs(np.median(x[q:q + m]) - np.median(x[q - m:q])) >= p["step_sharp"] * g]
    ev["n_runs"], ev["n_steps"] = len(rr), len(steps)
    return ev


def _overlaps(s, e, ranges, self_idx):
    """True when an interval overlaps another range of the list."""
    if e < s:
        return False
    return any(j != self_idx and max(s, r[0]) <= min(e, r[1]) for j, r in enumerate(ranges))


def classify_original(x, ranges, a, thr_ratio=ERRATIC_VAR_RATIO_THRESHOLD):
    """Fault class of ranges[a] by the original pipeline rule."""
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    a_s, a_e = int(ranges[a][0]), int(ranges[a][1])
    fault = x[a_s:a_e + 1]
    ln = a_e - a_s + 1
    # 1-based bounds of the MATLAB code, kept to reproduce its edge cases.
    s1, e1 = a_s + 1, a_e + 1
    nom_start, nom_end = max(1, s1 - ln), max(1, s1 - 1)
    if nom_end > nom_start and not _overlaps(nom_start - 1, nom_end - 1, ranges, a):
        nom = x[nom_start - 1:nom_end]
    else:
        ps, pe = e1 + 1, min(n, e1 + ln)
        if pe > ps and not _overlaps(ps - 1, pe - 1, ranges, a):
            nom = x[ps - 1:pe]
        else:
            nom = fault
    if len(nom) < 10:
        nom = fault
    mu_nom, sd_nom = np.mean(nom), np.std(nom, ddof=1) if len(nom) > 1 else 0.0
    mu_f, sd_f = np.mean(fault), np.std(fault, ddof=1) if len(fault) > 1 else 0.0
    shift = abs(mu_f - mu_nom)
    ratio = sd_f / max(sd_nom, 1e-6)
    post_len = min(50, n - e1)
    mu_post = np.mean(x[e1:e1 + post_len]) if post_len > 10 else fault[-1]
    persistent = abs(mu_post - mu_nom) > 3 * max(sd_nom, 1e-3)
    if sd_f < 1e-6 and abs(mu_f) < 1e-3:
        return "Data_Loss"
    if sd_f < 1e-6:
        return "Stuck"
    if len(fault) < 150 and np.max(np.abs(fault - mu_nom)) > 3 * max(sd_nom, 1e-3) and not persistent:
        return "Spikes"
    if persistent:
        return "Bias"
    if shift > 2 * max(sd_nom, 1e-3) and ratio < 2:
        return "Bias"
    if ratio > thr_ratio:
        return "Erratic_Behavior"
    t = np.arange(1, len(fault) + 1, dtype=float)
    drift_rate = abs(np.polyfit(t, fault, 1)[0]) if len(fault) > 1 else 0.0
    if drift_rate > 0.01 * max(sd_nom, 1e-3):
        return "Drifting"
    if len(fault) < 150:
        return "Spikes"
    if ratio > thr_ratio:
        return "Erratic_Behavior"
    return "Bias"
