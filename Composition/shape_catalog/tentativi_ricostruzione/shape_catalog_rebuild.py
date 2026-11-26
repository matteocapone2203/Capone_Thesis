"""
Catalog of classical fault shapes fitted to every real labeled event, and a
sufficiency test per fault type.

For each window of the event-anchored pool the labeled interval is compared
with a linear baseline fitted on the surrounding context. Five classical mean
shapes (none, step, ramp, impulse, stuck value) are fitted to the interval,
each with the context noise level or with a free noise factor, and the model
with the lowest BIC is kept. The interval is then rebuilt from the baseline,
the fitted shape and context noise, and a random forest is asked to separate
the real interval from the rebuilt one. The same procedure applied to
pseudo-intervals of nominal windows gives the floor of that test.

Inputs are read only; outputs are written to results\\ and figures\\.
Run: python shape_catalog.py
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
POOL_DIR = os.path.join(BS, "relabel", "cache_anchored")
IV_PATH = os.path.join(BS, "anchored_eval", "cache", "intervals.npy")
OUT = os.path.join(HERE, "results_v3")
FIG = os.path.join(HERE, "figures")

L = 10000
MIN_CTX = 20
BLOCK = 20
N_CONTROL_REP = 3
N_BOOT = 200
N_JOBS = 4
MARGIN = 0.05
SEED = 0
TYPES = [("NASA", "Bias"), ("NASA", "Drifting"), ("NASA", "Erratic_Behavior"), ("NASA", "Spikes"),
         ("ESA", "Anomalies"), ("ESA", "Rare_Events"), ("ESA", "Comm_Gaps")]
SHAPES = ["none", "step", "ramp", "impulse", "stuck"]


# ---------------------------------------------------------------- data access
def load():
    """Event pool, metadata and interval indices of the labeled events."""
    pool = np.load(os.path.join(POOL_DIR, "pool.npy"), mmap_mode="r")
    meta = pd.read_csv(os.path.join(POOL_DIR, "pool_meta.csv"))
    iv = np.load(IV_PATH)
    assert len(meta) == len(pool) == len(iv)
    nom = {}
    for src in ("NASA", "ESA"):
        x = np.load(os.path.join(POOL_DIR, f"nominal_{src}.npy"), mmap_mode="r")
        m = pd.read_csv(os.path.join(POOL_DIR, f"nominal_{src}.csv"))
        if src == "ESA":
            m["mission"] = m["path"].str.extract(r"relabel_(M\d)", expand=False)
        else:
            m["mission"] = ""
        nom[src] = (x, m)
    return pool, meta, iv, nom


def native_window(pool, meta, iv, i):
    """Window of row i at native resolution with its inclusive labeled interval."""
    w = np.asarray(pool[i], dtype=np.float64)
    if meta.at[i, "source"] == "NASA":
        n = int(meta.at[i, "native_len"])
        idx = np.round(np.arange(n) * (L - 1) / (n - 1)).astype(int)
        w = w[idx]
        a = int(round(iv[i, 0] * (n - 1) / (L - 1)))
        b = int(round(iv[i, 1] * (n - 1) / (L - 1)))
    else:
        a, b = int(iv[i, 0]), int(iv[i, 1])
    return w, a, b


# ---------------------------------------------------------------- shape fit
def context_index(n, a, b):
    """Indices of the context before and after an event, at least the minimum context long."""
    m = b - a + 1
    c = max(m, MIN_CTX)
    before = np.arange(max(0, a - c), a)
    after = np.arange(b + 1, min(n, b + 1 + c))
    return before, after


def baseline(w, before, after, a, b):
    """Linear baseline over the interval from the context, constant when only one side exists."""
    t = np.r_[before, after]
    if len(before) >= 2 and len(after) >= 2:
        p = np.polyfit(t, w[t], 1)
        f = np.poly1d(p)
    else:
        mu = w[t].mean()
        f = lambda x: np.full(np.shape(x), mu, dtype=float)  # noqa: E731
    return f(np.arange(a, b + 1)), w[t] - f(t)


def loglik(sse, s2, m):
    """Gaussian log likelihood of a residual sum of squares with variance s2 over m samples."""
    return -0.5 * m * np.log(2 * np.pi * s2) - sse / (2 * s2)


def fit_shapes(w, a, b):
    """Fit the classical shapes to the interval; return the BIC-best model, or None without context."""
    n = len(w)
    before, after = context_index(n, a, b)
    if len(before) + len(after) < 3:
        return None
    base, ctx_res = baseline(w, before, after, a, b)
    y = w[a:b + 1]
    r = y - base
    m = len(r)
    eps = 1e-4 * max(float(np.ptp(w)), 1e-8)
    sd_ctx = float(np.std(ctx_res))
    s0 = max(sd_ctx, eps)
    lm = np.log(m)
    cands = []

    def add(shape, free, mean, k, extra):
        """Fit one shape and append its likelihood and parameter count."""
        sse = float(np.sum((r - mean) ** 2))
        s2 = max(sse / m, eps ** 2) if free else s0 ** 2
        bic = -2 * loglik(sse, s2, m) + (k + int(free)) * lm
        cands.append(dict(shape=shape, free=free, mean=mean, sigma=np.sqrt(s2), bic=bic, sse=sse, **extra))

    zero = np.zeros(m)
    for free in (False, True):
        add("none", free, zero, 0, {})
        d = r.mean()
        add("step", free, np.full(m, d), 1, dict(delta=d))
        u = np.arange(1, m + 1) / m
        d = float(r @ u / (u @ u))
        add("ramp", free, d * u, 1, dict(delta=d))
    # Impulse: the K largest squared residuals keep their own value, K chosen by BIC.
    kmax = max(1, min(m // 4, 200))
    order = np.argsort(-r ** 2)
    sse_k = np.sum(r ** 2) - np.cumsum(r[order] ** 2)[:kmax]
    ks = np.arange(1, kmax + 1)
    for free in (False, True):
        s2 = np.maximum(sse_k / m, eps ** 2) if free else np.full(kmax, s0 ** 2)
        bic = -2 * loglik(sse_k, s2, m) + (2 * ks + int(free)) * lm
        j = int(np.argmin(bic))
        mean = np.zeros(m)
        mean[order[:j + 1]] = r[order[:j + 1]]
        add("impulse", free, mean, 2 * (j + 1), dict(K=j + 1, delta=float(np.median(np.abs(r[order[:j + 1]]))) ))
    # Stuck value: the signal itself is constant with its own small noise.
    c = float(y.mean())
    sse = float(np.sum((y - c) ** 2))
    s2 = max(sse / m, eps ** 2)
    cands.append(dict(shape="stuck", free=True, mean=c - base, sigma=np.sqrt(s2),
                      bic=-2 * loglik(sse, s2, m) + 2 * lm, sse=sse, c=c))
    best = min(cands, key=lambda d: d["bic"])
    none_fixed = cands[0]
    sse0 = float(np.sum(r ** 2))
    best_mean_sse = float(np.sum((r - best["mean"]) ** 2))
    best["explained"] = float(np.clip(1 - best_mean_sse / sse0, 0, 1)) if sse0 > 0 else 0.0
    best["g"] = best["sigma"] / s0
    best["bic_gain_vs_none"] = none_fixed["bic"] - best["bic"]
    return dict(best=best, base=base, ctx_res=ctx_res, sd_ctx=sd_ctx, s0=s0, eps=eps,
                before=before, after=after, m=m)


def category(best):
    """Readable category of the best fitted shape."""
    s, free = best["shape"], best["free"]
    if s == "stuck":
        return "stuck value"
    if s == "none":
        return "variance change" if free else "no visible change"
    return s + (" + variance" if free else "")


# ---------------------------------------------------------------- rebuild
def testable(fit):
    """The rebuild needs at least as many context points as the interval."""
    return len(fit["before"]) + len(fit["after"]) >= fit["m"]


def context_block(w, fit, rng):
    """Contiguous block of context residual of the interval length: from one side when long enough,
    otherwise from the two sides joined."""
    m = fit["m"]
    ctx = np.r_[fit["before"], fit["after"]]
    sides = [s for s in (fit["before"], fit["after"]) if len(s) >= m]
    if sides:
        side = sides[rng.integers(len(sides))]
        s0 = rng.integers(0, len(side) - m + 1)
        pos = np.searchsorted(ctx, side[s0:s0 + m])
    else:
        s0 = rng.integers(0, len(ctx) - m + 1)
        pos = np.arange(s0, s0 + m)
    # Residual against the same linear baseline used for the interval.
    full = fit["ctx_res"]
    res = full[pos]
    # Natural increments just before and just after the block, when the neighbors are contiguous in time.
    p0, p1 = pos[0], pos[-1]
    d_in = full[p0] - full[p0 - 1] if p0 > 0 and ctx[p0 - 1] == ctx[p0] - 1 else 0.0
    d_out = full[p1 + 1] - full[p1] if p1 + 1 < len(ctx) and ctx[p1 + 1] == ctx[p1] + 1 else 0.0
    return res - res.mean(), w[ctx[pos]], d_in, d_out


def hold(seg, raw):
    """Sample-and-hold structure of the context block: the rebuilt value is held wherever the raw block is flat."""
    out = seg.copy()
    flat = np.r_[False, np.diff(raw) == 0]
    for k in np.where(flat)[0]:
        out[k] = out[k - 1]
    return out


def snap(seg, w, fit):
    """Values of a quantized context are kept on the same grid: a context with few distinct levels
    gives its smallest level spacing, and the rebuilt values are rounded to that grid."""
    ctx = w[np.r_[fit["before"], fit["after"]]]
    lev = np.unique(ctx)
    if len(lev) < 2 or len(lev) > 0.2 * len(ctx):
        return seg
    q = float(np.min(np.diff(lev)))
    if q <= fit["eps"]:
        return seg
    ref = lev[0]
    return ref + np.round((seg - ref) / q) * q


def rebuild(w, a, b, fit, rng, removed=False):
    """Interval replaced by baseline + fitted shape + a contiguous block of context residual."""
    noise, raw, d_in, d_out = context_block(w, fit, rng)
    best = fit["best"]
    imp = None
    if removed:
        mean, sigma = np.zeros(fit["m"]), fit["s0"]
    elif best["shape"] == "impulse":
        mean, sigma, imp = np.zeros(fit["m"]), best["sigma"], np.nonzero(best["mean"])[0]
    else:
        mean, sigma = best["mean"], best["sigma"]
    if sigma <= 1.01 * fit["eps"]:
        # A noise level at the numerical floor means a flat interval.
        sigma = 0.0
    scale = sigma / max(fit["sd_ctx"], fit["eps"])
    bg = fit["base"] + scale * noise
    # The background under the event is bridged to the context, as it is when a shape is injected on a
    # continuous nominal signal: its first and last values follow the neighbors with natural increments.
    m, n = fit["m"], len(w)
    o_in = w[a - 1] + scale * d_in - bg[0] if a > 0 else None
    o_out = w[b + 1] - scale * d_out - bg[-1] if b + 1 < n else None
    u = np.linspace(0, 1, m)
    if o_in is not None and o_out is not None:
        bg = bg + o_in * (1 - u) + o_out * u
    elif o_in is not None:
        bg = bg + o_in
    elif o_out is not None:
        bg = bg + o_out
    seg = bg + mean
    if np.mean(np.diff(raw) == 0) > 0.3:
        seg = hold(seg, raw)
    seg = snap(seg, w, fit)
    if imp is not None:
        seg[imp] = fit["base"][imp] + best["mean"][imp]
    out = w.copy()
    out[a:b + 1] = seg
    return out


# ---------------------------------------------------------------- features
def acf(x, lag):
    """Autocorrelation at one lag, zero when the series is too short."""
    if lag >= len(x) - 1:
        return 0.0
    x0, x1 = x[:-lag], x[lag:]
    s = x0.std() * x1.std()
    return float(np.mean((x0 - x0.mean()) * (x1 - x1.mean())) / s) if s > 0 else 0.0


def features(w, a, b, before, after, eps):
    """Features of the event part compared with its context."""
    seg = w[a:b + 1]
    ctx = w[np.r_[before, after]]
    mu = ctx.mean()
    sd = max(ctx.std(), eps)
    z = (seg - mu) / sd
    dctx = np.r_[np.diff(w[before]) if len(before) > 1 else [], np.diff(w[after]) if len(after) > 1 else []]
    dsd = max(float(np.std(dctx)) if len(dctx) else 0.0, eps)
    m = len(seg)
    ds = np.diff(seg) if m > 1 else np.zeros(1)
    zc = z - z.mean()
    flat_seg = zc.std() < 1e-3
    if flat_seg:
        # Variations below a thousandth of the context spread are treated as a flat interval.
        zc = np.zeros(m)
        ds = np.zeros(max(m - 1, 1))
    if m >= 4 and not flat_seg:
        p = np.abs(np.fft.rfft(zc))[1:] ** 2
        p = p / p.sum() if p.sum() > 0 else np.full(len(p), 1 / len(p))
        ent = float(-np.sum(p * np.log(p + 1e-300)) / np.log(len(p))) if len(p) > 1 else 0.0
        sz = zc.std()
        if sz > 1e-9:
            u = zc / sz
            sk, ku = float(np.mean(u ** 3)), float(np.mean(u ** 4) - 3)
        else:
            sk, ku = 0.0, 0.0
    else:
        ent, sk, ku = 0.0, 0.0, 0.0
    tau = np.linspace(0, 1, m)
    if m >= 3 and not flat_seg:
        pf = np.polyfit(tau, z, 1)
        res = z - np.polyval(pf, tau)
        sst = float(np.sum(zc ** 2))
        slope, r2 = float(pf[0]), (1 - float(np.sum(res ** 2)) / sst if sst > 0 else 0.0)
    else:
        slope, r2 = 0.0, 0.0
    j0 = (seg[0] - w[a - 1]) / dsd if a > 0 else 0.0
    j1 = (w[b + 1] - seg[-1]) / dsd if b + 1 < len(w) else 0.0
    return [float(z.mean()), np.log(max(z.std(), 1e-6)), sk, ku,
            acf(zc, 1), acf(zc, 5), acf(zc, 25), ent,
            np.log(max(float(np.max(np.abs(ds))) / dsd, 1e-6)), float(np.mean(np.abs(ds) <= 1e-6 * dsd)),
            np.log(max(float(np.ptp(z)), 1e-6)), slope, r2, float(j0), float(j1)]


FEATURES = ["mean_z", "log_std", "skew", "kurtosis", "acf1", "acf5", "acf25", "spectral_entropy",
            "log_max_diff", "flat_diff_share", "log_range", "slope", "r2", "jump_in", "jump_out"]


# ---------------------------------------------------------------- classifier
def oof_auc(Xr, Xf, groups, seed):
    """Out-of-fold AUC of real (1) against rebuilt (0), pairs kept in the same fold, with a group bootstrap."""
    X = np.vstack([Xr, Xf])
    y = np.r_[np.ones(len(Xr)), np.zeros(len(Xf))]
    g = np.r_[groups, groups]
    ug = np.unique(g)
    if len(ug) < 3:
        return np.nan, (np.nan, np.nan), None
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(5, len(ug))).split(X, y, g):
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=N_JOBS, random_state=seed)
        rf.fit(X[tr], y[tr])
        p[te] = rf.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y, p)
    rng = np.random.default_rng(seed)
    rows = {k: np.where(g == k)[0] for k in ug}
    boots = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rows[k] for k in rng.choice(ug, len(ug), replace=True)])
        if len(np.unique(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(auc), (float(lo), float(hi)), p


# ---------------------------------------------------------------- main
def main():
    """Fit the shape catalog, rebuild the events and write the tables."""
    t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    pool, meta, iv, nom = load()
    rng = np.random.default_rng(SEED)
    keep = ~meta["mixed"].astype(bool).to_numpy()

    rows, XR, XC, XN = [], [], [], []
    for i in np.where(keep)[0]:
        src, cls = meta.at[i, "source"], meta.at[i, "cls"]
        w, a, b = native_window(pool, meta, iv, i)
        fit = fit_shapes(w, a, b)
        if fit is None:
            continue
        best = fit["best"]
        ok = testable(fit)
        f_real = features(w, a, b, fit["before"], fit["after"], fit["eps"])
        if ok:
            f_cls = features(rebuild(w, a, b, fit, rng), a, b, fit["before"], fit["after"], fit["eps"])
            f_none = features(rebuild(w, a, b, fit, rng, removed=True), a, b, fit["before"], fit["after"], fit["eps"])
        else:
            f_cls = f_none = [np.nan] * len(FEATURES)
        grp = f"{meta.at[i, 'mission']}|{meta.at[i, 'event']}" if src == "ESA" else f"{meta.at[i, 'channel']}"
        rows.append(dict(row=i, source=src, cls=cls, mission=meta.at[i, "mission"], channel=meta.at[i, "channel"],
                         event=meta.at[i, "event"], part=meta.at[i, "part"], group=grp, a=a, b=b, m=fit["m"],
                         testable=ok,
                         sigma0=fit["s0"], shape=best["shape"], free_variance=best["free"],
                         category=category(best), delta=best.get("delta", np.nan),
                         delta_over_sigma0=best.get("delta", np.nan) / fit["s0"],
                         g=best["g"], K=best.get("K", np.nan), stuck_value=best.get("c", np.nan),
                         explained=best["explained"], bic_gain_vs_none=best["bic_gain_vs_none"]))
        XR.append(f_real)
        XC.append(f_cls)
        XN.append(f_none)
    fits = pd.DataFrame(rows)
    XR, XC, XN = np.array(XR), np.array(XC), np.array(XN)
    fits.to_csv(os.path.join(OUT, "shape_fits.csv"), index=False, encoding="utf-8")
    print(f"fitted {len(fits)} windows in {time.time() - t_start:.0f} s", flush=True)

    summ, share_rows, mission_rows = [], [], []
    for src, cls in TYPES:
        all_t = fits[(fits.source == src) & (fits.cls == cls)]
        sel = np.where((fits.source == src) & (fits.cls == cls) & fits.testable)[0]
        sub = fits.iloc[sel]
        groups = sub["group"].to_numpy()
        auc_c, ci_c, p_c = oof_auc(XR[sel], XC[sel], groups, SEED)
        auc_n, ci_n, _ = oof_auc(XR[sel], XN[sel], groups, SEED)
        # Floor: the same fit and rebuild on pseudo-intervals of nominal windows.
        xn, mn = nom[src]
        floors = []
        for rep in range(N_CONTROL_REP):
            r2 = np.random.default_rng(SEED + 100 + rep)
            fr, ff, fg = [], [], []
            for j in sel:
                ev = fits.iloc[j]
                cand = np.where((mn["channel"] == ev["channel"]) & (mn["mission"] == (ev["mission"] if src == "ESA" else "")))[0]
                if len(cand) == 0:
                    cand = np.arange(len(mn))
                k = int(r2.choice(cand))
                wn = np.asarray(xn[k], dtype=np.float64)
                a, b = int(ev["a"]), int(ev["b"])
                if b >= len(wn):
                    continue
                fit = fit_shapes(wn, a, b)
                if fit is None or not testable(fit):
                    continue
                fr.append(features(wn, a, b, fit["before"], fit["after"], fit["eps"]))
                ff.append(features(rebuild(wn, a, b, fit, r2), a, b, fit["before"], fit["after"], fit["eps"]))
                fg.append(k)
            auc_f, _, _ = oof_auc(np.array(fr), np.array(ff), np.array(fg), SEED + rep)
            floors.append(auc_f)
        floor = float(np.nanmean(floors))
        n_groups = len(np.unique(groups))
        gap = auc_c - floor
        if n_groups < 5:
            decision = "too few events to decide"
        elif gap <= MARGIN:
            decision = "classical shape sufficient"
        else:
            decision = "skeleton plus learned residual"
        summ.append(dict(source=src, cls=cls, windows_fitted=len(all_t), windows=len(sel), groups=n_groups,
                         auc_floor=floor, auc_floor_reps=";".join(f"{v:.3f}" for v in floors),
                         auc_classical=auc_c, ci_classical_lo=ci_c[0], ci_classical_hi=ci_c[1],
                         auc_event_removed=auc_n, ci_removed_lo=ci_n[0], ci_removed_hi=ci_n[1],
                         gap_classical_minus_floor=gap,
                         median_explained=float(sub["explained"].median()),
                         median_len=float(sub["m"].median()), decision=decision))
        for cat, n in all_t["category"].value_counts().items():
            share_rows.append(dict(source=src, cls=cls, category=cat, windows=int(n), share=n / len(all_t)))
        if src == "ESA" and p_c is not None:
            y = np.r_[np.ones(len(sel)), np.zeros(len(sel))]
            mis = np.r_[sub["mission"].to_numpy(), sub["mission"].to_numpy()]
            for mi in sorted(np.unique(mis)):
                k = mis == mi
                if k.sum() >= 20:
                    mission_rows.append(dict(cls=cls, mission=mi, windows=int(k.sum() // 2),
                                             auc_classical=roc_auc_score(y[k], p_c[k])))
        print(f"{src} {cls}: n={len(sel)} floor={floor:.3f} classical={auc_c:.3f} removed={auc_n:.3f} -> {decision}",
              flush=True)

    summary = pd.DataFrame(summ)
    summary.to_csv(os.path.join(OUT, "sufficiency.csv"), index=False, encoding="utf-8")
    pd.DataFrame(share_rows).to_csv(os.path.join(OUT, "shape_share.csv"), index=False, encoding="utf-8")
    pd.DataFrame(mission_rows).to_csv(os.path.join(OUT, "sufficiency_by_mission.csv"), index=False, encoding="utf-8")
    par = (fits.groupby(["source", "cls", "category"])
           .agg(windows=("row", "size"), median_len=("m", "median"),
                median_abs_delta_over_sigma0=("delta_over_sigma0", lambda s: float(np.nanmedian(np.abs(s))) if s.notna().any() else np.nan),
                median_g=("g", "median"), median_K=("K", "median"), median_explained=("explained", "median"))
           .reset_index())
    par.to_csv(os.path.join(OUT, "parameter_summary.csv"), index=False, encoding="utf-8")

    # Feature importance of the classical rebuild test on all types together, for the discussion.
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=N_JOBS, random_state=SEED)
    ok = fits["testable"].to_numpy()
    rf.fit(np.vstack([XR[ok], XC[ok]]), np.r_[np.ones(ok.sum()), np.zeros(ok.sum())])
    pd.DataFrame(dict(feature=FEATURES, importance=rf.feature_importances_)).sort_values(
        "importance", ascending=False).to_csv(os.path.join(OUT, "feature_importance.csv"), index=False, encoding="utf-8")

    plot(summary, pd.DataFrame(share_rows))
    print(f"done in {time.time() - t_start:.0f} s", flush=True)


def plot(summary, share):
    """Figures of the shape categories and of the rebuild test."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"Bias": "NASA Bias", "Drifting": "NASA Drifting", "Erratic_Behavior": "NASA Erratic Behavior",
             "Spikes": "NASA Spikes", "Anomalies": "ESA Anomalies", "Rare_Events": "ESA Rare Events",
             "Comm_Gaps": "ESA Comm Gaps"}
    labels = [names[c] for c in summary["cls"]]
    yy = np.arange(len(summary))[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
    a0 = ax[0]
    a0.scatter(summary["auc_floor"], yy, marker="|", s=220, color="#555555", label="Nominal control (floor)", zorder=3)
    a0.errorbar(summary["auc_classical"], yy + 0.12,
                xerr=[summary["auc_classical"] - summary["ci_classical_lo"], summary["ci_classical_hi"] - summary["auc_classical"]],
                fmt="o", ms=7, color="#0072B2", capsize=0, lw=2, label="Fitted classical shape")
    a0.errorbar(summary["auc_event_removed"], yy - 0.12,
                xerr=[summary["auc_event_removed"] - summary["ci_removed_lo"], summary["ci_removed_hi"] - summary["auc_event_removed"]],
                fmt="s", ms=7, color="#D55E00", capsize=0, lw=2, label="Event removed")
    a0.axvline(0.5, color="#BBBBBB", lw=1, zorder=0)
    a0.set_yticks(yy)
    a0.set_yticklabels(labels)
    a0.set_xlim(0.3, 1.0)
    a0.set_xlabel("AUC, real interval against rebuilt interval")
    a0.legend(loc="lower right", fontsize=8, frameon=False)
    a0.spines[["top", "right"]].set_visible(False)
    a0.set_title("Can a classifier tell the real event from the rebuild?", fontsize=10)

    cats = ["no visible change", "variance change", "step", "step + variance", "ramp", "ramp + variance",
            "impulse", "impulse + variance", "stuck value"]
    colors = ["#DDDDDD", "#999999", "#0072B2", "#56B4E9", "#009E73", "#8FD3B6", "#D55E00", "#F0A877", "#CC79A7"]
    a1 = ax[1]
    left = np.zeros(len(summary))
    for cat, col in zip(cats, colors):
        v = np.array([share[(share.cls == c) & (share.category == cat)]["share"].sum() for c in summary["cls"]])
        a1.barh(yy, v, left=left, color=col, edgecolor="white", linewidth=1, label=cat, height=0.7)
        left += v
    a1.set_yticks(yy)
    a1.set_yticklabels([])
    a1.set_xlim(0, 1)
    a1.set_xlabel("Share of windows by best classical shape (BIC)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8, frameon=False)
    a1.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_shape_catalog_v3.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
