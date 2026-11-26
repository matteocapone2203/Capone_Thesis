"""
Catalog of classical fault shapes fitted to every real labeled event, and a
sufficiency test per fault type.

For each window of the event-anchored pool the labeled interval is compared
with a linear baseline fitted on the surrounding context. Five classical mean
shapes (none, step, ramp, impulse, stuck value) are fitted to the interval,
each with the context noise level or with a free noise factor, and the model
with the lowest BIC is kept.

Sufficiency test: the residual of the interval after removing the fitted
shape is compared with a block of context residual of the same length, after
removing the same shape family from that block. Both are real data, so no
synthetic texture enters the test. A random forest on scale-free descriptors
tries to separate the two; pairs from one window stay in the same fold. The
same test on pseudo-intervals of nominal windows gives the floor, and the
test without removing any shape gives the ceiling (how visible the event is).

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
OUT = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")

L = 10000
MIN_CTX = 20
N_CONTROL_REP = 3
N_BOOT = 200
N_JOBS = 4
MARGIN = 0.05
MIN_GROUPS = 5
SEED = 0
TYPES = [("NASA", "Bias"), ("NASA", "Drifting"), ("NASA", "Erratic_Behavior"), ("NASA", "Spikes"),
         ("ESA", "Anomalies"), ("ESA", "Rare_Events"), ("ESA", "Comm_Gaps")]
FEATURES = ["mean", "log_std", "skew", "kurtosis", "acf1", "acf5", "acf25", "spectral_entropy",
            "log_max_diff", "flat_diff_share", "log_range", "slope", "r2"]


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
        m["mission"] = m["path"].str.extract(r"relabel_(M\d)", expand=False) if src == "ESA" else ""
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
    c = max(b - a + 1, MIN_CTX)
    return np.arange(max(0, a - c), a), np.arange(b + 1, min(n, b + 1 + c))


def baseline(w, before, after, a, b):
    """Linear baseline over the interval from the context, constant when only one side exists."""
    t = np.r_[before, after]
    if len(before) >= 2 and len(after) >= 2:
        f = np.poly1d(np.polyfit(t, w[t], 1))
        return f(np.arange(a, b + 1)), w[t] - f(t)
    mu = w[t].mean()
    return np.full(b - a + 1, mu), w[t] - mu


def loglik(sse, s2, m):
    """Gaussian log likelihood of a residual sum of squares with variance s2 over m samples."""
    return -0.5 * m * np.log(2 * np.pi * s2) - sse / (2 * s2)


def fit_family(r, s0, eps, shape=None, K=None, free=None):
    """BIC fit of the classical shapes to a residual r. With shape, K and free given, only that model is fitted."""
    m = len(r)
    lm = np.log(m)
    cands = []

    def add(name, fr, mean, k, extra):
        """Fit one shape and append its likelihood and parameter count."""
        sse = float(np.sum((r - mean) ** 2))
        s2 = max(sse / m, eps ** 2) if fr else s0 ** 2
        cands.append(dict(shape=name, free=fr, mean=mean, sigma=np.sqrt(s2),
                          bic=-2 * loglik(sse, s2, m) + (k + int(fr)) * lm, **extra))

    frees = (False, True) if free is None else (free,)
    for fr in frees:
        if shape in (None, "none"):
            add("none", fr, np.zeros(m), 0, {})
        if shape in (None, "step"):
            d = float(r.mean())
            add("step", fr, np.full(m, d), 1, dict(delta=d))
        if shape in (None, "ramp"):
            u = np.arange(1, m + 1) / m
            d = float(r @ u / (u @ u))
            add("ramp", fr, d * u, 1, dict(delta=d))
        if shape in (None, "impulse"):
            # The K largest squared residuals keep their own value; K chosen by BIC unless given.
            kmax = max(1, min(m // 4, 200))
            order = np.argsort(-r ** 2)
            if K is None:
                sse_k = np.sum(r ** 2) - np.cumsum(r[order] ** 2)[:kmax]
                ks = np.arange(1, kmax + 1)
                s2 = np.maximum(sse_k / m, eps ** 2) if fr else np.full(kmax, s0 ** 2)
                kk = int(np.argmin(-2 * loglik(sse_k, s2, m) + (2 * ks + int(fr)) * lm)) + 1
            else:
                kk = int(min(K, m - 1))
            mean = np.zeros(m)
            mean[order[:kk]] = r[order[:kk]]
            add("impulse", fr, mean, 2 * kk, dict(K=kk, delta=float(np.median(np.abs(r[order[:kk]])))))
    if shape in (None, "stuck"):
        # Stuck value: constant level with its own noise (the residual is taken against the baseline).
        c = float(r.mean())
        sse = float(np.sum((r - c) ** 2))
        s2 = max(sse / m, eps ** 2)
        cands.append(dict(shape="stuck", free=True, mean=np.full(m, c), sigma=np.sqrt(s2),
                          bic=-2 * loglik(sse, s2, m) + 2 * lm, delta=c))
    return min(cands, key=lambda d: d["bic"]), cands


def fit_window(w, a, b):
    """Fit every classical shape to one event and keep the best one."""
    before, after = context_index(len(w), a, b)
    if len(before) + len(after) < 3:
        return None
    base, ctx_res = baseline(w, before, after, a, b)
    r = w[a:b + 1] - base
    eps = 1e-4 * max(float(np.ptp(w)), 1e-8)
    sd_ctx = float(np.std(ctx_res))
    s0 = max(sd_ctx, eps)
    best, cands = fit_family(r, s0, eps)
    sse0 = float(np.sum(r ** 2))
    best["explained"] = float(np.clip(1 - np.sum((r - best["mean"]) ** 2) / sse0, 0, 1)) if sse0 > 0 else 0.0
    best["g"] = best["sigma"] / s0
    best["bic_gain_vs_none"] = cands[0]["bic"] - best["bic"]
    return dict(best=best, r=r, base=base, ctx_res=ctx_res, s0=s0, eps=eps,
                before=before, after=after, m=b - a + 1)


def category(best):
    """Readable category of the best fitted shape."""
    s, free = best["shape"], best["free"]
    if s == "stuck":
        return "stuck value"
    if s == "none":
        return "variance change" if free else "no visible change"
    return s + (" + variance" if free else "")


# ---------------------------------------------------------------- residual pairs
def testable(fit):
    """True when the context is long enough to test the residual."""
    return len(fit["before"]) + len(fit["after"]) >= fit["m"]


def context_block(fit, rng):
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
    return fit["ctx_res"][pos]


def standardized(e, model, s0, eps):
    """Residual in units of the noise level of the model: context level for a fixed variance, own level otherwise."""
    if model["free"]:
        s = np.sqrt(np.mean(e ** 2))
        return e / s if s > 1.01 * eps else np.zeros(len(e))
    return e / s0


def residual_pair(fit, rng, skeleton=True):
    """Interval residual and context-block residual after removing the same shape family."""
    best = fit["best"]
    r, eps, s0 = fit["r"], fit["eps"], fit["s0"]
    ref = context_block(fit, rng)
    if not skeleton:
        return r / s0, ref / s0
    if best["shape"] == "stuck" and best["sigma"] <= 1.01 * eps:
        # A constant interval is described exactly by a stuck value.
        return np.zeros(len(r)), np.zeros(len(r))
    keep = np.ones(len(r), bool)
    if best["shape"] == "impulse":
        keep[np.nonzero(best["mean"])[0]] = False
    e = (r - best["mean"])[keep]
    ref_model, _ = fit_family(ref, s0, eps, shape=best["shape"], K=best.get("K"), free=best["free"])
    keep_ref = np.ones(len(ref), bool)
    if best["shape"] == "impulse":
        keep_ref[np.nonzero(ref_model["mean"])[0]] = False
    e_ref = (ref - ref_model["mean"])[keep_ref]
    return standardized(e, best, s0, eps), standardized(e_ref, ref_model, s0, eps)


# ---------------------------------------------------------------- descriptors
def acf(x, lag):
    """Autocorrelation at one lag, zero when the series is too short."""
    if lag >= len(x) - 1:
        return 0.0
    x0, x1 = x[:-lag], x[lag:]
    s = x0.std() * x1.std()
    return float(np.mean((x0 - x0.mean()) * (x1 - x1.mean())) / s) if s > 0 else 0.0


def describe(x):
    """Scale-aware descriptors of a standardized residual; variations below 1e-3 count as flat."""
    m = len(x)
    sd = float(x.std()) if m > 1 else 0.0
    if m < 3 or sd < 1e-3:
        return [float(x.mean()) if m else 0.0, np.log(1e-3), 0, 0, 0, 0, 0, 0, np.log(1e-3), 1.0, np.log(1e-3), 0, 0]
    xc = x - x.mean()
    u = xc / sd
    p = np.abs(np.fft.rfft(xc))[1:] ** 2
    ent = float(-np.sum((p / p.sum()) * np.log(p / p.sum() + 1e-300)) / np.log(len(p))) if len(p) > 1 and p.sum() > 0 else 0.0
    d = np.diff(x)
    tau = np.linspace(0, 1, m)
    pf = np.polyfit(tau, x, 1)
    sst = float(np.sum(xc ** 2))
    r2 = 1 - float(np.sum((x - np.polyval(pf, tau)) ** 2)) / sst if sst > 0 else 0.0
    return [float(x.mean()), np.log(sd), float(np.mean(u ** 3)), float(np.mean(u ** 4) - 3),
            acf(xc, 1), acf(xc, 5), acf(xc, 25), ent,
            np.log(max(float(np.max(np.abs(d))), 1e-3)), float(np.mean(np.abs(d) <= 1e-6 * sd)),
            np.log(max(float(np.ptp(x)), 1e-3)), float(pf[0]), r2]


# ---------------------------------------------------------------- classifier
def oof_auc(Xa, Xb, groups, seed):
    """Out-of-fold AUC of interval (1) against context block (0), pairs in the same fold, with a group bootstrap."""
    X = np.vstack([Xa, Xb])
    y = np.r_[np.ones(len(Xa)), np.zeros(len(Xb))]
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
    """Fit the shape catalog on every event, run the residual test and write the tables."""
    t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    pool, meta, iv, nom = load()
    rng = np.random.default_rng(SEED)
    keep = ~meta["mixed"].astype(bool).to_numpy()

    rows, XA, XB, XN, XM = [], [], [], [], []
    nan = [np.nan] * len(FEATURES)
    for i in np.where(keep)[0]:
        src = meta.at[i, "source"]
        w, a, b = native_window(pool, meta, iv, i)
        fit = fit_window(w, a, b)
        if fit is None:
            continue
        best = fit["best"]
        ok = testable(fit)
        if ok:
            ea, eb = residual_pair(fit, rng)
            na, nb = residual_pair(fit, rng, skeleton=False)
            XA.append(describe(ea)); XB.append(describe(eb)); XN.append(describe(na)); XM.append(describe(nb))
        else:
            XA.append(nan); XB.append(nan); XN.append(nan); XM.append(nan)
        grp = f"{meta.at[i, 'mission']}|{meta.at[i, 'event']}" if src == "ESA" else f"{meta.at[i, 'channel']}"
        rows.append(dict(row=i, source=src, cls=meta.at[i, "cls"], mission=meta.at[i, "mission"],
                         channel=meta.at[i, "channel"], event=meta.at[i, "event"], part=meta.at[i, "part"],
                         group=grp, a=a, b=b, m=fit["m"], testable=ok, sigma0=fit["s0"],
                         shape=best["shape"], free_variance=best["free"], category=category(best),
                         delta=best.get("delta", np.nan), delta_over_sigma0=best.get("delta", np.nan) / fit["s0"],
                         g=best["g"], K=best.get("K", np.nan), explained=best["explained"],
                         bic_gain_vs_none=best["bic_gain_vs_none"]))
    fits = pd.DataFrame(rows)
    XA, XB, XN, XM = map(np.array, (XA, XB, XN, XM))
    fits.to_csv(os.path.join(OUT, "shape_fits.csv"), index=False, encoding="utf-8")
    print(f"fitted {len(fits)} windows ({int(fits.testable.sum())} testable) in {time.time() - t_start:.0f} s", flush=True)

    summ, share_rows, mission_rows = [], [], []
    for src, cls in TYPES:
        all_t = fits[(fits.source == src) & (fits.cls == cls)]
        sel = np.where((fits.source == src) & (fits.cls == cls) & fits.testable)[0]
        sub = fits.iloc[sel]
        groups = sub["group"].to_numpy()
        auc_s, ci_s, p_s = oof_auc(XA[sel], XB[sel], groups, SEED)
        auc_n, ci_n, _ = oof_auc(XN[sel], XM[sel], groups, SEED)
        # Floor: the same test on pseudo-intervals of nominal windows (same channel when available).
        xn, mn = nom[src]
        floors = []
        for rep in range(N_CONTROL_REP):
            r2 = np.random.default_rng(SEED + 100 + rep)
            fa, fb, fg = [], [], []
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
                fit = fit_window(wn, a, b)
                if fit is None or not testable(fit):
                    continue
                ea, eb = residual_pair(fit, r2)
                fa.append(describe(ea)); fb.append(describe(eb)); fg.append(k)
            floors.append(oof_auc(np.array(fa), np.array(fb), np.array(fg), SEED + rep)[0] if len(fa) else np.nan)
        floor = float(np.nanmean(floors)) if np.isfinite(floors).any() else np.nan
        n_groups = len(np.unique(groups))
        gap = auc_s - floor
        if n_groups < MIN_GROUPS or not np.isfinite(gap):
            decision = "too few events to decide"
        elif gap <= MARGIN:
            decision = "classical shape sufficient"
        else:
            decision = "skeleton plus learned residual"
        summ.append(dict(source=src, cls=cls, windows_fitted=len(all_t), windows_tested=len(sel), groups=n_groups,
                         auc_floor=floor, auc_floor_reps=";".join(f"{v:.3f}" for v in floors),
                         auc_after_shape=auc_s, ci_after_lo=ci_s[0], ci_after_hi=ci_s[1],
                         auc_no_shape=auc_n, ci_none_lo=ci_n[0], ci_none_hi=ci_n[1],
                         gap_after_shape_minus_floor=gap,
                         median_explained=float(all_t["explained"].median()),
                         median_len=float(all_t["m"].median()), decision=decision))
        for cat, n in all_t["category"].value_counts().items():
            share_rows.append(dict(source=src, cls=cls, category=cat, windows=int(n), share=n / len(all_t)))
        if src == "ESA" and p_s is not None:
            y = np.r_[np.ones(len(sel)), np.zeros(len(sel))]
            mis = np.r_[sub["mission"].to_numpy(), sub["mission"].to_numpy()]
            for mi in sorted(np.unique(mis)):
                k = mis == mi
                if k.sum() >= 40:
                    mission_rows.append(dict(cls=cls, mission=mi, windows=int(k.sum() // 2),
                                             auc_after_shape=roc_auc_score(y[k], p_s[k])))
        print(f"{src} {cls}: tested={len(sel)}/{len(all_t)} groups={n_groups} floor={floor:.3f} "
              f"after_shape={auc_s:.3f} no_shape={auc_n:.3f} -> {decision}", flush=True)

    summary = pd.DataFrame(summ)
    summary.to_csv(os.path.join(OUT, "sufficiency.csv"), index=False, encoding="utf-8")
    share = pd.DataFrame(share_rows)
    share.to_csv(os.path.join(OUT, "shape_share.csv"), index=False, encoding="utf-8")
    pd.DataFrame(mission_rows).to_csv(os.path.join(OUT, "sufficiency_by_mission.csv"), index=False, encoding="utf-8")
    par = (fits.groupby(["source", "cls", "category"])
           .agg(windows=("row", "size"), median_len=("m", "median"),
                median_abs_delta_over_sigma0=("delta_over_sigma0",
                                              lambda s: float(np.nanmedian(np.abs(s))) if s.notna().any() else np.nan),
                median_g=("g", "median"), median_K=("K", "median"), median_explained=("explained", "median"))
           .reset_index())
    par.to_csv(os.path.join(OUT, "parameter_summary.csv"), index=False, encoding="utf-8")

    ok = fits["testable"].to_numpy()
    imp_rows = []
    for src in ("NASA", "ESA"):
        k = ok & (fits.source == src).to_numpy()
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=N_JOBS, random_state=SEED)
        rf.fit(np.vstack([XA[k], XB[k]]), np.r_[np.ones(k.sum()), np.zeros(k.sum())])
        imp_rows += [dict(source=src, feature=f, importance=v) for f, v in zip(FEATURES, rf.feature_importances_)]
    pd.DataFrame(imp_rows).sort_values(["source", "importance"], ascending=[True, False]).to_csv(
        os.path.join(OUT, "feature_importance.csv"), index=False, encoding="utf-8")

    plot(summary, share)
    print(f"done in {time.time() - t_start:.0f} s", flush=True)


def plot(summary, share):
    """Figures of the shape categories and of the residual test."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"Bias": "NASA Bias", "Drifting": "NASA Drifting", "Erratic_Behavior": "NASA Erratic Behavior",
             "Spikes": "NASA Spikes", "Anomalies": "ESA Anomalies", "Rare_Events": "ESA Rare Events",
             "Comm_Gaps": "ESA Comm Gaps"}
    labels = [f"{names[c]} ({t} of {n})" for c, t, n in
              zip(summary["cls"], summary["windows_tested"], summary["windows_fitted"])]
    yy = np.arange(len(summary))[::-1]
    decided = (summary["decision"] != "too few events to decide").to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(width_ratios=[1, 1.2]))
    a0 = ax[0]
    a0.scatter(summary["auc_floor"].where(decided), yy, marker="|", s=260, color="#444444", lw=2,
               label="Nominal windows, shape removed (floor)", zorder=3)
    for col, lo, hi, off, mk, c, lab in (
            ("auc_after_shape", "ci_after_lo", "ci_after_hi", 0.13, "o", "#0072B2", "Events, classical shape removed"),
            ("auc_no_shape", "ci_none_lo", "ci_none_hi", -0.13, "s", "#D55E00", "Events, nothing removed")):
        v = summary[col].to_numpy()
        a0.errorbar(v, yy + off, xerr=[v - summary[lo].to_numpy(), summary[hi].to_numpy() - v],
                    fmt=mk, ms=7, color=c, capsize=0, lw=2, label=lab)
    a0.axvline(0.5, color="#BBBBBB", lw=1, zorder=0)
    a0.set_yticks(yy)
    a0.set_yticklabels(labels)
    a0.set_xlim(0.3, 1.02)
    a0.set_xlabel("AUC, interval residual against context residual")
    a0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, frameon=False, ncol=1)
    a0.spines[["top", "right"]].set_visible(False)

    cats = ["no visible change", "variance change", "step", "step + variance", "ramp", "ramp + variance",
            "impulse", "impulse + variance", "stuck value"]
    colors = ["#DDDDDD", "#999999", "#0072B2", "#56B4E9", "#009E73", "#8FD3B6", "#D55E00", "#F0A877", "#CC79A7"]
    a1 = ax[1]
    left = np.zeros(len(summary))
    for cat, col in zip(cats, colors):
        if cat not in set(share["category"]):
            continue
        v = np.array([share[(share.cls == c) & (share.category == cat)]["share"].sum() for c in summary["cls"]])
        a1.barh(yy, v, left=left, color=col, edgecolor="white", linewidth=1, label=cat, height=0.7)
        left += v
    a1.set_yticks(yy)
    a1.set_yticklabels([])
    a1.set_xlim(0, 1)
    a1.set_xlabel("Share of all fitted windows by best classical shape (BIC)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8, frameon=False)
    a1.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_shape_catalog.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(os.path.join(OUT, "sufficiency.csv")), pd.read_csv(os.path.join(OUT, "shape_share.csv")))
    else:
        main()
