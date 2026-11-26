"""
Reference statistical model of ESA incident timing.

Each mission is a multivariate point process over incident categories:

    lambda_j(t) = A_j k_j t^(k_j - 1) exp(gamma_j z(t)) + sum_{t_l < t} a_{j,type_l} beta exp(-beta (t - t_l))

- base: Weibull (power-law) process in mission time, t in days from the first sample plus one day;
- z(t) = 1 when a rare telecommand (at most RARE_TC executions in the first 70% of the mission)
  was executed in the previous 10 minutes;
- self- and cross-excitation with an exponential kernel shared by all categories.

Every incident carries a mark: its channel set with per-channel lags and durations, drawn from
training incidents of the same category and the same telecommand state.

Evaluation:
1. within mission: fit on the first 70% of the timeline, test on the last 30% (test log-likelihood,
   time-rescaling test, simulated channel-level timing metrics);
2. excluded mission: shared shape parameters fitted on two missions, applied to the third
   (scale from the per-channel rate of the other missions, or refitted on its first 70%).

Inputs are read only. Outputs: hawkes\\ and figures\\fig_hawkes_timing.png.
Run: python hawkes_model.py
"""
import os
import time

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.signal import lfilter

HERE = os.path.dirname(os.path.abspath(__file__))
INC = os.path.join(HERE, "incidents")
OUT = os.path.join(HERE, "hawkes")
FIG = os.path.join(HERE, "figures")
MISSIONS = (1, 2, 3)
TRAIN_SHARE = 0.7
RARE_TC = 100
TC_WINDOW_S = 600.0
MIN_TYPE_TRAIN = 10
N_SIM = 20
CO_WINDOW_S = 600.0
GRID_S = 600.0
SEED = 0
DAY = 86400.0
# Decay rate of the excitation kernel in 1/day: decay time between 10 minutes and 100 days.
# Incidents starting within seconds of each other are labeled parts of one disturbance; their
# co-occurrence is carried by the channel marks, not by an arbitrarily fast kernel.
BETA_BOUNDS = (np.log(0.01), np.log(144.0))
MODELS = {
    "Poisson": dict(weibull=False, tc=False, hawkes=False),
    "Weibull": dict(weibull=True, tc=False, hawkes=False),
    "Weibull + telecommands": dict(weibull=True, tc=True, hawkes=False),
    "Hawkes": dict(weibull=False, tc=False, hawkes=True),
    "Weibull + Hawkes": dict(weibull=True, tc=False, hawkes=True),
    "Full": dict(weibull=True, tc=True, hawkes=True),
}


def secs(s):
    """Seconds since the Unix epoch for a series of timestamps."""
    return pd.to_datetime(s).astype("datetime64[ns]").astype("int64").to_numpy() / 1e9


# ---------------------------------------------------------------- data
def load_mission(m):
    """Incidents, telecommands and span of one ESA mission."""
    tl = pd.read_csv(os.path.join(INC, "mission_timelines.csv"))
    row = tl[tl.Mission == m].iloc[0]
    t0, t1 = secs([row["First sample"]])[0], secs([row["Last sample"]])[0]
    cut = t0 + TRAIN_SHARE * (t1 - t0)
    inc = pd.read_csv(os.path.join(INC, f"incidents_M{m}.csv"))
    ch = pd.read_csv(os.path.join(INC, f"incident_channels_M{m}.csv"))
    inc["t"] = secs(inc["Onset"])
    inc = inc.sort_values("t").reset_index(drop=True)
    ch["t"] = secs(ch["Onset"])
    ch["dur"] = ch["Duration on channel (s)"].astype(float)
    ch["lag"] = ch["Lag from event onset (s)"].astype(float)
    train_cat = inc.loc[inc.t < cut, "Category"].value_counts()
    keep = [c for c in train_cat.index if train_cat[c] >= MIN_TYPE_TRAIN]
    inc["type"] = inc["Category"].where(inc["Category"].isin(keep), "Other")
    types = keep + (["Other"] if (inc["type"] == "Other").any() else [])
    inc["k"] = inc["type"].map({c: i for i, c in enumerate(types)})
    tc = None
    p = os.path.join(INC, f"telecommand_executions_M{m}.npz")
    if os.path.exists(p):
        z = np.load(p)
        ts = z["time_ns"] / 1e9
        idx = z["tc_index"]
        cnt = np.bincount(idx[ts < cut], minlength=len(z["names"]))
        rare = np.sort(ts[(cnt[idx] <= RARE_TC) & (cnt[idx] > 0)])
        tc = merge_intervals(rare, TC_WINDOW_S)
    inc["z"] = z_at(tc, inc["t"].to_numpy())
    n_ch = int(tl.loc[tl.Mission == m, "Channels"].iloc[0])
    return dict(m=m, t0=t0, t1=t1, cut=cut, inc=inc, ch=ch, types=types, tc=tc, n_ch=n_ch)


def merge_intervals(starts, width):
    """Merge intervals that start closer than the given width."""
    if len(starts) == 0:
        return np.zeros((0, 2))
    ends = starts + width
    out = [[starts[0], ends[0]]]
    for s, e in zip(starts[1:], ends[1:]):
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return np.array(out)


def z_at(tc, t):
    """1 when t lies in a merged rare-telecommand interval (execution in the previous 10 minutes)."""
    t = np.atleast_1d(t)
    if tc is None or len(tc) == 0:
        return np.zeros(len(t), int)
    i = np.searchsorted(tc[:, 0], t, side="right") - 1
    return ((i >= 0) & (t <= tc[np.clip(i, 0, None), 1])).astype(int)


def to_days(M, t):
    """Times converted to days since the start of the mission, starting at one."""
    return (np.asarray(t) - M["t0"]) / DAY + 1.0


# ---------------------------------------------------------------- model
class Model:
    """Multivariate incident process: base rate, self and cross excitation and telecommand gain."""
    def __init__(self, J, flags, has_tc):
        """Store the number of types, the model options and the telecommand flag."""
        self.J, self.f, self.has_tc = J, flags, has_tc and flags["tc"]

    def unpack(self, x):
        """Model parameters from the unconstrained parameter vector."""
        J = self.J
        i = 0
        A = np.exp(x[i:i + J]); i += J
        if self.f["weibull"]:
            k = np.exp(x[i:i + J]); i += J
        else:
            k = np.ones(J)
        if self.has_tc:
            g = x[i:i + J]; i += J
        else:
            g = np.zeros(J)
        if self.f["hawkes"]:
            a = np.exp(x[i:i + J * J]).reshape(J, J); i += J * J
            beta = float(np.exp(x[i])); i += 1
        else:
            a, beta = np.zeros((J, J)), 1.0
        return A, k, g, a, beta

    def bounds(self):
        """Box bounds: Weibull shape between 0.05 and 5, telecommand log-gain between -5 and 8,
        branching weights below 20, decay rate within BETA_BOUNDS."""
        J = self.J
        b = [(-30.0, 10.0)] * J
        if self.f["weibull"]:
            b += [(np.log(0.05), np.log(5.0))] * J
        if self.has_tc:
            b += [(-5.0, 8.0)] * J
        if self.f["hawkes"]:
            b += [(-30.0, np.log(20.0))] * (J * J) + [BETA_BOUNDS]
        return b

    def x0(self, A0, beta0):
        """Starting parameter vector from the base rates and the decay."""
        J = self.J
        parts = [np.log(A0)]
        if self.f["weibull"]:
            parts.append(np.zeros(J))
        if self.has_tc:
            parts.append(np.zeros(J))
        if self.f["hawkes"]:
            parts += [np.full(J * J, np.log(0.05)), [np.log(beta0)]]
        return np.concatenate(parts)


def zmass(tcd, a, b, k):
    """Integral of k t^(k-1) over the rare-telecommand intervals inside [a, b] (days)."""
    if tcd is None or len(tcd) == 0:
        return 0.0
    lo = np.clip(tcd[:, 0], a, b)
    hi = np.clip(tcd[:, 1], a, b)
    return float(np.sum(hi ** k - lo ** k))


def loglik(params, mdl, t, typ, z, T0, T1, tcd):
    """Log-likelihood of the events in [T0, T1) given all earlier events (times in days)."""
    A, k, g, a, beta = params
    J = mdl.J
    S = np.zeros(J)
    last = None
    ll = 0.0
    for ti, ki, zi in zip(t, typ, z):
        if ti >= T1:
            break
        if last is not None:
            S *= np.exp(-beta * (ti - last))
        if ti >= T0:
            lam = A[ki] * k[ki] * ti ** (k[ki] - 1) * np.exp(g[ki] * zi) + beta * (a[ki] @ S)
            ll += np.log(max(lam, 1e-300))
        S[ki] += 1.0
        last = ti
    comp = 0.0
    for j in range(J):
        comp += A[j] * (T1 ** k[j] - T0 ** k[j])
        if g[j] != 0:
            comp += A[j] * (np.exp(g[j]) - 1) * zmass(tcd, T0, T1, k[j])
    if mdl.f["hawkes"]:
        m = t < T1
        tl, kl = t[m], typ[m]
        w = np.exp(-beta * np.clip(T0 - tl, 0, None)) - np.exp(-beta * (T1 - tl))
        comp += float(np.sum(a[:, kl].sum(0) * w))
    return ll - comp


def fit(mdl, t, typ, z, T0, T1, tcd):
    """Fit one model by maximum likelihood from several starting decays."""
    n = np.bincount(typ[(t >= T0) & (t < T1)], minlength=mdl.J) + 0.5
    best = None
    for beta0 in ((0.1, 1.0, 10.0) if mdl.f["hawkes"] else (1.0,)):
        x0 = mdl.x0(n / (T1 - T0), beta0)
        bounds = mdl.bounds()
        res = optimize.minimize(lambda x: -loglik(mdl.unpack(x), mdl, t, typ, z, T0, T1, tcd), x0,
                                method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    return best


def compensator(params, mdl, t, typ, j, a_, b_, tcd):
    """Integral of lambda_j over [a_, b_] given events before b_."""
    A, k, g, a, beta = params
    c = A[j] * (b_ ** k[j] - a_ ** k[j])
    if g[j] != 0:
        c += A[j] * (np.exp(g[j]) - 1) * zmass(tcd, a_, b_, k[j])
    if mdl.f["hawkes"]:
        m = t < b_
        tl, kl = t[m], typ[m]
        w = np.exp(-beta * np.clip(a_ - tl, 0, None)) - np.exp(-beta * (b_ - tl))
        c += float(np.sum(a[j, kl] * w))
    return c


def rescaled(params, mdl, t, typ, T0, T1, tcd):
    """Compensator increments between consecutive test events of each category (Exp(1) under the model)."""
    out = []
    for j in range(mdl.J):
        tj = t[(typ == j) & (t >= T0) & (t < T1)]
        edges = np.r_[T0, tj]
        out += [compensator(params, mdl, t, typ, j, edges[i], edges[i + 1], tcd) for i in range(len(tj))]
    return np.array(out)


def simulate(params, mdl, hist_t, hist_k, T0, T1, tcd, rng):
    """Ogata thinning over [T0, T1) with the real history before T0 and the real telecommand plan."""
    A, k, g, a, beta = params
    J = mdl.J
    S = np.zeros(J)
    for tl, kl in zip(hist_t, hist_k):
        if tl < T0:
            S[kl] += np.exp(-beta * (T0 - tl)) if mdl.f["hawkes"] else 0.0
    t, last = T0, T0
    out_t, out_k = [], []
    gmax = np.exp(np.maximum(g, 0))
    while t < T1:
        dt_win = min(1.0, T1 - t)
        Sd = S * np.exp(-beta * (t - last)) if mdl.f["hawkes"] else S
        base_hi = np.maximum(A * k * t ** (k - 1), A * k * (t + dt_win) ** (k - 1)) * gmax
        bound = float(np.sum(base_hi + beta * (a @ Sd)))
        if bound <= 0:
            t += dt_win
            continue
        w = rng.exponential(1 / bound)
        if w > dt_win:
            t += dt_win
            continue
        t += w
        Sd = S * np.exp(-beta * (t - last)) if mdl.f["hawkes"] else S
        zt = z_at(tcd, np.array([t]))[0]
        lam = A * k * t ** (k - 1) * np.exp(g * zt) + beta * (a @ Sd)
        if rng.uniform() * bound <= lam.sum():
            j = int(rng.choice(J, p=lam / lam.sum()))
            S, last = Sd.copy(), t
            S[j] += 1.0
            out_t.append(t); out_k.append(j)
    return np.array(out_t), np.array(out_k, int)


# ---------------------------------------------------------------- channel marks and metrics
def marks_table(M):
    """Channel rows of training incidents, grouped by incident, with category and telecommand state."""
    inc = M["inc"]
    tr = inc[inc.t < M["cut"]]
    rows = M["ch"][M["ch"]["ID"].isin(tr["ID"])]
    groups = {i: g[["Channel", "lag", "dur"]].to_numpy() for i, g in rows.groupby("ID")}
    pools = {}
    for (k, z), g in tr.groupby(["k", "z"]):
        pools[(k, z)] = [groups[i] for i in g["ID"] if i in groups]
    for k, g in tr.groupby("k"):
        pools[(k, None)] = [groups[i] for i in g["ID"] if i in groups]
    return pools


def draw_marks(pools, ts_s, ks, zs, rng, use_z):
    """Draw incident marks from the pools of the same type and telecommand state."""
    rows = []
    for t, k, z in zip(ts_s, ks, zs):
        p = pools.get((k, z)) if use_z else None
        if p is None or len(p) < 3:
            p = pools.get((k, None), [])
        if not p:
            continue
        g = p[rng.integers(len(p))]
        for c, lag, dur in g:
            rows.append((c, t + float(lag), float(dur)))
    return pd.DataFrame(rows, columns=["Channel", "t", "dur"])


def channel_metrics(ev, T0, T1, channels):
    """Channel-level timing metrics in [T0, T1) (seconds); same definitions as the earlier timing study."""
    ev = ev[(ev.t >= T0) & (ev.t < T1)].sort_values("t")
    span_days = (T1 - T0) / DAY
    nb = int(span_days // 30)
    per_rate, gaps_med, burst, disp = [], [], [], []
    for c in channels:
        tc = ev.loc[ev.Channel == c, "t"].to_numpy()
        per_rate.append(len(tc) / span_days * 30)
        if len(tc) >= 2:
            gp = np.diff(tc) / DAY
            gaps_med.append(np.median(gp))
            if len(gp) >= 3 and gp.mean() + gp.std() > 0:
                burst.append((gp.std() - gp.mean()) / (gp.std() + gp.mean()))
        if len(tc) >= 1 and nb >= 2:
            cnt = np.histogram(tc, bins=T0 + np.arange(nb + 1) * 30 * DAY)[0]
            if cnt.mean() > 0:
                disp.append(cnt.var() / cnt.mean())
    t = ev["t"].to_numpy()
    c = ev["Channel"].to_numpy()
    lo = np.searchsorted(t, t - CO_WINDOW_S)
    hi = np.searchsorted(t, t + CO_WINDOW_S, side="right")
    co, nch = [], []
    for i in range(len(t)):
        s = set(c[lo[i]:hi[i]])
        nch.append(len(s))
        co.append(len(s) > 1)
    return dict(events=len(ev), rate_30d=float(np.median(per_rate)),
                gap_days=float(np.median(gaps_med)) if gaps_med else np.nan,
                burstiness=float(np.median(burst)) if burst else np.nan,
                dispersion=float(np.median(disp)) if disp else np.nan,
                cooccurrence_10min=float(np.mean(co)) if co else np.nan,
                channels_10min=float(np.mean(nch)) if nch else np.nan,
                duration_h=float(np.median(ev["dur"])) / 3600 if len(ev) else np.nan)


def incident_metrics(ts_s, T0, T1):
    """Timing metrics of a set of incident times inside a span."""
    ts = np.sort(ts_s[(ts_s >= T0) & (ts_s < T1)])
    gp = np.diff(ts) / DAY
    nb = int((T1 - T0) / DAY // 30)
    cnt = np.histogram(ts, bins=T0 + np.arange(nb + 1) * 30 * DAY)[0]
    return dict(incidents=len(ts),
                incident_gap_days=float(np.median(gp)) if len(gp) else np.nan,
                incident_burstiness=float((gp.std() - gp.mean()) / (gp.std() + gp.mean())) if len(gp) > 2 else np.nan,
                incident_dispersion=float(cnt.var() / cnt.mean()) if cnt.mean() > 0 else np.nan)


def renewal_per_channel(M, rng):
    """Independent per-channel renewal in seconds (the structure of the current event layer)."""
    ch, cut, t1 = M["ch"], M["cut"], M["t1"]
    tr = ch[ch.t < cut]
    pooled = np.concatenate([np.diff(np.sort(g.t.to_numpy())) for _, g in tr.groupby("Channel") if len(g) > 1] or [np.array([DAY])])
    rows = []
    for c, g in tr.groupby("Channel"):
        gp = np.diff(np.sort(g.t.to_numpy()))
        gp = gp if len(gp) >= 3 else pooled
        durs = g["dur"].to_numpy()
        t = cut + rng.uniform() * rng.choice(gp)
        while t < t1:
            rows.append((c, t, float(rng.choice(durs))))
            t += rng.choice(gp)
    return pd.DataFrame(rows, columns=["Channel", "t", "dur"])


def channel_ks(M, lam_fn):
    """Per-channel time-rescaling test on the test period, with lam_fn giving per-channel intensity on a grid."""
    ch = M["ch"]
    te = ch[(ch.t >= M["cut"]) & (ch.t < M["t1"])]
    grid = np.arange(M["cut"], M["t1"] + GRID_S, GRID_S)
    lam = lam_fn(grid)
    out = []
    for c, g in te.groupby("Channel"):
        tc = np.sort(g.t.to_numpy())
        if len(tc) < 6 or c not in lam:
            continue
        cum = np.r_[0, np.cumsum(lam[c][:-1] * GRID_S / DAY)]
        L = np.interp(tc, grid, cum)
        u = 1 - np.exp(-np.diff(L))
        r = stats.kstest(u, "uniform")
        out.append((c, r.statistic, r.pvalue))
    return pd.DataFrame(out, columns=["Channel", "ks", "p"])


# ---------------------------------------------------------------- within-mission study
def within_mission(M, rng):
    """Fit and test every model on the last part of one mission."""
    inc = M["inc"]
    t = to_days(M, inc.t.to_numpy())
    typ = inc.k.to_numpy()
    z = inc.z.to_numpy()
    T0, Tc, T1 = 1.0, to_days(M, M["cut"]), to_days(M, M["t1"])
    tcd = None if M["tc"] is None else (M["tc"] - M["t0"]) / DAY + 1.0
    J = len(M["types"])
    n_test = int(((t >= Tc) & (t < T1)).sum())
    fits, lls = {}, []
    for name, flags in MODELS.items():
        if flags["tc"] and M["tc"] is None:
            continue
        mdl = Model(J, flags, M["tc"] is not None)
        res = fit(mdl, t, typ, z, T0, Tc, tcd)
        par = mdl.unpack(res.x)
        ll_te = loglik(par, mdl, t, typ, z, Tc, T1, tcd)
        u = rescaled(par, mdl, t, typ, Tc, T1, tcd)
        ks = stats.kstest(u, "expon")
        A, k, g, a, beta = par
        fits[name] = (mdl, par)
        lls.append(dict(mission=M["m"], model=name, params=len(res.x), train_ll=-res.fun,
                        test_ll=ll_te, test_events=n_test, test_ll_per_event=ll_te / max(n_test, 1),
                        ks_incident=ks.statistic, ks_p=ks.pvalue,
                        weibull_k=";".join(f"{v:.2f}" for v in k), tc_gain=";".join(f"{np.exp(v):.1f}" for v in g),
                        branching=float(np.max(np.abs(np.linalg.eigvals(a)))) if flags["hawkes"] else 0.0,
                        decay_hours=24 / beta if flags["hawkes"] else np.nan,
                        types=";".join(M["types"])))
        print(f"  M{M['m']} {name}: test ll/event {ll_te / max(n_test, 1):.3f} KS {ks.statistic:.3f}", flush=True)
    ll = pd.DataFrame(lls)
    base = ll.loc[ll.model == "Poisson", "test_ll"].item()
    ll["test_ll_gain_per_event_vs_poisson"] = (ll["test_ll"] - base) / ll["test_events"].clip(lower=1)

    # Channel-level simulation on the test period.
    pools = marks_table(M)
    channels = sorted(M["ch"]["Channel"].unique())
    hist = (t < Tc)
    rows = []
    real_te = M["ch"][["Channel", "t", "dur"]]
    rows.append(dict(source="Real, last 30%", sim=0, **channel_metrics(real_te, M["cut"], M["t1"], channels),
                     **incident_metrics(inc.t.to_numpy(), M["cut"], M["t1"])))
    real_tr = M["ch"][M["ch"].t < M["cut"]]
    rows.append(dict(source="Real, first 70%", sim=0, **channel_metrics(real_tr, M["t0"], M["cut"], channels),
                     **incident_metrics(inc.t.to_numpy(), M["t0"], M["cut"])))
    sim_models = [("Poisson incidents with channel sets", "Poisson", False)]
    if "Full" in fits:
        sim_models.append(("Full model with channel sets", "Full", True))
    else:
        sim_models.append(("Weibull + Hawkes with channel sets", "Weibull + Hawkes", False))
    for s in range(N_SIM):
        r2 = np.random.default_rng(SEED + 1000 * M["m"] + s)
        ev = renewal_per_channel(M, r2)
        rows.append(dict(source="Independent channels, renewal in seconds", sim=s,
                         **channel_metrics(ev, M["cut"], M["t1"], channels)))
        for label, name, use_z in sim_models:
            mdl, par = fits[name]
            st, sk = simulate(par, mdl, t[hist], typ[hist], Tc, T1, tcd, r2)
            ts_s = M["t0"] + (st - 1.0) * DAY
            zs = z_at(M["tc"], ts_s)
            ev = draw_marks(pools, ts_s, sk, zs, r2, use_z)
            rows.append(dict(source=label, sim=s, **channel_metrics(ev, M["cut"], M["t1"], channels),
                             **incident_metrics(ts_s, M["cut"], M["t1"])))
    sim = pd.DataFrame(rows)
    sim.insert(0, "mission", M["m"])

    # Per-channel time-rescaling test.
    ks_rows = []
    tr_inc = inc[inc.t < M["cut"]]
    tr_ch = M["ch"][M["ch"]["ID"].isin(tr_inc["ID"])].merge(tr_inc[["ID", "k", "z"]], on="ID")
    n_k = tr_inc.groupby("k").size()
    share = {c: np.array([((tr_ch.Channel == c) & (tr_ch.k == j)).sum() / max(n_k.get(j, 0), 1) for j in range(J)])
             for c in channels}
    for name in [n for n in ("Poisson", "Full", "Weibull + Hawkes") if n in fits]:
        mdl, par = fits[name]

        def lam_fn(grid, mdl=mdl, par=par):
            """Intensity of the fitted model on a time grid."""
            A, k, g, a, beta = par
            gd = to_days(M, grid)
            zg = z_at(M["tc"], grid)
            lam = (A[None, :] * k[None, :] * gd[:, None] ** (k[None, :] - 1)) * np.exp(g[None, :] * zg[:, None])
            if mdl.f["hawkes"]:
                # Excitation on the grid: each test incident enters at the first grid point after it.
                cnt = np.zeros((len(grid), J))
                te = (t >= Tc) & (t < T1)
                idx = np.clip(np.searchsorted(gd, t[te]), 0, len(grid) - 1)
                np.add.at(cnt, (idx, typ[te]), 1.0)
                dec = np.exp(-beta * GRID_S / DAY)
                S0 = np.array([np.sum(np.exp(-beta * (Tc - t[hist & (typ == j)]))) for j in range(J)])
                S = np.stack([lfilter([1.0], [1.0, -dec], cnt[:, j], zi=[S0[j]])[0] for j in range(J)], 1)
                lam = lam + beta * S @ a.T
            return {c: lam @ share[c] for c in channels}

        r = channel_ks(M, lam_fn)
        r.insert(0, "model", name)
        ks_rows.append(r)
    # Renewal per channel: empirical distribution of each channel's training gaps.
    tr = M["ch"][M["ch"].t < M["cut"]]
    te = M["ch"][(M["ch"].t >= M["cut"]) & (M["ch"].t < M["t1"])]
    pooled = np.sort(np.concatenate([np.diff(np.sort(g.t.to_numpy())) for _, g in tr.groupby("Channel") if len(g) > 1]))
    out = []
    for c, g in te.groupby("Channel"):
        tc_ = np.sort(g.t.to_numpy())
        if len(tc_) < 6:
            continue
        own = np.sort(np.diff(np.sort(tr.loc[tr.Channel == c, "t"].to_numpy())))
        ref = own if len(own) >= 5 else pooled
        u = np.searchsorted(ref, np.diff(tc_), side="right") / (len(ref) + 1) + 0.5 / (len(ref) + 1)
        r = stats.kstest(u, "uniform")
        out.append(("Independent channels, renewal in seconds", c, r.statistic, r.pvalue))
    ks_rows.append(pd.DataFrame(out, columns=["model", "Channel", "ks", "p"]))
    ks = pd.concat(ks_rows)
    ks.insert(0, "mission", M["m"])

    # Novelty of channel sets in the test period.
    sets_tr = {frozenset(g.Channel) for i, g in M["ch"][M["ch"].ID.isin(tr_inc.ID)].groupby("ID")}
    te_inc = inc[inc.t >= M["cut"]]
    nov = []
    for i, g in M["ch"][M["ch"].ID.isin(te_inc.ID)].groupby("ID"):
        s = frozenset(g.Channel)
        jac = max(len(s & q) / len(s | q) for q in sets_tr) if sets_tr else 0.0
        nov.append(dict(mission=M["m"], ID=i, channels=len(s), seen_in_training=s in sets_tr, best_jaccard=jac))
    return ll, sim, ks, pd.DataFrame(nov), fits


# ---------------------------------------------------------------- excluded mission
def pooled_fit(Ms):
    """Single-category process with shared k, gamma, excitation and decay; one scale per mission."""
    data = []
    for M in Ms:
        inc = M["inc"]
        t = to_days(M, inc.t.to_numpy())
        tcd = None if M["tc"] is None else (M["tc"] - M["t0"]) / DAY + 1.0
        data.append((t, np.zeros(len(t), int), inc.z.to_numpy(), 1.0, to_days(M, M["t1"]), tcd))
    has_tc = any(M["tc"] is not None for M in Ms)
    mdl = Model(1, MODELS["Full"], has_tc)

    def unpack(x, i):
        """Parameters of one mission from the shared vector."""
        A = np.exp([x[i]])
        rest = mdl.unpack(np.r_[0.0, x[len(Ms):]])
        return (A,) + rest[1:]

    def nll(x):
        """Negative log likelihood summed over the training missions."""
        return -sum(loglik(unpack(x, i), mdl, *d) for i, d in enumerate(data))

    best = None
    for beta0 in (0.1, 1.0, 10.0):
        x0 = np.r_[[np.log(len(d[0]) / d[4]) for d in data], mdl.x0(np.array([1.0]), beta0)[1:]]
        res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=[(-30.0, 10.0)] * len(Ms) + mdl.bounds()[1:])
        if best is None or res.fun < best.fun:
            best = res
    shared = mdl.unpack(np.r_[0.0, best.x[len(Ms):]])
    A = np.exp(best.x[:len(Ms)])
    return mdl, shared, A


def excluded_mission(Ms, fits_within, rows_ll):
    """Fit on two missions and test on the third."""
    out = []
    for held in Ms:
        train = [M for M in Ms if M["m"] != held["m"]]
        mdl, shared, A = pooled_fit(train)
        inc = held["inc"]
        t = to_days(held, inc.t.to_numpy())
        typ = np.zeros(len(t), int)
        z = inc.z.to_numpy()
        Tc, T1 = to_days(held, held["cut"]), to_days(held, held["t1"])
        tcd = None if held["tc"] is None else (held["tc"] - held["t0"]) / DAY + 1.0
        if held["tc"] is None:
            shared = (shared[0], shared[1], np.zeros(1), shared[3], shared[4])
        n_test = int(((t >= Tc) & (t < T1)).sum())
        rate_ch = np.mean([a / M["n_ch"] for a, M in zip(A, train)])
        A_a = np.array([rate_ch * held["n_ch"]])
        # Scale refitted on the first 70% of the held-out mission, everything else fixed.
        f = lambda la: -loglik((np.exp([la]),) + shared[1:], mdl, t, typ, z, 1.0, Tc, tcd)
        la = optimize.minimize_scalar(f, bounds=(-30, 10), method="bounded").x
        A_b = np.exp([la])
        n_tr = int((t < Tc).sum())
        variants = {
            "Transferred, scale from other missions": (A_a,) + shared[1:],
            "Transferred, scale refitted on first 70%": (A_b,) + shared[1:],
        }
        pmdl = Model(1, MODELS["Poisson"], False)
        pois = {
            "Poisson, rate from other missions": float(np.mean([len(M["inc"]) / ((M["t1"] - M["t0"]) / DAY) / M["n_ch"] for M in train])) * held["n_ch"],
            "Poisson, rate from first 70%": n_tr / (Tc - 1.0),
        }
        for name, par in variants.items():
            ll = loglik(par, mdl, t, typ, z, Tc, T1, tcd)
            u = rescaled(par, mdl, t, typ, Tc, T1, tcd)
            exp_n = compensator(par, mdl, t, typ, 0, Tc, T1, tcd)
            out.append(dict(held_out=held["m"], model=name, test_ll_per_event=ll / n_test,
                            ks_incident=stats.kstest(u, "expon").statistic, expected_events=exp_n, test_events=n_test,
                            weibull_k=float(shared[1][0]), tc_gain=float(np.exp(shared[2][0])),
                            branching=float(shared[3][0, 0]), decay_hours=24 / shared[4]))
        for name, rate in pois.items():
            par = (np.array([rate]), np.ones(1), np.zeros(1), np.zeros((1, 1)), 1.0)
            ll = loglik(par, pmdl, t, typ, z, Tc, T1, None)
            u = rescaled(par, pmdl, t, typ, Tc, T1, None)
            out.append(dict(held_out=held["m"], model=name, test_ll_per_event=ll / n_test,
                            ks_incident=stats.kstest(u, "expon").statistic, expected_events=rate * (T1 - Tc),
                            test_events=n_test))
        # Reference: the same single-category model fitted on the first 70% of this mission alone.
        wm = Model(1, MODELS["Full"], held["tc"] is not None)
        res = fit(wm, t, typ, z, 1.0, Tc, tcd)
        par = wm.unpack(res.x)
        ll = loglik(par, wm, t, typ, z, Tc, T1, tcd)
        u = rescaled(par, wm, t, typ, Tc, T1, tcd)
        out.append(dict(held_out=held["m"], model="Within mission, fitted on first 70%", test_ll_per_event=ll / n_test,
                        ks_incident=stats.kstest(u, "expon").statistic,
                        expected_events=compensator(par, wm, t, typ, 0, Tc, T1, tcd), test_events=n_test,
                        weibull_k=float(par[1][0]), tc_gain=float(np.exp(par[2][0])),
                        branching=float(par[3][0, 0]), decay_hours=24 / par[4]))
        print(f"  excluded M{held['m']} done", flush=True)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- main
def main():
    """Fit every model on every mission and write the tables."""
    t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    rng = np.random.default_rng(SEED)
    Ms = [load_mission(m) for m in MISSIONS]
    for M in Ms:
        n_tr = int((M["inc"].t < M["cut"]).sum())
        print(f"M{M['m']}: {len(M['inc'])} incidents, {n_tr} train, types {M['types']}, "
              f"rare-telecommand intervals {0 if M['tc'] is None else len(M['tc'])}", flush=True)
    LL, SIM, KS, NOV, FITS = [], [], [], [], {}
    for M in Ms:
        ll, sim, ks, nov, fits = within_mission(M, rng)
        LL.append(ll); SIM.append(sim); KS.append(ks); NOV.append(nov); FITS[M["m"]] = fits
        print(f"M{M['m']} within-mission done at {time.time() - t_start:.0f} s", flush=True)
    LL, SIM, KS, NOV = (pd.concat(x, ignore_index=True) for x in (LL, SIM, KS, NOV))
    LL.to_csv(os.path.join(OUT, "test_likelihood.csv"), index=False, encoding="utf-8")
    SIM.to_csv(os.path.join(OUT, "simulated_metrics_runs.csv"), index=False, encoding="utf-8")
    KS.to_csv(os.path.join(OUT, "channel_rescaling.csv"), index=False, encoding="utf-8")
    NOV.to_csv(os.path.join(OUT, "channel_set_novelty.csv"), index=False, encoding="utf-8")
    cols = ["events", "rate_30d", "gap_days", "burstiness", "dispersion", "cooccurrence_10min",
            "channels_10min", "duration_h", "incidents", "incident_gap_days", "incident_burstiness",
            "incident_dispersion"]
    summ = SIM.groupby(["mission", "source"], sort=False)[cols].median().reset_index()
    summ.to_csv(os.path.join(OUT, "simulated_metrics.csv"), index=False, encoding="utf-8")
    kss = (KS.groupby(["mission", "model"]).agg(channels=("ks", "size"), median_ks=("ks", "median"),
                                                 not_rejected=("p", lambda p: float(np.mean(p > 0.05))))
           .reset_index())
    kss.to_csv(os.path.join(OUT, "channel_rescaling_summary.csv"), index=False, encoding="utf-8")
    nvs = NOV.groupby("mission").agg(test_incidents=("ID", "size"), seen_share=("seen_in_training", "mean"),
                                     median_best_jaccard=("best_jaccard", "median")).reset_index()
    nvs.to_csv(os.path.join(OUT, "channel_set_novelty_summary.csv"), index=False, encoding="utf-8")
    EX = excluded_mission(Ms, FITS, LL)
    EX.to_csv(os.path.join(OUT, "excluded_mission.csv"), index=False, encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(LL.drop(columns=["types"]).round(3).to_string())
        print(summ.round(3).to_string())
        print(kss.round(3).to_string())
        print(nvs.round(3).to_string())
        print(EX.round(3).to_string())
    plot(LL, summ, EX)
    print(f"done in {time.time() - t_start:.0f} s", flush=True)


def plot(LL, summ, EX):
    """Figures of the likelihood, of the timing metrics and of the excluded-mission test."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained", gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    order = [m for m in MODELS if m != "Poisson"]
    colors = ["#56B4E9", "#0072B2", "#E69F00", "#009E73", "#D55E00"]
    width = 0.16
    for i, (name, col) in enumerate(zip(order, colors)):
        v = [LL[(LL.mission == m) & (LL.model == name)]["test_ll_gain_per_event_vs_poisson"].sum()
             if ((LL.mission == m) & (LL.model == name)).any() else np.nan for m in MISSIONS]
        ax[0].bar(np.arange(3) + (i - 2) * width, v, width * 0.9, color=col, label=name)
    ax[0].axhline(0, color="#888888", lw=1)
    ax[0].set_xticks(range(3))
    ax[0].set_xticklabels([f"Mission {m}" for m in MISSIONS])
    ax[0].set_ylabel("Test log-likelihood gain per incident\nover a constant rate (nats)")
    ax[0].legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax[0].set_title("Incident timing on the last 30% of each mission", fontsize=10)

    srcs = ["Real, last 30%", "Independent channels, renewal in seconds", "Poisson incidents with channel sets",
            "Full model with channel sets", "Weibull + Hawkes with channel sets"]
    scol = {"Real, last 30%": "#000000", "Independent channels, renewal in seconds": "#999999",
            "Poisson incidents with channel sets": "#56B4E9", "Full model with channel sets": "#D55E00",
            "Weibull + Hawkes with channel sets": "#D55E00"}
    mk = {"Real, last 30%": "*", "Independent channels, renewal in seconds": "o",
          "Poisson incidents with channel sets": "s", "Full model with channel sets": "D",
          "Weibull + Hawkes with channel sets": "D"}
    for k_, (col, lab) in enumerate((("cooccurrence_10min", "Channel onsets with another channel within 10 min"),
                                     ("incident_dispersion", "Variance-to-mean ratio of incident counts\nper 30 days"))):
        a = ax[1 + k_]
        seen = set()
        for i, m in enumerate(MISSIONS):
            s = summ[summ.mission == m]
            for src in srcs:
                r = s[s.source == src]
                if r.empty or not np.isfinite(r[col].item()):
                    continue
                name = "Full model or Weibull + Hawkes, with channel sets" if "with channel sets" in src and "Poisson" not in src else src
                a.scatter(r[col].item(), i, marker=mk[src], s=90 if src.startswith("Real") else 55, color=scol[src],
                          label=None if name in seen else name, zorder=3)
                seen.add(name)
        a.set_yticks(range(3))
        a.set_yticklabels([f"Mission {m}" for m in MISSIONS])
        a.invert_yaxis()
        a.set_xlabel(lab)
        a.grid(axis="x", color="#EEEEEE")
        a.spines[["top", "right"]].set_visible(False)
    ax[1].set_title("Channel level, median of 20 simulated runs", fontsize=10)
    ax[2].set_title("Incident level, median of 20 simulated runs", fontsize=10)
    ax[1].legend(loc="center", bbox_to_anchor=(0.45, 0.27), fontsize=8, frameon=True, framealpha=1, edgecolor="#DDDDDD")
    ax[0].spines[["top", "right"]].set_visible(False)
    fig.savefig(os.path.join(FIG, "fig_hawkes_timing.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if "--plot-only" in sys.argv:
        plot(pd.read_csv(os.path.join(OUT, "test_likelihood.csv")),
             pd.read_csv(os.path.join(OUT, "simulated_metrics.csv")),
             pd.read_csv(os.path.join(OUT, "excluded_mission.csv")))
    else:
        main()
