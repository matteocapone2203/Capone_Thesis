"""
Generative model of incident marks at level 1 (subsystems) and level 2 (channel
groups), fitted per dataset and incident category, with dimensionless parameters
partially pooled across datasets.

Structure of one generated incident:
  1. incident duration D (ESA only) from a log-normal, log-logistic or Weibull
     law chosen by AIC;
  2. starting subsystem S from smoothed start shares;
  3. set of further subsystems reached from S, drawn from a Chinese restaurant
     process whose base measure is a product of smoothed reach probabilities;
  4. delay of every reached subsystem: zero with probability p0, otherwise
     log-normal in units of the dataset time scale, shifted by a term linear in
     log D;
  5. inside every touched subsystem, the set of lit groups from a second
     Chinese restaurant process (base measure: product of smoothed group
     probabilities, conditioned on a non-empty set), the first group from
     smoothed first-group weights, and the delays of the remaining groups;
  6. inside every lit group, the number of lit channels (the whole group with
     a fitted probability, otherwise a binomial share) and their delays; the
     delay of every reached subsystem also carries a shrunk offset for its
     start and reached pair;
  7. the duration of every channel as a fraction of the time left in the
     incident.

The concentration of each restaurant process sets how often a group set never
seen in training is produced. It is fitted by maximum likelihood, so the share
of new sets follows the data instead of being chosen by hand.

Evaluation: training on the first 70% of every category (chronological for
ESA, five random splits for the other datasets), comparison with the remaining
30% against two references: the training incidents themselves (real against
real) and a model without structure (independent groups).

Outputs are written to generated_marks/marks_model.
"""

import os
from math import lgamma

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"generated_marks")
MACRO = os.path.join(ROOT, "macro_map")
OUT = os.path.join(ROOT, "marks_model")
LABELED = ("ESA", "NASA")
KAPPA = 20.0
N_GEN = 2000
ALPHA_GRID = np.exp(np.linspace(np.log(1e-3), np.log(1e4), 141))
# Laws of log D with the ratio between standard deviation and scale.
D_FAMILIES = {"normal": (stats.norm, 1.0),
              "logistic": (stats.logistic, np.pi / np.sqrt(3.0)),
              "smallest extreme value": (stats.gumbel_l, np.pi / np.sqrt(6.0))}


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


# ----------------------------------------------------------------------------
# Incident records
# ----------------------------------------------------------------------------

def build_records(ch, rng):
    """Nested description of every incident, with ties broken at random."""
    recs = []
    for (d, k, t, inc), g in ch.groupby(["Dataset", "Kind", "Type", "Incident"], sort=False):
        g = g.copy()
        g["lag"] = g["Lag (s)"] - g["Lag (s)"].min()
        l1_on = g.groupby("L1")["lag"].min()
        tied = list(l1_on.index[l1_on == 0])
        start = tied[rng.integers(len(tied))]
        l1 = {u: float(v) for u, v in l1_on.items()}
        l2 = {}
        chan = {}
        for u, gu in g.groupby("L1"):
            g_on = gu.groupby("L2")["lag"].min()
            m = g_on.min()
            firsts = list(g_on.index[g_on == m])
            first = firsts[rng.integers(len(firsts))]
            l2[u] = {"set": frozenset(g_on.index), "first": first,
                     "delays": [float(v - m) for gg, v in g_on.items() if gg != first]}
            for gg, gc in gu.groupby("L2"):
                lags = np.sort(gc["lag"].values)
                chan[gg] = {"lit": gc["Channel"].nunique(), "delays": list(lags[1:] - lags[0])}
        dur = float(g["Incident duration (s)"].iloc[0])
        fr = []
        if np.isfinite(dur):
            rem = dur - g["lag"].values
            fr = list(np.clip(g["Channel duration (s)"].values / np.maximum(rem, 1e-9), 0, 1))
        recs.append({"Dataset": d, "Kind": k, "Type": t, "Incident": inc, "start": start,
                     "l1": l1, "l2": l2, "chan": chan, "D": dur, "frac": fr,
                     "onset": float(g["Incident onset (days)"].iloc[0])})
    return recs


def groups_of(rec):
    """Set of level-2 groups touched by an incident."""
    return frozenset().union(*[v["set"] for v in rec["l2"].values()])


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------

def bern_logp(x_set, probs):
    """Log probability of a subset under independent inclusion probabilities."""
    lp = 0.0
    for u, q in probs.items():
        lp += np.log(q) if u in x_set else np.log1p(-q)
    return lp


def crp_loglik(seqs, base_logp, alpha):
    """Sequential log-likelihood of exchangeable draws from a Chinese restaurant
    process with concentration alpha. seqs maps a context to its list of draws."""
    ll = 0.0
    for ctx, xs in seqs.items():
        seen = {}
        for i, x in enumerate(xs):
            c = seen.get(x, 0)
            if c > 0:
                ll += np.log(c / (i + alpha))
            else:
                ll += np.log(alpha / (i + alpha)) + base_logp(ctx, x)
            seen[x] = c + 1
    return ll


def fit_alpha(seqs, base_logp):
    """Concentration of the Chinese restaurant process with the highest likelihood on the grid."""
    lls = np.array([crp_loglik(seqs, base_logp, a) for a in ALPHA_GRID])
    return float(ALPHA_GRID[np.argmax(lls)])


def fit_delay(values, logd, scale):
    """Zero mass plus log-normal in dataset time units, linear in log D."""
    v = np.asarray(values, float)
    ld = np.asarray(logd, float)
    out = {"p0": (np.sum(v <= 0) + 0.5) / (len(v) + 1.0), "mu": 0.0, "sigma": 1.0, "beta": 0.0,
           "ld_mean": 0.0, "n": int(len(v))}
    pos = v > 0
    if pos.sum() >= 2:
        y = np.log(v[pos] / scale)
        x = ld[pos]
        ok = np.isfinite(x)
        if ok.sum() >= 10 and np.std(x[ok]) > 0:
            # Slope on incidents with a known duration; the others keep the
            # intercept only.
            out["ld_mean"] = float(np.mean(x[ok]))
            b = np.polyfit(x[ok] - out["ld_mean"], y[ok], 1)
            out["beta"], out["mu"] = float(b[0]), float(b[1])
            res = y - (out["mu"] + out["beta"] * np.where(ok, x - out["ld_mean"], 0.0))
        else:
            out["mu"] = float(np.mean(y))
            res = y - out["mu"]
        out["sigma"] = float(max(np.std(res, ddof=1) if len(res) > 1 else 1.0, 0.05))
    return out


def draw_delay(par, logd, scale, limit, rng, extra=0.0):
    """Draw one delay: zero with probability p0, otherwise log-normal shifted by the incident duration."""
    if rng.random() < par["p0"]:
        return 0.0
    shift = (par["beta"] * (logd - par["ld_mean"]) if np.isfinite(logd) else 0.0) + extra
    for _ in range(50):
        v = scale * np.exp(par["mu"] + shift + par["sigma"] * rng.standard_normal())
        if v < limit:
            return float(v)
    return float(0.5 * limit)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

class MarkModel:
    """Hierarchical mark model of one dataset and incident type (groups, delays, durations, repeats)."""
    def __init__(self, recs, catalogue, scale, pooled=None, kappa=KAPPA, structure=True):
        """Fit the level 1 and level 2 mark model of one dataset and type."""
        self.cat = catalogue
        self.scale = scale
        self.units = sorted(catalogue["L1"].unique())
        self.groups_in = {u: sorted(g["L2"].unique()) for u, g in catalogue.groupby("L1")}
        self.size = catalogue.groupby("L2")["Channel"].nunique().to_dict()
        self.channels = {g: sorted(c["Channel"].unique()) for g, c in catalogue.groupby("L2")}
        self.structure = structure
        n = len(recs)
        self.n = n

        # Starting subsystem.
        cnt = {u: 0.0 for u in self.units}
        for r in recs:
            cnt[r["start"]] += 1
        tot = n + 0.5 * len(self.units)
        self.p_start = {u: (cnt[u] + 0.5) / tot for u in self.units}

        # Base measure of the reached set.
        reach_all = {u: 0.0 for u in self.units}
        n_s = {u: 0 for u in self.units}
        reach = {(s, u): 0.0 for s in self.units for u in self.units}
        for r in recs:
            n_s[r["start"]] += 1
            for u in r["l1"]:
                if u != r["start"]:
                    reach[(r["start"], u)] += 1
                    reach_all[u] += 1
        self.q_reach = {}
        for s in self.units:
            for u in self.units:
                if u == s:
                    continue
                prior = (reach_all[u] + 0.5) / (n + 1.0)
                self.q_reach[(s, u)] = (reach[(s, u)] + prior) / (n_s[s] + 1.0)

        # Base measure of the group sets inside each subsystem.
        lit_share = []
        touch = {u: 0 for u in self.units}
        gcount = {g: 0.0 for g in catalogue["L2"].unique()}
        fcount = {g: 0.0 for g in catalogue["L2"].unique()}
        for r in recs:
            for u, v in r["l2"].items():
                touch[u] += 1
                lit_share.append(len(v["set"]) / len(self.groups_in[u]))
                for g in v["set"]:
                    gcount[g] += 1
                fcount[v["first"]] += 1
        sbar = float(np.mean(lit_share)) if lit_share else 0.3
        self.q_group = {}
        for u in self.units:
            for g in self.groups_in[u]:
                self.q_group[g] = float(np.clip((gcount[g] + sbar) / (touch[u] + 1.0), 1e-4, 1 - 1e-4))
        self.w_first = {g: fcount[g] + 0.5 for g in fcount}

        # Channels lit inside each group: either the whole group or a binomial
        # share of the remaining channels.
        num = {g: 0.0 for g in gcount}
        den = {g: 0.0 for g in gcount}
        n_all = {g: 0.0 for g in gcount}
        n_multi = {g: 0.0 for g in gcount}
        for r in recs:
            for g, c in r["chan"].items():
                if self.size[g] < 2:
                    continue
                n_multi[g] += 1
                if c["lit"] == self.size[g]:
                    n_all[g] += 1
                else:
                    num[g] += c["lit"] - 1
                    den[g] += self.size[g] - 2
        tn, td = sum(num.values()), sum(den.values())
        pbar = (tn + 0.5) / (td + 1.0)
        abar = (sum(n_all.values()) + 0.5) / (sum(n_multi.values()) + 1.0)
        self.p_chan = {g: (num[g] + pbar) / (den[g] + 1.0) for g in gcount}
        self.p_all = {g: (n_all[g] + abar) / (n_multi[g] + 1.0) for g in gcount}
        # Groups of the same incident share their breadth (narrow everywhere or
        # broad everywhere). The coupling is a Gaussian copula with one
        # incident factor; rho is the intra-incident correlation of the normal
        # scores of the lit counts.
        self.lit_cdf = {g: np.cumsum(self._lit_pmf(g)) for g in gcount if self.size[g] > 1}
        zs = []
        for r in recs:
            z = []
            for g, c in r["chan"].items():
                if g in self.lit_cdf:
                    cdf = self.lit_cdf[g]
                    lo = cdf[c["lit"] - 2] if c["lit"] > 1 else 0.0
                    z.append(stats.norm.ppf(np.clip(0.5 * (lo + cdf[c["lit"] - 1]), 1e-6, 1 - 1e-6)))
            if len(z) >= 2:
                zs.append(np.array(z))
        self.rho = 0.0
        if len(zs) >= 5:
            tot = np.var(np.concatenate(zs))
            within = np.mean([np.var(z, ddof=1) for z in zs])
            if tot > 0:
                self.rho = float(np.clip(1.0 - within / tot, 0.0, 0.95))

        # Dimensionless parameters before pooling.
        logd = lambda r: np.log(r["D"]) if np.isfinite(r["D"]) and r["D"] > 0 else np.nan  # noqa: E731
        d1, l1d, d2, l2d, d3, l3d, pairs = [], [], [], [], [], [], []
        for r in recs:
            for u, v in r["l1"].items():
                if u != r["start"]:
                    d1.append(v)
                    l1d.append(logd(r))
                    pairs.append((r["start"], u))
            for v in r["l2"].values():
                d2 += v["delays"]
                l2d += [logd(r)] * len(v["delays"])
            for c in r["chan"].values():
                d3 += c["delays"]
                l3d += [logd(r)] * len(c["delays"])
        self.delay = {"l1": fit_delay(d1, l1d, scale), "l2": fit_delay(d2, l2d, scale),
                      "l3": fit_delay(d3, l3d, scale)}
        # Offset of every start and reached pair, shrunk towards zero.
        par = self.delay["l1"]
        res = {}
        for v, x, pr in zip(d1, l1d, pairs):
            if v <= 0:
                continue
            fit = par["mu"] + (par["beta"] * (x - par["ld_mean"]) if np.isfinite(x) else 0.0)
            res.setdefault(pr, []).append(np.log(v / scale) - fit)
        self.pair_off = {pr: float(np.sum(v) / (len(v) + 10.0)) for pr, v in res.items()}
        ds = np.array([r["D"] for r in recs], float)
        ds = ds[np.isfinite(ds) & (ds > 0)]
        self.has_d = len(ds) >= 3
        if self.has_d:
            # Log duration follows a location and scale law chosen by AIC among
            # normal (log-normal D), logistic (log-logistic D) and smallest
            # extreme value (Weibull D). d_sigma is the standard deviation of
            # log D, so pooling acts on the same quantity for every family.
            x = np.log(ds)
            self.d_family, self.d_mu, self.d_sigma = "normal", float(np.mean(x)), float(np.std(x, ddof=1))
            if len(x) >= 8:
                best = np.inf
                for name, (dist, factor) in D_FAMILIES.items():
                    loc, sc = dist.fit(x)
                    aic = 4 - 2 * float(np.sum(dist.logpdf(x, loc, sc)))
                    if aic < best:
                        best = aic
                        self.d_family, self.d_mu, self.d_sigma = name, float(loc), float(sc * factor)
            fr = np.concatenate([np.asarray(r["frac"]) for r in recs])
            self.p_full = float((np.sum(fr > 0.95) + 0.5) / (len(fr) + 1.0))
            part = fr[fr <= 0.95]
            m, v = (part.mean(), part.var()) if len(part) > 2 else (0.5, 0.05)
            k = max(m * (1 - m) / max(v, 1e-6) - 1, 0.5)
            self.beta_ab = (max(m * k, 0.05), max((1 - m) * k, 0.05))

        # Concentrations of the two restaurant processes.
        if structure:
            s1 = {}
            for r in recs:
                s1.setdefault(r["start"], []).append(frozenset(u for u in r["l1"] if u != r["start"]))
            s2 = {}
            for r in recs:
                for u, v in r["l2"].items():
                    s2.setdefault(u, []).append(v["set"])
            self.alpha1 = fit_alpha(s1, self.base1)
            self.alpha2 = fit_alpha(s2, self.base2)
        else:
            self.alpha1 = self.alpha2 = np.inf
        self.raw = self.dimensionless()
        if pooled is not None:
            self.apply_pool(pooled, kappa)
        # Training draws are kept as the restaurant tables.
        self.tab1, self.tab2 = {}, {}
        if structure:
            for r in recs:
                key = frozenset(u for u in r["l1"] if u != r["start"])
                t = self.tab1.setdefault(r["start"], {})
                t[key] = t.get(key, 0) + 1
                for u, v in r["l2"].items():
                    t = self.tab2.setdefault(u, {})
                    t[v["set"]] = t.get(v["set"], 0) + 1

    def _lit_pmf(self, g):
        """Probabilities of 1, ..., size lit channels in group g."""
        size = self.size[g]
        pmf = np.zeros(size)
        pmf[size - 1] += self.p_all[g]
        pmf[:size - 1] += (1 - self.p_all[g]) * stats.binom.pmf(np.arange(size - 1), size - 2, self.p_chan[g])
        return pmf / pmf.sum()

    # --- pooling ------------------------------------------------------------
    def dimensionless(self):
        """Dimensionless parameters used for pooling across datasets."""
        out = {"log alpha1": np.log(self.alpha1) if np.isfinite(self.alpha1) else np.nan,
               "log alpha2": np.log(self.alpha2) if np.isfinite(self.alpha2) else np.nan}
        for lv in ("l1", "l2", "l3"):
            for p in ("p0", "mu", "sigma"):
                out[f"{lv} {p}"] = self.delay[lv][p]
        if self.has_d:
            out["duration sigma"] = self.d_sigma
            out["p_full"] = self.p_full
        return out

    def apply_pool(self, pooled, kappa):
        """Shrink the own parameters toward the pooled values with weight n over n plus kappa."""
        w = self.n / (self.n + kappa)
        sh = lambda own, pool: own if not np.isfinite(pool) else w * own + (1 - w) * pool  # noqa: E731
        if self.structure:
            self.alpha1 = float(np.exp(sh(np.log(self.alpha1), pooled.get("log alpha1", np.nan))))
            self.alpha2 = float(np.exp(sh(np.log(self.alpha2), pooled.get("log alpha2", np.nan))))
        for lv in ("l1", "l2", "l3"):
            nlv = self.delay[lv]["n"]
            wl = nlv / (nlv + kappa)
            for p in ("p0", "mu", "sigma"):
                pv = pooled.get(f"{lv} {p}", np.nan)
                if np.isfinite(pv):
                    self.delay[lv][p] = wl * self.delay[lv][p] + (1 - wl) * pv
        if self.has_d:
            self.d_sigma = sh(self.d_sigma, pooled.get("duration sigma", np.nan))
            self.p_full = sh(self.p_full, pooled.get("p_full", np.nan))

    # --- probabilities ------------------------------------------------------
    def base1(self, s, x):
        """Log probability of a set of reached subsystems given the start subsystem."""
        return bern_logp(x, {u: self.q_reach[(s, u)] for u in self.units if u != s})

    def base2(self, u, x):
        """Log probability of a nonempty group set inside one subsystem."""
        probs = {g: self.q_group[g] for g in self.groups_in[u]}
        empty = float(np.prod([1 - q for q in probs.values()]))
        return bern_logp(x, probs) - np.log1p(-empty)

    def set_logp(self, rec):
        """Log probability of the subsystem and group sets of one incident."""
        lp = np.log(self.p_start.get(rec["start"], 1e-12))
        x1 = frozenset(u for u in rec["l1"] if u != rec["start"])
        lp += self._crp_pred(self.tab1.get(rec["start"], {}), self.alpha1, self.base1(rec["start"], x1), x1)
        for u, v in rec["l2"].items():
            lp += self._crp_pred(self.tab2.get(u, {}), self.alpha2, self.base2(u, v["set"]), v["set"])
        return lp

    @staticmethod
    def _crp_pred(table, alpha, base_lp, x):
        """Predictive log probability of a set under a Chinese restaurant process."""
        if not np.isfinite(alpha):
            return base_lp
        n = sum(table.values())
        return float(np.log((table.get(x, 0) + alpha * np.exp(base_lp)) / (n + alpha)))

    # --- sampling -----------------------------------------------------------
    def _draw_set(self, table, alpha, sampler, rng):
        """Draw a set: reuse an earlier one with the restaurant probability, otherwise draw a new one."""
        n = sum(table.values()) if table else 0
        if np.isfinite(alpha) and n > 0 and rng.random() < n / (n + alpha):
            keys = list(table)
            p = np.array([table[k] for k in keys], float)
            return keys[rng.choice(len(keys), p=p / p.sum())]
        return sampler()

    def sample(self, rng):
        """Draw one incident mark: start subsystem, reached subsystems, groups, delays and duration."""
        logd = np.nan
        dur = np.nan
        if self.has_d:
            dist, factor = D_FAMILIES[self.d_family]
            dur = float(np.exp(dist.rvs(loc=self.d_mu, scale=self.d_sigma / factor, random_state=rng)))
            logd = np.log(dur)
        limit = 0.98 * dur if np.isfinite(dur) else np.inf
        units = list(self.p_start)
        p = np.array([self.p_start[u] for u in units])
        s = units[rng.choice(len(units), p=p / p.sum())]

        def samp1():
            """Draw the subsystems reached from the start subsystem."""
            return frozenset(u for u in self.units if u != s and rng.random() < self.q_reach[(s, u)])

        reached = self._draw_set(self.tab1.get(s, {}), self.alpha1, samp1, rng)
        l1 = {s: 0.0}
        for u in sorted(reached):
            l1[u] = draw_delay(self.delay["l1"], logd, self.scale, limit, rng,
                               extra=self.pair_off.get((s, u), 0.0))
        l2, chan, lags = {}, {}, []
        z0 = rng.standard_normal()
        for u, on in l1.items():
            gs = self.groups_in[u]

            def samp2():
                """Draw a nonempty set of groups."""
                for _ in range(1000):
                    x = frozenset(g for g in gs if rng.random() < self.q_group[g])
                    if x:
                        return x
                return frozenset([max(gs, key=lambda g: self.q_group[g])])

            gset = self._draw_set(self.tab2.get(u, {}), self.alpha2, samp2, rng)
            members = sorted(gset)
            w = np.array([self.w_first[g] for g in members])
            first = members[rng.choice(len(members), p=w / w.sum())]
            delays = []
            g_on = {}
            for g in members:
                if g == first:
                    g_on[g] = on
                else:
                    dd = draw_delay(self.delay["l2"], logd, self.scale, max(limit - on, 1e-9), rng)
                    g_on[g] = on + dd
                    delays.append(dd)
            l2[u] = {"set": gset, "first": first, "delays": delays}
            for g in members:
                size = self.size[g]
                if size < 2:
                    k = 1
                else:
                    zg = np.sqrt(self.rho) * z0 + np.sqrt(1 - self.rho) * rng.standard_normal()
                    k = 1 + int(np.searchsorted(self.lit_cdf[g], stats.norm.cdf(zg)))
                    k = min(k, size)
                cd = [draw_delay(self.delay["l3"], logd, self.scale, max(limit - g_on[g], 1e-9), rng)
                      for _ in range(k - 1)]
                chan[g] = {"lit": k, "delays": cd}
                names = list(rng.choice(self.channels[g], size=k, replace=False))
                lags += [(names[0], g_on[g])] + [(nm, g_on[g] + x) for nm, x in zip(names[1:], cd)]
        frac = []
        if self.has_d:
            for _ in lags:
                if rng.random() < self.p_full:
                    frac.append(1.0)
                else:
                    frac.append(float(rng.beta(*self.beta_ab) * 0.95))
        return {"start": s, "l1": l1, "l2": l2, "chan": chan, "D": dur, "frac": frac, "lags": lags}


# ----------------------------------------------------------------------------
# Comparison of incident collections
# ----------------------------------------------------------------------------

def summary(recs, groups):
    """Summary of a set of incidents used by the distances."""
    n1 = np.array([len(r["l1"]) for r in recs])
    n2 = np.array([sum(len(v["set"]) for v in r["l2"].values()) for r in recs])
    nch = np.array([sum(c["lit"] for c in r["chan"].values()) for r in recs])
    idx = {g: i for i, g in enumerate(groups)}
    m = np.zeros((len(recs), len(groups)))
    for i, r in enumerate(recs):
        for g in groups_of(r):
            m[i, idx[g]] = 1
    d1 = np.array([v for r in recs for u, v in r["l1"].items() if u != r["start"] and v > 0])
    ds = np.array([r["D"] for r in recs], float)
    return {"n1": n1, "n2": n2, "nch": nch, "touch": m.mean(0), "pair": (m.T @ m) / len(recs),
            "start": pd.Series([r["start"] for r in recs]).value_counts(normalize=True),
            "d1": d1, "D": ds[np.isfinite(ds)], "sets": [groups_of(r) for r in recs]}


def distances(a, b, units, train_sets):
    """Distances between the summaries of two sets of incidents."""
    iu = np.triu_indices(len(a["touch"]), 1)
    out = {
        "Start subsystem (total variation)": 0.5 * sum(abs(a["start"].get(u, 0) - b["start"].get(u, 0)) for u in units),
        "Subsystems touched (Wasserstein)": stats.wasserstein_distance(a["n1"], b["n1"]),
        "Groups touched (Wasserstein)": stats.wasserstein_distance(a["n2"], b["n2"]),
        "Channels touched (Wasserstein)": stats.wasserstein_distance(a["nch"], b["nch"]),
        "Group touch rate (mean absolute difference)": float(np.mean(np.abs(a["touch"] - b["touch"]))),
        "Group pair co-occurrence (mean absolute difference)": float(np.mean(np.abs(a["pair"][iu] - b["pair"][iu]))) if len(iu[0]) else np.nan,
        "Delay to reached subsystems (KS on log)": stats.ks_2samp(np.log(a["d1"]), np.log(b["d1"])).statistic if len(a["d1"]) > 2 and len(b["d1"]) > 2 else np.nan,
        "Incident duration (KS on log)": stats.ks_2samp(np.log(a["D"]), np.log(b["D"])).statistic if len(a["D"]) > 2 and len(b["D"]) > 2 else np.nan,
        "Spread of groups touched (ratio of standard deviations)": (float(np.std(a["n2"]) / np.std(b["n2"]))
                                                                    if np.std(b["n2"]) > 1e-9 else np.nan),
        "Share of group sets not in training": float(np.mean([s not in train_sets for s in a["sets"]])),
    }
    return out


def pooled_values(param_rows, target, scope):
    """Pooled dimensionless values from the other datasets, optionally only the labeled ones."""
    rows = [r for r in param_rows if (r["Dataset"], r["Type"]) != target]
    if scope == "labeled":
        rows = [r for r in rows if r["Dataset"].startswith(LABELED)]
    keys = set().union(*[r.keys() for r in rows]) - {"Dataset", "Type", "Incidents"}
    out = {}
    for k in keys:
        v = np.array([r.get(k, np.nan) for r in rows], float)
        v = v[np.isfinite(v)]
        out[k] = float(np.median(v)) if len(v) else np.nan
    return out


def splits(recs, dataset):
    """Training and held-out split of the incidents of one dataset, 70 and 30 percent."""
    n = len(recs)
    ntr = int(round(0.7 * n))
    if dataset.startswith("ESA"):
        order = np.argsort([r["onset"] for r in recs], kind="stable")
        yield "chronological", [recs[i] for i in order[:ntr]], [recs[i] for i in order[ntr:]]
    else:
        for seed in range(5):
            p = np.random.default_rng(100 + seed).permutation(n)
            yield f"random {seed}", [recs[i] for i in p[:ntr]], [recs[i] for i in p[ntr:]]


def main():
    """Fit and evaluate the mark model on every dataset and write the tables."""
    os.makedirs(OUT, exist_ok=True)
    ch = pd.read_csv(os.path.join(MACRO, "channel_table.csv"))
    catalogue = pd.read_csv(os.path.join(MACRO, "unit_catalogue.csv"))
    ch = ch[ch["Kind"] == "event"]
    rng = np.random.default_rng(7)
    recs = build_records(ch, rng)
    spread = pd.read_csv(os.path.join(MACRO, "spread.csv"))
    scales = spread.groupby("Dataset")["Time scale (s)"].first().to_dict()
    by = {}
    for r in recs:
        by.setdefault((r["Dataset"], r["Type"]), []).append(r)

    # Dimensionless parameters of every category fitted on all its incidents.
    param_rows = []
    full_models = {}
    for (d, t), rs in by.items():
        m = MarkModel(rs, catalogue[catalogue["Dataset"] == d], scales[d])
        full_models[(d, t)] = m
        param_rows.append({"Dataset": d, "Type": t, "Incidents": len(rs), **m.raw})
    write_csv(pd.DataFrame(param_rows), "dimensionless_parameters.csv")

    # Duration families compared on the full ESA categories.
    fam_rows = []
    for (d, t), rs in by.items():
        ds = np.array([r["D"] for r in rs], float)
        ds = ds[np.isfinite(ds) & (ds > 0)]
        if len(ds) < 8:
            continue
        for name, dist, kw in (("log-normal", stats.lognorm, {"floc": 0}),
                               ("log-logistic", stats.fisk, {"floc": 0}),
                               ("Weibull", stats.weibull_min, {"floc": 0})):
            par = dist.fit(ds, **kw)
            ll = float(np.sum(dist.logpdf(ds, *par)))
            fam_rows.append({"Dataset": d, "Type": t, "Incidents": len(ds), "Family": name,
                             "AIC": 2 * 2 - 2 * ll, "KS": stats.kstest(ds, dist.cdf, args=par).statistic})
    fam = pd.DataFrame(fam_rows)
    if not fam.empty:
        fam["AIC minus best"] = fam["AIC"] - fam.groupby(["Dataset", "Type"])["AIC"].transform("min")
    write_csv(fam, "duration_families.csv")

    # Held-out evaluation.
    ev_rows, ll_rows = [], []
    variants = (("model, own data", None), ("model, pooled with all datasets", "all"),
                ("model, pooled with labeled datasets", "labeled"),
                ("model, dimensionless parameters from other datasets only", "only"),
                ("independent groups", "indep"))
    for (d, t), rs in by.items():
        if len(rs) < 25:
            continue
        cat = catalogue[catalogue["Dataset"] == d]
        groups = sorted(cat["L2"].unique())
        units = sorted(cat["L1"].unique())
        for split, tr, te in splits(rs, d):
            train_sets = set(groups_of(r) for r in tr)
            s_te = summary(te, groups)
            ref = distances(summary(tr, groups), s_te, units, train_sets)
            ev_rows.append({"Dataset": d, "Type": t, "Split": split, "Variant": "training incidents (real against real)",
                            "Train": len(tr), "Test": len(te), **ref})
            te_new = float(np.mean([groups_of(r) not in train_sets for r in te]))
            ev_rows.append({"Dataset": d, "Type": t, "Split": split, "Variant": "held-out incidents",
                            "Train": len(tr), "Test": len(te),
                            "Share of group sets not in training": te_new})
            # Pooled values come from the other categories fitted on all their data.
            for name, scope in variants:
                if scope == "indep":
                    m = MarkModel(tr, cat, scales[d], structure=False)
                elif scope is None:
                    m = MarkModel(tr, cat, scales[d])
                elif scope == "only":
                    m = MarkModel(tr, cat, scales[d], pooled=pooled_values(param_rows, (d, t), "all"),
                                  kappa=1e9)
                else:
                    m = MarkModel(tr, cat, scales[d], pooled=pooled_values(param_rows, (d, t), scope))
                g_rng = np.random.default_rng(11)
                gen = [m.sample(g_rng) for _ in range(N_GEN)]
                dist = distances(summary(gen, groups), s_te, units, train_sets)
                ev_rows.append({"Dataset": d, "Type": t, "Split": split, "Variant": name,
                                "Train": len(tr), "Test": len(te), **dist})
                ll = np.array([m.set_logp(r) for r in te])
                ll_rows.append({"Dataset": d, "Type": t, "Split": split, "Variant": name,
                                "Mean log probability of held-out sets": float(ll.mean()),
                                "Alpha subsystems": m.alpha1, "Alpha groups": m.alpha2})
            # Copy reference: a restaurant process that never opens a new table.
            m = MarkModel(tr, cat, scales[d])
            m.alpha1 = m.alpha2 = 1e-6
            ll = np.array([m.set_logp(r) for r in te])
            ll_rows.append({"Dataset": d, "Type": t, "Split": split, "Variant": "copy of training sets",
                            "Mean log probability of held-out sets": float(ll.mean()),
                            "Alpha subsystems": m.alpha1, "Alpha groups": m.alpha2})
            print(d, t, split, "done", flush=True)
    ev = pd.DataFrame(ev_rows)
    ll = pd.DataFrame(ll_rows)
    write_csv(ev, "heldout_distances.csv")
    write_csv(ll, "heldout_logprob.csv")
    num = [c for c in ev.columns if c not in ("Dataset", "Type", "Split", "Variant")]
    ev_mean = ev.groupby(["Dataset", "Type", "Variant"], sort=False)[num].mean().reset_index()
    write_csv(ev_mean, "heldout_distances_mean.csv")
    ll_mean = ll.groupby(["Dataset", "Type", "Variant"], sort=False).mean(numeric_only=True).reset_index()
    write_csv(ll_mean, "heldout_logprob_mean.csv")

    # Fitted parameters of the full models, for generation.
    rows = []
    for (d, t), m in full_models.items():
        rows.append({"Dataset": d, "Type": t, "Incidents": m.n, "Alpha subsystems": m.alpha1,
                     "Alpha groups": m.alpha2,
                     **{f"{lv} {p}": m.delay[lv][p] for lv in ("l1", "l2", "l3") for p in ("p0", "mu", "sigma", "beta")},
                     "Duration family (law of log D)": m.d_family if m.has_d else "",
                     "Duration location (log s)": m.d_mu if m.has_d else np.nan,
                     "Duration sigma": m.d_sigma if m.has_d else np.nan,
                     "Share of channels lasting the whole incident": m.p_full if m.has_d else np.nan})
    write_csv(pd.DataFrame(rows), "fitted_parameters.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(ll_mean.to_string())


if __name__ == "__main__":
    main()
