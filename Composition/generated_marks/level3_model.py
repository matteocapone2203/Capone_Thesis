"""
Level 3 of the generated incident marks: which channels light up inside every
lit group, how many, and in which order.

Level 2 (marks_model.py) draws the number of lit channels per group from a
copula with one incident factor and then picks the channel names uniformly at
random. Level 3 replaces both steps:

  1. breadth coupling: the incident factor of the copula is shifted by the
     number of lit groups of the incident, because incidents that touch many
     groups also light more channels inside each group;
  2. channel choice: the set of lit channels inside a group, given its size k,
     follows a conditional Bernoulli law with channel weights
     exp(x_c . theta + u_c), where x_c are static channel features (benchmark
     target flag, categorical value, sampling step relative to the group) and
     u_c is a channel effect shrunk towards zero (role learned from training);
  3. order: the lit channels of a group are ordered by a Plackett-Luce law with
     weights exp(x_c . phi + v_c); the first channel takes the group onset and
     the sorted channel delays are assigned in that order, so channels that
     usually fail first or arrive late keep that role.

Shrinkage strengths are chosen by four-fold cross-validation inside the
training incidents. Evaluation uses the same splits as level 2 (chronological
70/30 for ESA, five random 70/30 splits for the other datasets):

  - conditional test: log probability of the held-out channel sets and first
    channels, given the real lit groups and counts;
  - generative test: 2000 incidents per variant compared with the held-out
    incidents and with the training incidents (real against real).

Outputs are written to generated_marks/level3_model.
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"generated_marks")
sys.path.insert(0, ROOT)
import marks_model as mm  # noqa: E402

OUT = os.path.join(ROOT, "level3_model")
SCAN = os.path.join(os.environ.get("TESI_STUDY_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))), r"dataset_analysis\tables\esa_channels_scan.csv")
ESA_DIR = os.path.join(os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets"), r"ESA-Mission{}\channels.csv")
FEATURES = ["benchmark target", "categorical value", "log sampling step relative to group"]
LAM_GRID = (0.25, 1.0, 4.0, 16.0, 64.0)
LAM_THETA = 1.0
N_GEN = 2000


def write_csv(df, name):
    """Write a table as UTF-8 CSV with LF line endings into the output folder."""
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8", lineterminator="\n")


# ----------------------------------------------------------------------------
# Channel features and incident records
# ----------------------------------------------------------------------------

def static_features(catalogue):
    """Static features of every channel; zero where a dataset has none."""
    feats = catalogue[["Dataset", "Channel", "L2"]].copy()
    for f in FEATURES:
        feats[f] = 0.0
    scan = pd.read_csv(SCAN)
    for m in (1, 2, 3):
        d = f"ESA mission {m}"
        meta = pd.read_csv(ESA_DIR.format(m))
        sc = scan[scan["Mission"] == m].set_index("Channel")
        sel = feats["Dataset"] == d
        meta = meta.set_index("Channel")
        chans = feats.loc[sel, "Channel"]
        feats.loc[sel, FEATURES[0]] = (meta.loc[chans, "Target"].values == "YES").astype(float)
        if "Categorical" in meta.columns:
            feats.loc[sel, FEATURES[1]] = (meta.loc[chans, "Categorical"].values == "YES").astype(float)
        step = np.log(sc.loc[chans, "Median step (s)"].values.astype(float))
        feats.loc[sel, "_logstep"] = step
    sel = feats["_logstep"].notna()
    med = feats[sel].groupby(["Dataset", "L2"])["_logstep"].transform("median")
    feats.loc[sel, FEATURES[2]] = feats.loc[sel, "_logstep"] - med
    return feats.drop(columns="_logstep")


def add_names(recs, ch):
    """Lit channels of every group with their lags, and the incident lag list."""
    keyed = {}
    for (d, t, inc), g in ch.groupby(["Dataset", "Type", "Incident"], sort=False):
        lag = g["Lag (s)"] - g["Lag (s)"].min()
        on = lag.groupby(g["Channel"]).min()
        grp = g.groupby("Channel")["L2"].first()
        names = {}
        for c, v in on.sort_values(kind="stable").items():
            names.setdefault(grp[c], []).append((c, float(v)))
        keyed[(d, t, inc)] = (names, [(c, float(v)) for c, v in on.items()])
    for r in recs:
        r["names"], r["lags"] = keyed[(r["Dataset"], r["Type"], r["Incident"])]


# ----------------------------------------------------------------------------
# Conditional Bernoulli and Plackett-Luce choice models
# ----------------------------------------------------------------------------

def esp(w):
    """Elementary symmetric polynomials e_0..e_n of the weights w."""
    e = np.zeros(len(w) + 1)
    e[0] = 1.0
    for x in w:
        e[1:] = e[1:] + x * e[:-1]
    return e


def inclusion(w, e, k):
    """Inclusion probabilities of the conditional Bernoulli law of size k."""
    # Leave-one-out polynomials computed directly, which avoids the
    # cancellation of the downward recursion when weights differ widely.
    n = len(w)
    out = np.empty(n)
    for i in range(n):
        out[i] = w[i] * esp(np.delete(w, i))[k - 1]
    return out / e[k]


class ChoiceData:
    """Lit-group observations of one category, arranged per group."""

    def __init__(self, recs, members, index):
        """Collect the channel sets and orders observed inside each group."""
        self.sets = {}
        self.order = {}
        for r in recs:
            for g, lst in r["names"].items():
                mem = members.get(g)
                if mem is None or len(mem) < 2:
                    continue
                pos = {c: i for i, c in enumerate(mem)}
                ind = np.zeros(len(mem))
                for c, _ in lst:
                    ind[pos[c]] = 1.0
                k = int(ind.sum())
                acc = self.sets.setdefault(g, {})
                n_k, s_k = acc.get(k, (0, np.zeros(len(mem))))
                acc[k] = (n_k + 1, s_k + ind)
                if k >= 2:
                    # Plackett-Luce over blocks of tied lags.
                    lags = np.array([v for _, v in lst])
                    left = ind.copy()
                    for v in np.unique(lags)[:-1]:
                        t = np.zeros(len(mem))
                        for c, x in lst:
                            if x == v:
                                t[pos[c]] = 1.0
                        self.order.setdefault(g, []).append((left.copy(), t))
                        left -= t
        self.idx = {g: np.array([index[c] for c in members[g]]) for g in set(self.sets) | set(self.order)}
        self.order = {g: (np.array([a for a, _ in v]), np.array([b for _, b in v])) for g, v in self.order.items()}

    def set_ll(self, eta):
        """Log likelihood and gradient of the channel sets under channel weights eta."""
        ll, grad = 0.0, np.zeros_like(eta)
        for g, acc in self.sets.items():
            idx = self.idx[g]
            et = eta[idx]
            mx = et.max()
            w = np.exp(et - mx)
            e = esp(w)
            for k, (n_k, s_k) in acc.items():
                ll += float(s_k @ et) - n_k * (k * mx + np.log(e[k]))
                grad[idx] += s_k - n_k * inclusion(w, e, k)
        return ll, grad

    def order_ll(self, eta):
        """Log likelihood and gradient of the channel orders under a Plackett-Luce model."""
        ll, grad = 0.0, np.zeros_like(eta)
        for g, (S, T) in self.order.items():
            idx = self.idx[g]
            et = eta[idx]
            w = np.exp(et - et.max())
            sw = S @ w
            tw = T @ w
            ll += float(np.sum(np.log(tw) - np.log(sw)))
            grad[idx] += (T * w / tw[:, None] - S * w / sw[:, None]).sum(0)
        return ll, grad

    def n_obs(self, kind):
        """Number of observations of the set or order part."""
        if kind == "set":
            return sum(n for acc in self.sets.values() for n, _ in acc.values())
        return sum(len(v[0]) for v in self.order.values())


def fit_eta(data, X, kind, lam_u, use_static, use_roles, theta_fixed=None):
    """Channel scores eta = X theta + u by penalized maximum likelihood."""
    n, f = X.shape
    nt = f if (use_static and theta_fixed is None) else 0
    nu = n if use_roles else 0
    if nt + nu == 0:
        th = theta_fixed if (use_static and theta_fixed is not None) else np.zeros(f)
        return X @ th, th
    fun = data.set_ll if kind == "set" else data.order_ll

    def obj(p):
        """Negative log likelihood and gradient of the channel choice parameters."""
        th = p[:nt] if nt else (theta_fixed if (use_static and theta_fixed is not None) else np.zeros(f))
        u = p[nt:] if nu else 0.0
        eta = X @ th + u
        ll, g = fun(eta)
        val = -ll + 0.5 * LAM_THETA * float(p[:nt] @ p[:nt]) + 0.5 * lam_u * float(np.sum(p[nt:] ** 2))
        grad = np.concatenate([-(X.T @ g) + LAM_THETA * p[:nt] if nt else np.zeros(0),
                               -g + lam_u * p[nt:] if nu else np.zeros(0)])
        return val, grad

    res = optimize.minimize(obj, np.zeros(nt + nu), jac=True, method="L-BFGS-B")
    p = res.x
    th = p[:nt] if nt else (theta_fixed if (use_static and theta_fixed is not None) else np.zeros(f))
    return X @ th + (p[nt:] if nu else 0.0), th


def choose_lambda(recs, members, index, X, kind, use_static, rng):
    """Shrinkage of the channel effects by four-fold cross-validation."""
    if len(recs) < 8:
        return 4.0
    fold = rng.permutation(len(recs)) % 4
    best, best_lam = -np.inf, 4.0
    for lam in LAM_GRID:
        tot = 0.0
        for f in range(4):
            tr = ChoiceData([r for r, k in zip(recs, fold) if k != f], members, index)
            te = ChoiceData([r for r, k in zip(recs, fold) if k == f], members, index)
            eta, _ = fit_eta(tr, X, kind, lam, use_static, True)
            tot += (te.set_ll if kind == "set" else te.order_ll)(eta)[0]
        if tot > best:
            best, best_lam = tot, lam
    return best_lam


class ChannelChoice:
    """Set and order scores of every channel of one category."""

    def __init__(self, recs, members, index, X, use_static, use_roles, rng, theta_fixed=None):
        """Fit the channel choice model with optional static features and roles."""
        self.data = ChoiceData(recs, members, index)
        self.lam, self.eta, self.theta = {}, {}, {}
        for kind in ("set", "order"):
            lam = choose_lambda(recs, members, index, X, kind, use_static and theta_fixed is None, rng) if use_roles else 0.0
            tf = None if theta_fixed is None else theta_fixed[kind]
            self.eta[kind], self.theta[kind] = fit_eta(self.data, X, kind, lam, use_static, use_roles, tf)
            self.lam[kind] = lam


# ----------------------------------------------------------------------------
# Generative model with level 3
# ----------------------------------------------------------------------------

class ChannelModel(mm.MarkModel):
    """Mark model of levels 1 and 2 extended with the choice of the channels inside each group."""
    def __init__(self, recs, catalogue, scale, X, index, couple=True, choice=None, **kw):
        """Level 1 and level 2 mark model extended with channel choice inside each group."""
        super().__init__(recs, catalogue, scale, **kw)
        self.X, self.index, self.choice = X, index, choice
        self.couple = couple
        self.c_ng, self.rho_r, self.x_mean, self.x_sd = 0.0, self.rho, 0.0, 1.0
        if couple:
            self._fit_coupling(recs)

    def _fit_coupling(self, recs):
        """Fit the coupling between the number of touched groups and the incident duration."""
        zs, xs, inc = [], [], []
        for i, r in enumerate(recs):
            ng = sum(len(v["set"]) for v in r["l2"].values())
            for g, c in r["chan"].items():
                if g in self.lit_cdf:
                    cdf = self.lit_cdf[g]
                    lo = cdf[c["lit"] - 2] if c["lit"] > 1 else 0.0
                    zs.append(stats.norm.ppf(np.clip(0.5 * (lo + cdf[c["lit"] - 1]), 1e-6, 1 - 1e-6)))
                    xs.append(np.log(ng))
                    inc.append(i)
        if len(zs) < 10 or np.std(xs) == 0:
            return
        z, x, inc = np.array(zs), np.array(xs), np.array(inc)
        self.x_mean, self.x_sd = float(x.mean()), float(x.std())
        xs = (x - self.x_mean) / self.x_sd
        c = float(np.clip(np.mean((z - z.mean()) * xs), 0.0, 0.95))
        res = z - c * xs
        groups = [res[inc == i] for i in np.unique(inc)]
        groups = [g for g in groups if len(g) >= 2]
        rho_r = 0.0
        if len(groups) >= 5 and np.var(res) > 0:
            rho_r = 1.0 - np.mean([np.var(g, ddof=1) for g in groups]) / np.var(res)
        # rho_r is the share of the residual variance (1 - c^2) shared within
        # an incident.
        self.c_ng = c
        self.rho_r = float(np.clip(rho_r, 0.0, 0.95))

    def _cb_draw(self, w, k, rng):
        """Draw a size-k subset from the conditional Bernoulli law."""
        n = len(w)
        suf = np.zeros((n + 1, k + 1))
        suf[n, 0] = 1.0
        for j in range(n - 1, -1, -1):
            suf[j] = suf[j + 1]
            suf[j, 1:] += w[j] * suf[j + 1, :-1]
        out, need = [], k
        for j in range(n):
            if need == 0:
                break
            p = w[j] * suf[j + 1, need - 1] / suf[j, need]
            if rng.random() < p:
                out.append(j)
                need -= 1
        return out

    def _pl_order(self, w, rng):
        """Draw an order of the channels from a Plackett-Luce model with weights w."""
        left = list(range(len(w)))
        out = []
        while left:
            p = np.array([w[i] for i in left])
            j = left[rng.choice(len(left), p=p / p.sum())]
            out.append(j)
            left.remove(j)
        return out

    def sample(self, rng):
        """Draw one incident mark with groups, channels, order and duration."""
        logd, dur = np.nan, np.nan
        if self.has_d:
            dist, factor = mm.D_FAMILIES[self.d_family]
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
            l1[u] = mm.draw_delay(self.delay["l1"], logd, self.scale, limit, rng,
                                  extra=self.pair_off.get((s, u), 0.0))
        l2, g_on = {}, {}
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
            for g in members:
                if g == first:
                    g_on[g] = on
                else:
                    dd = mm.draw_delay(self.delay["l2"], logd, self.scale, max(limit - on, 1e-9), rng)
                    g_on[g] = on + dd
                    delays.append(dd)
            l2[u] = {"set": gset, "first": first, "delays": delays}
        ng = sum(len(v["set"]) for v in l2.values())
        xs = (np.log(ng) - self.x_mean) / self.x_sd if self.couple else 0.0
        z0 = rng.standard_normal()
        chan, lags, names_out = {}, [], {}
        for g in sorted(g_on):
            size = self.size[g]
            if size < 2:
                k = 1
            else:
                if self.couple:
                    rest = 1.0 - self.c_ng ** 2
                    zg = (self.c_ng * xs + np.sqrt(self.rho_r * rest) * z0
                          + np.sqrt((1.0 - self.rho_r) * rest) * rng.standard_normal())
                else:
                    zg = np.sqrt(self.rho) * z0 + np.sqrt(1 - self.rho) * rng.standard_normal()
                k = min(1 + int(np.searchsorted(self.lit_cdf[g], stats.norm.cdf(zg))), size)
            cd = sorted(mm.draw_delay(self.delay["l3"], logd, self.scale, max(limit - g_on[g], 1e-9), rng)
                        for _ in range(k - 1))
            chan[g] = {"lit": k, "delays": cd}
            mem = self.channels[g]
            if self.choice is None or size < 2:
                names = list(rng.choice(mem, size=k, replace=False))
            else:
                idx = np.array([self.index[c] for c in mem])
                ws = np.exp(self.choice.eta["set"][idx] - self.choice.eta["set"][idx].max())
                pick = self._cb_draw(ws, k, rng)
                wo = np.exp(self.choice.eta["order"][idx[pick]] - self.choice.eta["order"][idx[pick]].max())
                names = [mem[pick[j]] for j in self._pl_order(wo, rng)]
            seq = [(names[0], g_on[g])] + [(nm, g_on[g] + x) for nm, x in zip(names[1:], cd)]
            lags += seq
            names_out[g] = seq
        frac = []
        if self.has_d:
            for _ in lags:
                frac.append(1.0 if rng.random() < self.p_full else float(rng.beta(*self.beta_ab) * 0.95))
        return {"start": s, "l1": l1, "l2": l2, "chan": chan, "D": dur, "frac": frac, "lags": lags,
                "names": names_out}


# ----------------------------------------------------------------------------
# Channel-level comparison
# ----------------------------------------------------------------------------

def summary3(recs, chans):
    """Level 3 summary of a set of incidents: touch rates, co-occurrence and order ranks."""
    pos = {c: i for i, c in enumerate(chans)}
    n = len(chans)
    m = np.zeros((len(recs), n))
    first = np.zeros(n)
    rank_sum, rank_n = np.zeros(n), np.zeros(n)
    nch = np.zeros(len(recs))
    for i, r in enumerate(recs):
        lg = {}
        for c, v in r["lags"]:
            lg[c] = min(v, lg.get(c, np.inf))
        nch[i] = len(lg)
        cs = list(lg)
        v = np.array([lg[c] for c in cs])
        for c in cs:
            m[i, pos[c]] = 1
        t = [c for c, x in zip(cs, v) if x == v.min()]
        for c in t:
            first[pos[c]] += 1.0 / len(t)
        if len(cs) >= 2:
            rk = (stats.rankdata(v) - 1) / (len(cs) - 1)
            for c, x in zip(cs, rk):
                rank_sum[pos[c]] += x
                rank_n[pos[c]] += 1
    rank = np.where(rank_n > 0, rank_sum / np.maximum(rank_n, 1), np.nan)
    return {"nch": nch, "touch": m.mean(0), "pair": (m.T @ m) / len(recs), "first": first / len(recs),
            "rank": rank, "rank_n": rank_n}


def distances3(a, b):
    """Distances between two level 3 summaries."""
    iu = np.triu_indices(len(a["touch"]), 1)
    ok = (a["rank_n"] >= 3) & (b["rank_n"] >= 3)
    return {
        "Channels touched (Wasserstein)": stats.wasserstein_distance(a["nch"], b["nch"]),
        "Channel touch rate (mean absolute difference)": float(np.mean(np.abs(a["touch"] - b["touch"]))),
        "Channel pair co-occurrence (mean absolute difference)": float(np.mean(np.abs(a["pair"][iu] - b["pair"][iu]))),
        "First channel of the incident (total variation)": 0.5 * float(np.sum(np.abs(a["first"] - b["first"]))),
        "Mean position in the onset order (mean absolute difference)": float(np.mean(np.abs(a["rank"][ok] - b["rank"][ok]))) if ok.any() else np.nan,
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    """Fit and evaluate the level 3 model on every dataset and write the tables."""
    os.makedirs(OUT, exist_ok=True)
    ch = pd.read_csv(os.path.join(mm.MACRO, "channel_table.csv"))
    catalogue = pd.read_csv(os.path.join(mm.MACRO, "unit_catalogue.csv"))
    ch = ch[ch["Kind"] == "event"]
    recs = mm.build_records(ch, np.random.default_rng(7))
    add_names(recs, ch)
    feats = static_features(catalogue)
    spread = pd.read_csv(os.path.join(mm.MACRO, "spread.csv"))
    scales = spread.groupby("Dataset")["Time scale (s)"].first().to_dict()
    by = {}
    for r in recs:
        by.setdefault((r["Dataset"], r["Type"]), []).append(r)

    def setup(d):
        """Catalogue and features of one dataset."""
        cat = catalogue[catalogue["Dataset"] == d]
        fd = feats[feats["Dataset"] == d].reset_index(drop=True)
        index = {c: i for i, c in enumerate(fd["Channel"])}
        X = fd[FEATURES].values.astype(float) if d.startswith("ESA") else np.zeros((len(fd), 0))
        members = {g: sorted(c["Channel"].unique()) for g, c in cat.groupby("L2")}
        return cat, fd, index, X, members

    # Static coefficients of every ESA category on all its incidents, used for
    # the transfer variant.
    theta_full = {}
    for (d, t), rs in by.items():
        if not d.startswith("ESA"):
            continue
        cat, fd, index, X, members = setup(d)
        data = ChoiceData(rs, members, index)
        theta_full[(d, t)] = {k: fit_eta(data, X, k, 0.0, True, False)[1] for k in ("set", "order")}
    write_csv(pd.DataFrame([{"Dataset": d, "Type": t, "Model": k, **dict(zip(FEATURES, v[k]))}
                            for (d, t), v in theta_full.items() for k in ("set", "order")]),
              "static_coefficients.csv")

    cond_rows, gen_rows, fit_rows = [], [], []
    for (d, t), rs in by.items():
        if len(rs) < 25 or d == "ALFA":
            continue
        cat, fd, index, X, members = setup(d)
        chans = list(fd["Channel"])
        esa = d.startswith("ESA")
        for split, tr, te in mm.splits(rs, d):
            rng = np.random.default_rng(5)
            te_data = ChoiceData(te, members, index)
            variants = {"channels at random": None,
                        "channel roles": ChannelChoice(tr, members, index, X, False, True, rng)}
            if esa:
                variants["static features only"] = ChannelChoice(tr, members, index, X, True, False, rng)
                others = [v for k, v in theta_full.items() if k != (d, t)]
                tf = {k: np.median([v[k] for v in others], axis=0) for k in ("set", "order")}
                variants["static features, coefficients from the other ESA categories"] = \
                    ChannelChoice(tr, members, index, X, True, False, rng, theta_fixed=tf)
                variants["channel roles and static features"] = ChannelChoice(tr, members, index, X, True, True, rng)
            for name, chc in variants.items():
                eta_s = np.zeros(len(chans)) if chc is None else chc.eta["set"]
                eta_o = np.zeros(len(chans)) if chc is None else chc.eta["order"]
                ls, lo = te_data.set_ll(eta_s)[0], te_data.order_ll(eta_o)[0]
                cond_rows.append({"Dataset": d, "Type": t, "Split": split, "Variant": name,
                                  "Held-out lit groups": te_data.n_obs("set"),
                                  "Mean log probability of the channel set": ls / max(te_data.n_obs("set"), 1),
                                  "Held-out ordering steps": te_data.n_obs("order"),
                                  "Mean log probability of the next channel": lo / max(te_data.n_obs("order"), 1),
                                  "Shrinkage (set)": np.nan if chc is None else chc.lam["set"],
                                  "Shrinkage (order)": np.nan if chc is None else chc.lam["order"]})
            # Generative test.
            s_te = summary3(te, chans)
            gen_rows.append({"Dataset": d, "Type": t, "Split": split,
                             "Variant": "training incidents (real against real)",
                             **distances3(summary3(tr, chans), s_te)})
            best = variants["channel roles and static features"] if esa else variants["channel roles"]
            gvars = (("level 2: channels at random, no breadth coupling", False, None),
                     ("breadth coupling, channels at random", True, None),
                     ("level 3: breadth coupling and channel roles", True, best))
            for name, couple, chc in gvars:
                m = ChannelModel(tr, cat, scales[d], X, index, couple=couple, choice=chc)
                g_rng = np.random.default_rng(11)
                gen = [m.sample(g_rng) for _ in range(N_GEN)]
                gen_rows.append({"Dataset": d, "Type": t, "Split": split, "Variant": name,
                                 **distances3(summary3(gen, chans), s_te)})
                if name.startswith("level 3"):
                    fit_rows.append({"Dataset": d, "Type": t, "Split": split, "Rho (level 2)": m.rho,
                                     "Breadth slope on log groups": m.c_ng, "Residual rho": m.rho_r})
            print(d, t, split, "done", flush=True)

    cond = pd.DataFrame(cond_rows)
    gen = pd.DataFrame(gen_rows)
    write_csv(cond, "heldout_choice.csv")
    write_csv(gen, "heldout_channels.csv")
    write_csv(pd.DataFrame(fit_rows), "breadth_coupling.csv")
    num = [c for c in cond.columns if c not in ("Dataset", "Type", "Split", "Variant")]
    cond_m = cond.groupby(["Dataset", "Type", "Variant"], sort=False)[num].mean().reset_index()
    write_csv(cond_m, "heldout_choice_mean.csv")
    num = [c for c in gen.columns if c not in ("Dataset", "Type", "Split", "Variant")]
    gen_m = gen.groupby(["Dataset", "Type", "Variant"], sort=False)[num].mean().reset_index()
    write_csv(gen_m, "heldout_channels_mean.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(cond_m.to_string())
    print(gen_m.to_string())


if __name__ == "__main__":
    main()
