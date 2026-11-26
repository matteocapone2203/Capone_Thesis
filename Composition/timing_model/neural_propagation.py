"""
Neural propagation model for ESA incidents: which channels an incident touches, which channel starts
first, how late the other channels start and how long each channel stays anomalous.

Given the category and the rare-telecommand state of an incident (the output of the timing models),
four parts are modelled in sequence:
  set        the channel set; masked autoregressive network over channel inclusion (5 networks, each
             with its own random channel order, averaged in probability)
  lead       the channel that starts first, as a softmax over the members of the set
  lag        the start delay of every other channel, as a categorical over bins of log(1 + seconds);
             bin 0 holds the channels starting together with the lead
  duration   the anomalous duration on each channel, bins of log(1 + seconds)
Every part is compared with the counting models it would replace, on the same discrete outcomes:
  set        independent channels per category (Bernoulli); resampling of training sets with a
             Bernoulli back-off (weight alpha chosen on validation); the same resampling with the
             network as back-off. Pure resampling, as used by the statistical timing model, gives
             zero probability to every test set not seen in training; its share is reported.
  lead       uniform over the set; per-channel lead frequency
  lag        per-category histogram; per-channel histogram with back-off to the category (beta on
             validation)
  duration   as lag
Split as for the timing models: fit on incidents before 60% of the timeline, validation 60%-70%
(early stopping, alpha, beta), refit on the first 70%, test on the last 30%.

Generation check: for every test incident (real category and telecommand state) a full propagation is
drawn 20 times from (i) whole training incidents (the statistical timing model), (ii) the network chain,
(iii) resampling with network back-off. Metrics against the real test incidents: share of sets seen in
training, share of real test-only sets reproduced, set size, channel-pair co-occurrence, lead channel
frequencies, lag and duration distributions.

Outputs: neural_propagation\\ and figures\\fig_neural_propagation.png.
Run: python neural_propagation.py   (EXP44_CPU is implied: the model runs on 4 CPU threads)
"""
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
from scipy.stats import wasserstein_distance

import hawkes_model as hm

torch.set_num_threads(4)
OUT = os.path.join(hm.HERE, "neural_propagation")
SEEDS = (0, 1, 2, 3, 4)
VAL_SHARE = 0.6
LAG_W, LAG_NB = 0.25, 58
DUR_W, DUR_NB = 0.25, 64
N_GEN = 20
ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
BETAS = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
MAX_EPOCHS, PATIENCE, EVAL_EVERY = 4000, 300, 10
LR, WD = 3e-3, 1e-4
HID = 64


# ---------------------------------------------------------------- data
def prepare(M):
    """Channels and incident rows of one mission with set, lead channel, lags and durations."""
    inc, ch = M["inc"], M["ch"]
    chans = sorted(ch.Channel.unique(), key=lambda s: int(s.split("_")[1]))
    cidx = {c: i for i, c in enumerate(chans)}
    t_val = M["t0"] + VAL_SHARE * (M["t1"] - M["t0"])
    groups = {i: d.groupby("Channel").agg(lag=("lag", "min"), dur=("dur", "sum")).reset_index()
              for i, d in ch.groupby("ID")}
    rows = []
    for r in inc.itertuples():
        d = groups.get(r.ID)
        if d is None or d.empty:
            continue
        part = "train" if r.t < t_val else ("val" if r.t < M["cut"] else "test")
        idx = np.array([cidx[c] for c in d.Channel])
        lag = d["lag"].to_numpy(float)
        lag = lag - lag.min()
        o = np.argsort(idx)
        idx, lag, dur = idx[o], lag[o], d["dur"].to_numpy(float)[o]
        leads = lag < 1.0
        lead = int(np.flatnonzero(leads)[0])
        rows.append(dict(ID=r.ID, t=r.t, k=int(r.k), z=int(r.z), part=part, ch=idx, lag=lag, dur=dur,
                         leads=leads, lead=lead, key=tuple(idx)))
    return chans, rows


def lag_bin(v):
    """Bin of a delay on a logarithmic scale; bin zero holds zero delays."""
    v = np.asarray(v, float)
    return np.where(v < 1.0, 0, np.clip(1 + np.floor(np.log1p(v) / LAG_W), 1, LAG_NB - 1)).astype(int)


def dur_bin(v):
    """Bin of a duration on a logarithmic scale."""
    return np.clip(np.floor(np.log1p(np.asarray(v, float)) / DUR_W), 0, DUR_NB - 1).astype(int)


def lag_from_bin(b, rng):
    """Delay drawn uniformly inside its bin."""
    b = np.asarray(b)
    v = np.expm1((b - 1 + rng.random(len(b))) * LAG_W)
    return np.where(b == 0, 0.0, v)


def dur_from_bin(b, rng):
    """Duration drawn uniformly inside its bin."""
    return np.expm1((np.asarray(b) + rng.random(len(b))) * DUR_W)


def ctx_np(rows, J):
    """Context vector of incident type and telecommand state."""
    k = np.array([r["k"] for r in rows])
    z = np.array([r["z"] for r in rows], float)
    return np.concatenate([np.eye(J)[k], z[:, None]], 1).astype(np.float32)


def set_matrix(rows, C):
    """Binary matrix of the channels touched by each incident."""
    X = np.zeros((len(rows), C), np.float32)
    for i, r in enumerate(rows):
        X[i, r["ch"]] = 1.0
    return X


def T(a, dt=torch.float32):
    """Tensor of the given type."""
    return torch.as_tensor(np.asarray(a), dtype=dt)


# ---------------------------------------------------------------- counting models
class Bernoulli:
    """Reference propagation model with an independent touch probability for each channel."""
    def __init__(self, rows, J, C):
        """Independent channel model: smoothed touch rate of each channel per type."""
        X, k = set_matrix(rows, C), np.array([r["k"] for r in rows])
        self.p = np.array([(X[k == j].sum(0) + 0.5) / ((k == j).sum() + 1.0) for j in range(J)])

    def logp(self, rows, C):
        """Log probability of the channel sets under the independent model."""
        X = set_matrix(rows, C)
        P = self.p[[r["k"] for r in rows]]
        return (X * np.log(P) + (1 - X) * np.log1p(-P)).sum(1)


class Resampling:
    """Training sets per (category, telecommand state), or per category when fewer than 3."""

    def __init__(self, rows):
        """Pool of the training incidents per type and telecommand state."""
        self.pool = {}
        for r in rows:
            self.pool.setdefault((r["k"], r["z"]), []).append(r)
            self.pool.setdefault((r["k"], None), []).append(r)
        self.cnt = {p: Counter(r["key"] for r in v) for p, v in self.pool.items()}

    def which(self, r):
        """Pool key of an incident, without the telecommand state when its pool is too small."""
        p = (r["k"], r["z"])
        return p if len(self.pool.get(p, [])) >= 3 else (r["k"], None)

    def logp(self, rows, backoff, alpha):
        """Log probability under the pool model mixed with the back-off model."""
        out = np.empty(len(rows))
        for i, r in enumerate(rows):
            p = self.which(r)
            n, N = self.cnt[p][r["key"]], len(self.pool[p])
            b = np.log(alpha) + backoff[i]
            out[i] = (np.logaddexp(np.log(n), b) if n else b) - np.log(N + alpha)
        return out

    def weight(self, r, alpha):
        """Weight of the pool model, growing with the pool size."""
        N = len(self.pool[self.which(r)])
        return N / (N + alpha)

    def draw(self, r, rng):
        """Draw one training incident from the pool of the given incident."""
        v = self.pool[self.which(r)]
        return v[rng.integers(len(v))]


def hist_models(items, nb, J):
    """Per-category histogram and per-channel counts for binned outcomes (items: k, c, bin)."""
    H = np.full((J, nb), 0.5)
    np.add.at(H, (items["k"], items["bin"]), 1.0)
    Pk = H / H.sum(1, keepdims=True)
    Cc = {}
    for c, b in zip(items["c"], items["bin"]):
        Cc.setdefault(int(c), np.zeros(nb))[b] += 1
    return Pk, Cc


def hist_logp(items, Pk, Cc, beta=None):
    """Log probability of binned values under a smoothed histogram."""
    pk = Pk[items["k"], items["bin"]]
    if beta is None:
        return np.log(pk)
    out = np.empty(len(pk))
    for i, (c, b) in enumerate(zip(items["c"], items["bin"])):
        cc = Cc.get(int(c))
        n, N = (cc[b], cc.sum()) if cc is not None else (0.0, 0.0)
        out[i] = np.log((n + beta * pk[i]) / (N + beta))
    return out


def items_of(rows, what):
    """One item per channel of every incident: lag items exclude the designated lead."""
    k, c, b, lead, ssize, z, lagv, islead, inc = [], [], [], [], [], [], [], [], []
    for n, r in enumerate(rows):
        for j, ch in enumerate(r["ch"]):
            if what == "lag" and j == r["lead"]:
                continue
            k.append(r["k"]), c.append(ch), z.append(r["z"]), ssize.append(len(r["ch"])), inc.append(n)
            lead.append(r["ch"][r["lead"]]), islead.append(float(j == r["lead"]))
            lagv.append(np.log1p(r["lag"][j]) / 14.0)
            b.append(lag_bin(r["lag"][j]) if what == "lag" else dur_bin(r["dur"][j]))
    return {key: np.array(v) for key, v in dict(k=k, c=c, bin=b, lead=lead, ssize=ssize, z=z, lagv=lagv,
                                                  islead=islead, inc=inc).items()}


# ---------------------------------------------------------------- networks
class MADE(torch.nn.Module):
    """Masked autoregressive model of the set of channels touched by an incident."""
    def __init__(self, C, ctx, seed, base):
        """Masked autoregressive network over the channels of an incident, in a random order."""
        super().__init__()
        rng = np.random.default_rng(seed)
        self.perm = T(rng.permutation(C), torch.long)
        deg_in = np.arange(1, C + 1)
        deg_h = rng.integers(1, max(C, 2), size=HID)
        self.register_buffer("m1", T((deg_h[:, None] >= deg_in[None, :]).astype(np.float32)))
        self.register_buffer("m2", T((deg_in[:, None] > deg_h[None, :]).astype(np.float32)))
        self.l1, self.l2 = torch.nn.Linear(C, HID), torch.nn.Linear(HID, C)
        self.c1, self.c2 = torch.nn.Linear(ctx, HID), torch.nn.Linear(ctx, C, bias=False)
        with torch.no_grad():
            self.l2.weight.mul_(0.1)
            self.l2.bias.copy_(T(base)[self.perm])

    def logits(self, Xp, c):
        """Logits of the masked network given the permuted set and the context."""
        h = torch.tanh(torch.nn.functional.linear(Xp, self.l1.weight * self.m1, self.l1.bias) + self.c1(c))
        return torch.nn.functional.linear(h, self.l2.weight * self.m2, self.l2.bias) + self.c2(c)

    def logp(self, X, c):
        """Log probability of the channel sets under the masked network."""
        Xp = X[:, self.perm]
        return -torch.nn.functional.binary_cross_entropy_with_logits(self.logits(Xp, c), Xp, reduction="none").sum(1)

    @torch.no_grad()
    def sample(self, c, rng):
        """Draw one channel set, one channel at a time."""
        C = len(self.perm)
        Xp = torch.zeros(1, C)
        for d in range(C):
            p = torch.sigmoid(self.logits(Xp, c[None]))[0, d].item()
            Xp[0, d] = float(rng.random() < p)
        X = torch.zeros(C)
        X[self.perm] = Xp[0]
        return np.flatnonzero(X.numpy())


class Lead(torch.nn.Module):
    """Model of the lead channel of an incident, given the set of touched channels."""
    def __init__(self, C, ctx, E=8, H=32):
        """Network that chooses the lead channel inside the touched set."""
        super().__init__()
        self.emb = torch.nn.Embedding(C, E)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(2 * E + ctx, H), torch.nn.Tanh(), torch.nn.Linear(H, 1))

    def logp_all(self, S, c):
        """Log probabilities of every channel as lead channel."""
        e = self.emb.weight
        B, C = S.shape
        sm = S @ e / S.sum(1, keepdim=True)
        x = torch.cat([e[None].expand(B, C, -1), sm[:, None].expand(B, C, -1), c[:, None].expand(B, C, -1)], 2)
        s = self.mlp(x).squeeze(-1).masked_fill(S == 0, -1e9)
        return torch.log_softmax(s, 1)

    def logp(self, S, F, c):
        """Log probability of the lead channel restricted to the touched set."""
        return torch.logsumexp(self.logp_all(S, c).masked_fill(F == 0, -1e9), 1)


class Binned(torch.nn.Module):
    """Categorical over bins for one channel of an incident (lag or duration)."""

    def __init__(self, C, ctx, nb, E=8, H=32):
        """Network that gives the delay bin of each touched channel."""
        super().__init__()
        self.emb = torch.nn.Embedding(C, E)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(3 * E + ctx + 3, H), torch.nn.Tanh(), torch.nn.Linear(H, nb))

    def logp_all(self, d):
        """Log probabilities of the delay bins of every touched channel."""
        e = self.emb.weight
        sm = d["S"] @ e / d["S"].sum(1, keepdim=True)
        x = torch.cat([e[d["c"]], e[d["lead"]], sm[d["inc"]], d["ctx"][d["inc"]],
                       torch.log(d["ssize"])[:, None] / 4, d["islead"][:, None], d["lagv"][:, None]], 1)
        return torch.log_softmax(self.mlp(x), 1)

    def logp(self, d):
        """Log probability of the observed delay bins."""
        return self.logp_all(d).gather(1, d["bin"][:, None])[:, 0]


def tensors(rows, J, C, what=None):
    """Tensors of the incident rows used by the networks."""
    d = dict(X=T(set_matrix(rows, C)), ctx=T(ctx_np(rows, J)))
    F = np.zeros((len(rows), C), np.float32)
    for i, r in enumerate(rows):
        F[i, r["ch"][r["leads"]]] = 1.0
    d["F"] = T(F)
    d["S"] = d["X"]
    if what:
        it = items_of(rows, what)
        d.update(c=T(it["c"], torch.long), lead=T(it["lead"], torch.long), inc=T(it["inc"], torch.long),
                 ssize=T(it["ssize"]), islead=T(it["islead"]), lagv=T(it["lagv"]) * (what == "dur"),
                 bin=T(it["bin"], torch.long))
    return d


def fit_nn(make, loss, tr, va, trva, seed):
    """Train one network with early stopping on the validation part."""
    torch.manual_seed(seed)
    m = make(seed)
    opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
    best, best_ep = np.inf, EVAL_EVERY
    for ep in range(1, MAX_EPOCHS + 1):
        opt.zero_grad()
        loss(m, tr).backward()
        opt.step()
        if ep % EVAL_EVERY == 0:
            with torch.no_grad():
                lv = float(loss(m, va))
            if lv < best:
                best, best_ep = lv, ep
            elif ep - best_ep > PATIENCE:
                break
    torch.manual_seed(seed)
    m = make(seed)
    opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
    for _ in range(best_ep):
        opt.zero_grad()
        loss(m, trva).backward()
        opt.step()
    m.eval()
    return m, best_ep


def ens(logps):
    """Log probability of an ensemble as the mean of the member probabilities."""
    L = np.stack(logps)
    return np.logaddexp.reduce(L, 0) - np.log(len(L))


# ---------------------------------------------------------------- one mission
def mission(M, log):
    """Fit and test every propagation model on one mission."""
    chans, rows = prepare(M)
    J, C = len(M["types"]), len(chans)
    tr = [r for r in rows if r["part"] == "train"]
    va = [r for r in rows if r["part"] == "val"]
    trva = tr + va
    te = [r for r in rows if r["part"] == "test"]
    log(f"M{M['m']}: {C} channels, incidents train {len(tr)}, validation {len(va)}, test {len(te)}")
    res = []

    def add(part, model, lp, n_inc, note=""):
        """Append the test log likelihood of one model and part."""
        res.append(dict(mission=M["m"], part=part, model=model, test_loglik=float(np.sum(lp)), items=len(lp),
                        loglik_per_item=float(np.mean(lp)), loglik_per_incident=float(np.sum(lp) / n_inc), note=note))

    # Set.
    bern_tr, bern_all = Bernoulli(tr, J, C), Bernoulli(trva, J, C)
    rs_tr, rs_all = Resampling(tr), Resampling(trva)
    alpha_b = max(ALPHAS, key=lambda a: rs_tr.logp(va, bern_tr.logp(va, C), a).sum())
    D = {p: tensors(v, J, C) for p, v in (("tr", tr), ("va", va), ("trva", trva), ("te", te))}
    base = np.log((D["trva"]["X"].numpy().mean(0) + 0.01) / (1.01 - D["trva"]["X"].numpy().mean(0)))
    made_loss = lambda m, d: -m.logp(d["X"], d["ctx"]).mean()
    mades, lp_val, lp_te, eps = [], [], [], []
    for s in SEEDS:
        # Validation probabilities for alpha come from networks fitted on the training part only.
        torch.manual_seed(s)
        m0, ep = fit_nn(lambda sd: MADE(C, J + 1, sd, base), made_loss, D["tr"], D["va"], D["tr"], s)
        with torch.no_grad():
            lp_val.append(m0.logp(D["va"]["X"], D["va"]["ctx"]).numpy())
        m, _ = fit_nn(lambda sd: MADE(C, J + 1, sd, base), made_loss, D["tr"], D["va"], D["trva"], s)
        with torch.no_grad():
            lp_te.append(m.logp(D["te"]["X"], D["te"]["ctx"]).numpy())
        mades.append(m)
        eps.append(ep)
    nn_val, nn_te = ens(lp_val), ens(lp_te)
    alpha_n = max(ALPHAS, key=lambda a: rs_tr.logp(va, nn_val, a).sum())
    seen = np.array([rs_all.cnt[rs_all.which(r)][r["key"]] > 0 for r in te])
    n_te = len(te)
    add("set", "Independent channels per category", bern_all.logp(te, C), n_te)
    add("set", "Resampling, independent-channel back-off", rs_all.logp(te, bern_all.logp(te, C), alpha_b), n_te,
        f"alpha {alpha_b}")
    add("set", "Network", nn_te, n_te, f"epochs {eps}")
    add("set", "Resampling, network back-off", rs_all.logp(te, nn_te, alpha_n), n_te, f"alpha {alpha_n}")
    add("set", "Resampling only (seen sets)", np.where(seen, rs_all.logp(te, bern_all.logp(te, C), 1e-9), np.nan)[seen],
        int(seen.sum()), f"{100 * seen.mean():.0f}% of test sets seen in training; others have zero probability")
    log(f"  set done (alpha {alpha_b}, {alpha_n}; seen {seen.mean():.2f})")

    # Lead.
    first_cnt, app_cnt = np.zeros(C), np.zeros(C)
    for r in trva:
        np.add.at(first_cnt, r["ch"][r["leads"]], 1)
        np.add.at(app_cnt, r["ch"], 1)
    score = (first_cnt + 0.5) / (app_cnt + 1.0)
    lp_u = np.array([np.log(r["leads"].sum() / len(r["ch"])) for r in te])
    lp_f = np.array([np.log(score[r["ch"][r["leads"]]].sum() / score[r["ch"]].sum()) for r in te])
    lead_loss = lambda m, d: -m.logp(d["S"], d["F"], d["ctx"]).mean()
    leads, lps = [], []
    for s in SEEDS:
        m, _ = fit_nn(lambda sd: Lead(C, J + 1), lead_loss, D["tr"], D["va"], D["trva"], s)
        with torch.no_grad():
            lps.append(m.logp(D["te"]["S"], D["te"]["F"], D["te"]["ctx"]).numpy())
        leads.append(m)
    add("lead", "Uniform over the set", lp_u, n_te)
    add("lead", "Per-channel lead frequency", lp_f, n_te)
    add("lead", "Network", ens(lps), n_te)
    log("  lead done")

    # Lag and duration.
    nets = {}
    for what, nb in (("lag", LAG_NB), ("dur", DUR_NB)):
        I = {p: items_of(v, what) for p, v in (("tr", tr), ("va", va), ("trva", trva), ("te", te))}
        if len(I["tr"]["bin"]) < 30 or len(I["te"]["bin"]) == 0:
            log(f"  {what}: too few items, skipped")
            continue
        Pk_tr, Cc_tr = hist_models(I["tr"], nb, J)
        beta = max(BETAS, key=lambda b: hist_logp(I["va"], Pk_tr, Cc_tr, b).sum())
        Pk, Cc = hist_models(I["trva"], nb, J)
        Dw = {p: tensors(v, J, C, what) for p, v in (("tr", tr), ("va", va), ("trva", trva), ("te", te))}
        bl = lambda m, d: -m.logp(d).mean()
        ms, lps = [], []
        for s in SEEDS:
            m, _ = fit_nn(lambda sd: Binned(C, J + 1, nb), bl, Dw["tr"], Dw["va"], Dw["trva"], s)
            with torch.no_grad():
                lps.append(m.logp(Dw["te"]).numpy())
            ms.append(m)
        nets[what] = ms
        name = "lag" if what == "lag" else "duration"
        n_items = len(I["te"]["bin"])
        add(name, "Per-category histogram", hist_logp(I["te"], Pk, Cc), n_te)
        add(name, "Per-channel histogram, category back-off", hist_logp(I["te"], Pk, Cc, beta), n_te, f"beta {beta}")
        add(name, "Network", ens(lps), n_te)
        nets[what + "_hist"] = (Pk, Cc, beta)
        log(f"  {what} done ({n_items} test items)")
    R = pd.DataFrame(res)

    # Generation check.
    gen = generation(M, chans, J, C, trva, te, rs_all, alpha_n, mades, leads, nets)
    return R, gen


# ---------------------------------------------------------------- generation
@torch.no_grad()
def chain(r, J, C, mades, leads, nets, rng):
    """Draw one incident: channel set, lead channel and delays."""
    c = T(ctx_np([r], J))[0]
    s = np.array([], int)
    for _ in range(20):
        s = mades[rng.integers(len(mades))].sample(c, rng)
        if len(s):
            break
    if not len(s):
        s = np.array([int(rng.integers(C))])
    S = torch.zeros(1, C)
    S[0, s] = 1.0
    p = np.exp(leads[rng.integers(len(leads))].logp_all(S, c[None])[0].numpy()[s])
    lead_j = int(rng.choice(len(s), p=p / p.sum()))
    g = dict(k=r["k"], z=r["z"], ch=s, leads=np.zeros(len(s), bool), lead=lead_j, lag=np.zeros(len(s)),
             dur=np.zeros(len(s)), key=tuple(s))
    g["leads"][lead_j] = True
    for what in ("lag", "dur"):
        d = tensors([g], J, C, what)
        if what in nets:
            pr = np.exp(nets[what][rng.integers(len(nets[what]))].logp_all(d).numpy())
            b = np.array([rng.choice(pr.shape[1], p=q / q.sum()) for q in pr])
        else:
            b = np.zeros(len(d["bin"]), int)
        if what == "lag":
            v = lag_from_bin(b, rng)
            g["lag"][np.arange(len(s)) != lead_j] = v
            g["leads"] = g["lag"] < 1.0
        else:
            g["dur"] = dur_from_bin(b, rng)
    return g


def metrics(gens, real, train_keys, test_only, C):
    """Metrics of a set of generated incidents against the real ones."""
    X = set_matrix(gens, C)
    Xr = set_matrix(real, C)
    iu = np.triu_indices(C, 1)
    pair = (X.T @ X / len(X))[iu]
    pair_r = (Xr.T @ Xr / len(Xr))[iu]
    lead = np.zeros(C)
    lead_r = np.zeros(C)
    for g in gens:
        lead[g["ch"][g["leads"]]] += 1
    for g in real:
        lead_r[g["ch"][g["leads"]]] += 1
    lag = np.concatenate([np.log1p(g["lag"][~g["leads"]]) for g in gens] + [np.zeros(0)])
    lag_r = np.concatenate([np.log1p(g["lag"][~g["leads"]]) for g in real] + [np.zeros(0)])
    keys = {g["key"] for g in gens}
    return dict(sets_seen_in_training=float(np.mean([g["key"] in train_keys for g in gens])),
                test_only_sets_reproduced=float(np.mean([k in keys for k in test_only])) if test_only else np.nan,
                set_size_median=float(np.median([len(g["ch"]) for g in gens])),
                set_size_w1=wasserstein_distance([len(g["ch"]) for g in gens], [len(g["ch"]) for g in real]),
                pair_cooccurrence_corr=float(np.corrcoef(pair, pair_r)[0, 1]) if pair.std() > 0 else np.nan,
                lead_frequency_corr=float(np.corrcoef(lead, lead_r)[0, 1]) if lead.std() > 0 else np.nan,
                later_share_lag0=float(np.mean(lag == 0)) if len(lag) else np.nan,
                lag_w1_log=wasserstein_distance(lag, lag_r) if len(lag) and len(lag_r) else np.nan,
                duration_w1_log=wasserstein_distance(np.concatenate([np.log1p(g["dur"]) for g in gens]),
                                                     np.concatenate([np.log1p(g["dur"]) for g in real])))


def generation(M, chans, J, C, trva, te, rs, alpha, mades, leads, nets):
    """Generate incidents with every model and compare them with the test part."""
    train_keys = {r["key"] for r in trva}
    test_only = sorted({r["key"] for r in te} - train_keys)
    rows = [dict(mission=M["m"], source="Real, last 30%", run=0, **metrics(te, te, train_keys, test_only, C)),
            dict(mission=M["m"], source="Real, first 70%", run=0, **metrics(trva, te, train_keys, test_only, C))]
    for run in range(N_GEN):
        rng = np.random.default_rng(1000 * M["m"] + run)
        g_rs = [rs.draw(r, rng) for r in te]
        g_nn = [chain(r, J, C, mades, leads, nets, rng) for r in te]
        g_mx = [rs.draw(r, rng) if rng.random() < rs.weight(r, alpha) else chain(r, J, C, mades, leads, nets, rng)
                for r in te]
        for name, g in (("Whole training incidents", g_rs), ("Network chain", g_nn),
                        ("Training incidents, network back-off", g_mx)):
            rows.append(dict(mission=M["m"], source=name, run=run, **metrics(g, te, train_keys, test_only, C)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    """Run every mission and write the tables."""
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "run_log.txt"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    Rs, Gs = [], []
    for m in hm.MISSIONS:
        R, G = mission(hm.load_mission(m), log)
        Rs.append(R)
        Gs.append(G)
        log(f"M{m} done at {time.time() - t0:.0f} s")
    R, G = pd.concat(Rs, ignore_index=True), pd.concat(Gs, ignore_index=True)
    R.to_csv(os.path.join(OUT, "test_likelihood.csv"), index=False, encoding="utf-8")
    G.to_csv(os.path.join(OUT, "generation_runs.csv"), index=False, encoding="utf-8")
    cols = [c for c in G.columns if c not in ("mission", "source", "run")]
    S = G.groupby(["mission", "source"], sort=False)[cols].median().reset_index()
    S.to_csv(os.path.join(OUT, "generation_summary.csv"), index=False, encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        log(R.round(3).to_string())
        log(S.round(3).to_string())
    plot()
    log(f"done in {time.time() - t0:.0f} s")
    logf.close()


def plot():
    """Figures of the propagation results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R = pd.read_csv(os.path.join(OUT, "test_likelihood.csv"))
    S = pd.read_csv(os.path.join(OUT, "generation_summary.csv"))
    parts = [("set", ["Independent channels per category", "Resampling, independent-channel back-off",
                      "Network", "Resampling, network back-off"]),
             ("lead", ["Uniform over the set", "Per-channel lead frequency", "Network"]),
             ("lag", ["Per-category histogram", "Per-channel histogram, category back-off", "Network"]),
             ("duration", ["Per-category histogram", "Per-channel histogram, category back-off", "Network"])]
    titles = {"set": "Channel set", "lead": "First channel", "lag": "Start delay of the other channels",
              "duration": "Duration on each channel"}
    colors = ["#999999", "#56B4E9", "#D55E00", "#0072B2"]
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.8), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.2]))
    for a, (part, models) in zip(ax[:4], parts):
        r = R[R.part == part]
        w = 0.8 / len(models)
        for i, mdl in enumerate(models):
            v = [r[(r.mission == m) & (r.model == mdl)].loglik_per_incident for m in hm.MISSIONS]
            v = [x.item() if len(x) else np.nan for x in v]
            a.bar(np.arange(3) + (i - (len(models) - 1) / 2) * w, v, w * 0.9,
                  color=colors[i] if part == "set" else ["#999999", "#56B4E9", "#D55E00"][i], label=mdl)
        a.set_xticks(range(3))
        a.set_xticklabels([f"M. {m}" for m in hm.MISSIONS])
        a.set_title(titles[part], fontsize=10)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax[0].set_ylabel("Test log-likelihood per incident (nats)")
    a = ax[4]
    srcs = [("Whole training incidents", "s", "#56B4E9"), ("Network chain", "o", "#D55E00"),
            ("Training incidents, network back-off", "D", "#0072B2"), ("Real, last 30%", "*", "#000000")]
    for i, m in enumerate(hm.MISSIONS):
        for name, mk, col in srcs:
            v = S[(S.mission == m) & (S.source == name)].sets_seen_in_training
            if len(v):
                a.scatter(v.item(), i, marker=mk, color=col, s=110 if mk == "*" else 50, zorder=3,
                          label=name if i == 0 else None)
    a.set_yticks(range(3))
    a.set_yticklabels([f"Mission {m}" for m in hm.MISSIONS])
    a.invert_yaxis()
    a.set_xlabel("Share of generated channel sets\nalready seen in training")
    a.set_title("Novelty of generated sets", fontsize=10)
    a.grid(axis="x", color="#EEEEEE")
    a.spines[["top", "right"]].set_visible(False)
    a.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.savefig(os.path.join(hm.FIG, "fig_neural_propagation.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot()
    else:
        main()
