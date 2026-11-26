"""
Two further neural point processes for ESA incident timing, on the protocol of neural_tpp.py
(fit on the first 70% of each mission timeline, number of epochs chosen on the 60%-70% slice, test on
the last 30%, simulation with channel sets drawn from training incidents).

Intensity-free model. A GRU reads the incident history as in neural_tpp.py. After the n-th distinct
onset time the gap to the next incident has a log-normal mixture density f_n (8 components) and the
category has probabilities p_n(j), both functions of the GRU state only. The implied intensity is

    lambda_j(s) = f_n(s - t_n) / S_n(s - t_n) * p_n(j)

so the log-likelihood is computed exactly (log hazard at incidents, log survival over the gaps) and
the grid quantities used for the scores and the simulation are the same as for the intensity models.
The rare-telecommand indicator can enter only through the incident at which it is read, since the gap
density is fixed at the previous incident.

Transformer intensity model. The GRU of neural_tpp.py is replaced by a causal Transformer encoder
(2 layers, 4 heads, width 32) over the same incident features plus a sinusoidal encoding of the onset
time; the intensity head is the same as in neural_tpp.py. In simulation the encoder is recomputed on
the whole history after every simulated incident.

Outputs: neural_tpp_variants\\ and figures\\fig_neural_tpp_variants.png.
Run: python neural_tpp_variants.py   (NTPP_SMOKE=1 for a short check)
"""
import math
import os
import time

import numpy as np
import pandas as pd
import torch

import hawkes_model as hm
import neural_tpp as nt

OUT = os.path.join(hm.HERE, "neural_tpp_variants")
DEV = nt.DEV
SEEDS = nt.SEEDS
N_COMP = 8
TF_WIDTH = 32
TF_HEADS = 4
TF_LAYERS = 2
TF_FREQ = 8


# ---------------------------------------------------------------- intensity-free model
class IntensityFree(torch.nn.Module):
    """Intensity-free neural point process with a log-normal mixture for the waiting times."""
    def __init__(self, J, use_tc, med_gap):
        """Recurrent point process with a log-normal mixture for the time to the next incident."""
        super().__init__()
        self.J, self.use_tc = J, float(use_tc)
        self.gru = torch.nn.GRU(J + 3, nt.HIDDEN, batch_first=True)
        self.head = torch.nn.Sequential(torch.nn.Linear(nt.HIDDEN, nt.MLP_WIDTH), torch.nn.Tanh(),
                                        torch.nn.Linear(nt.MLP_WIDTH, 3 * N_COMP + J))
        with torch.no_grad():
            self.head[2].weight.mul_(0.1)
            b = torch.zeros(3 * N_COMP + J)
            b[N_COMP:2 * N_COMP] = float(np.log(med_gap)) + torch.linspace(-4.0, 4.0, N_COMP)
            self.head[2].bias.copy_(b)
        self.register_buffer("c", torch.zeros(1, J))

    inputs = nt.NTPP.inputs

    def states(self, x):
        """Hidden states after each event, with a zero state before the first one."""
        h, _ = self.gru(self.inputs(x)[None])
        return torch.cat([torch.zeros(1, nt.HIDDEN, device=x.device), h[0]], 0)

    def parts(self, Hrows):
        """Mixture weights, locations, spreads and type probabilities from the hidden state."""
        o = self.head(Hrows)
        logw = torch.log_softmax(o[:, :N_COMP], 1)
        mu = o[:, N_COMP:2 * N_COMP]
        sig = torch.exp(o[:, 2 * N_COMP:3 * N_COMP].clamp(-4.0, 3.0))
        logp = torch.log_softmax(o[:, 3 * N_COMP:], 1)
        return logw, mu, sig, logp

    @staticmethod
    def log_f_s(logw, mu, sig, x):
        """Log density and log survival of the log-normal mixture."""
        lx = torch.log(x.clamp_min(1e-9))[:, None]
        zz = (lx - mu) / sig
        logpdf = -0.5 * zz ** 2 - torch.log(sig) - lx - 0.5 * math.log(2 * math.pi)
        logs = torch.special.log_ndtr(-zz)
        return torch.logsumexp(logw + logpdf, 1), torch.logsumexp(logw + logs, 1)

    def log_lam(self, Hrows, dt):
        """Log intensity per type from the mixture hazard and the type probabilities."""
        logw, mu, sig, logp = self.parts(Hrows)
        lf, ls = self.log_f_s(logw, mu, sig, dt)
        return (lf - ls)[:, None] + logp

    def lam(self, Hrows, dt, age, z, c):
        """Intensity per type from the mixture hazard."""
        return torch.exp(self.log_lam(Hrows, dt))

    def cum_hazard(self, Hrows, x):
        """Cumulative hazard of the mixture up to x."""
        logw, mu, sig, _ = self.parts(Hrows)
        return -self.log_f_s(logw, mu, sig, x)[1]


def intervals(D):
    """Gaps between distinct onset times with the index of the state that governs each one."""
    if "iv" not in D:
        t = D["t_np"]
        u = np.unique(t)
        starts = np.r_[1.0, u]
        ends = np.r_[u, np.inf]
        sidx = np.r_[0, np.searchsorted(t, u, "right")]
        D["iv"] = (starts, ends, sidx)
    return D["iv"]


def loglik_if(model, D, a, b, si=0):
    """Log likelihood of the events of an interval under the mixture model."""
    H = model.states(D["x"])
    i0, i1 = int(np.searchsorted(D["t_np"], a, "left")), int(np.searchsorted(D["t_np"], b, "left"))
    ll = model.log_lam(H[D["n_ev"][i0:i1]], D["dt_ev"][i0:i1]).gather(1, D["k"][i0:i1, None]).sum()
    starts, ends, sidx = intervals(D)
    sel = (ends > a) & (starts < b)
    lo = np.maximum(a - starts[sel], 0.0)
    hi = np.minimum(ends[sel], b) - starts[sel]
    T = lambda v: torch.as_tensor(v, dtype=torch.float32, device=DEV)
    Hs = H[torch.as_tensor(sidx[sel], device=DEV)]
    comp = model.cum_hazard(Hs, T(np.maximum(hi, 1e-9))) - torch.where(T(lo) > 0, model.cum_hazard(Hs, T(np.maximum(lo, 1e-9))), torch.zeros(len(lo), device=DEV))
    return ll - comp.sum(), i1 - i0


# ---------------------------------------------------------------- Transformer intensity model
class TransformerTPP(nt.NTPP):
    """Neural point process with a self-attention history encoder."""
    def __init__(self, J, use_tc, n_scale=1):
        """Point process with a self-attention encoder in place of the recurrent one."""
        super().__init__(J, use_tc, n_scale)
        del self.gru
        self.emb = torch.nn.Linear(J + 3 + 2 * TF_FREQ, TF_WIDTH)
        layer = torch.nn.TransformerEncoderLayer(TF_WIDTH, TF_HEADS, dim_feedforward=2 * TF_WIDTH, dropout=0.0,
                                                 batch_first=True, norm_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, TF_LAYERS, enable_nested_tensor=False)
        self.proj = torch.nn.Linear(TF_WIDTH, nt.HIDDEN)
        periods = torch.logspace(math.log10(0.1), math.log10(1000.0), TF_FREQ)
        self.register_buffer("omega", 2 * math.pi / periods)

    def encode(self, x):
        # The last column of x is log(t) / 8, so the onset time in days is recovered exactly.
        """Encode the event sequence with time features and causal self-attention."""
        t = torch.exp(x[:, -1] * 8.0)[:, None]
        feats = torch.cat([self.inputs(x), torch.sin(t * self.omega), torch.cos(t * self.omega)], 1)
        n = len(x)
        mask = torch.triu(torch.full((n, n), float("-inf"), device=x.device), 1)
        return self.proj(self.enc(self.emb(feats)[None], mask=mask)[0])

    def states(self, x):
        """Hidden states after each event, with a zero state before the first one."""
        return torch.cat([torch.zeros(1, nt.HIDDEN, device=x.device), torch.tanh(self.encode(x))], 0)


# ---------------------------------------------------------------- training
def fit(make, lossf, D, use_tc, seed, span, epochs=None, val=None):
    """Train one model with early stopping on the validation part."""
    torch.manual_seed(seed)
    model = make().to(DEV)
    if isinstance(model, nt.NTPP):
        nt.init_scale(model, D, *span)
        others = [p for n, p in model.named_parameters() if n != "c"]
        groups = [dict(params=others, weight_decay=nt.WD), dict(params=[model.c], weight_decay=0.0)]
    else:
        groups = [dict(params=list(model.parameters()), weight_decay=nt.WD)]
    opt = torch.optim.Adam(groups, lr=nt.LR)
    best, best_ep = -np.inf, 0
    n_max = epochs or nt.MAX_EPOCHS
    for ep in range(1, n_max + 1):
        opt.zero_grad()
        l, n = lossf(model, D, *span)
        (-l / max(n, 1)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if val is not None and ep % nt.EVAL_EVERY == 0:
            with torch.no_grad():
                lv = float(lossf(model, D, *val)[0])
            if lv > best:
                best, best_ep = lv, ep
            elif ep - best_ep > nt.PATIENCE:
                break
    return model, (max(best_ep, nt.EVAL_EVERY) if val is not None else n_max)


@torch.no_grad()
def simulate_tf(model, D, rng):
    """Grid inversion as in neural_tpp.simulate, with the encoder recomputed on the extended history."""
    M = D["M"]
    Tc, T1 = D["Tc"], D["T1"]
    nh = int(np.searchsorted(D["t_np"], Tc, "left"))
    X = D["x"][:nh]
    h = model.states(X)[-1][None]
    last = D["t_np"][nh - 1] if nh else 1.0
    c = model.c[0]
    s, E = Tc, rng.exponential()
    out_t, out_k = [], []
    T = lambda v: torch.as_tensor(v, dtype=torch.float32, device=DEV)
    while s < T1:
        e = min(s + nt.CHUNK_DAYS, T1)
        g = s + (np.arange(max(int(np.ceil((e - s) / nt.DELTA)), 1)) + 0.5) * nt.DELTA
        g = g[g < T1] if (g < T1).any() else g[:1]
        zg = hm.z_at(M["tc"], M["t0"] + (g - 1.0) * hm.DAY).astype(float)
        lam = model.lam(h.expand(len(g), -1), T(g - last), T(g), T(zg), c).cpu().numpy().astype(float)
        C = np.cumsum(lam.sum(1)) * nt.DELTA
        if C[-1] < E:
            E -= C[-1]
            s = g[-1] + nt.DELTA / 2
            continue
        i = int(np.searchsorted(C, E))
        prev = C[i - 1] if i else 0.0
        te = g[i] - nt.DELTA / 2 + nt.DELTA * (E - prev) / max(C[i] - prev, 1e-300)
        j = int(rng.choice(D["J"], p=lam[i] / lam[i].sum()))
        zt = float(hm.z_at(M["tc"], np.array([M["t0"] + (te - 1.0) * hm.DAY]))[0])
        x = np.r_[np.eye(D["J"])[j], np.log1p((te - last) * 24) / 5, zt, np.log(te) / 8]
        X = torch.cat([X, T(x)[None]], 0)
        h = model.states(X)[-1][None]
        out_t.append(te)
        out_k.append(j)
        last, s, E = te, te, rng.exponential()
    return np.array(out_t), np.array(out_k, int)


# ---------------------------------------------------------------- study
def mission(M, log):
    """Train and test both variants on one mission."""
    D = nt.build(M)
    Tv = 1.0 + nt.VAL_SHARE * (D["T1"] - 1.0)
    tr = D["t_np"][D["t_np"] < D["Tc"]]
    gaps = np.diff(np.unique(np.r_[1.0, tr]))
    med_gap = float(np.median(gaps[gaps > 0]))
    tc_opts = [("with telecommands", True), ("without telecommands", False)] if M["tc"] is not None else [("", False)]
    families = [("Intensity-free", lambda u: (lambda: IntensityFree(D["J"], u, med_gap)), loglik_if, nt.simulate),
                ("Transformer intensity", lambda u: (lambda: TransformerTPP(D["J"], u)), nt.loglik, simulate_tf)]
    rows, sims = [], []
    pools = hm.marks_table(M)
    channels = sorted(M["ch"]["Channel"].unique())
    for fam, make_for, lossf, simf in families:
        for suffix, use_tc in tc_opts:
            name = f"{fam}, {suffix}" if suffix else fam
            arrays, models = [], {}
            for seed in SEEDS:
                t0 = time.time()
                _, ep = fit(make_for(use_tc), lossf, D, use_tc, seed, (1.0, Tv), val=(Tv, D["Tc"]))
                model, _ = fit(make_for(use_tc), lossf, D, use_tc, seed, (1.0, D["Tc"]), epochs=ep)
                arr = nt.eval_arrays(model, D, D["Tc"], D["T1"])
                arrays.append(arr)
                sc = nt.scores(*arr, D["Tc"])
                with torch.no_grad():
                    exact = float(lossf(model, D, D["Tc"], D["T1"])[0])
                rows.append(dict(mission=M["m"], model=name, seed=seed, epochs=ep, **sc,
                                 test_ll_per_event_exact=exact / max(sc["test_events"], 1)))
                models[seed] = model
                log(f"  M{M['m']} {name} seed {seed}: epochs {ep}, test ll/incident {sc['test_ll_per_event']:.3f} "
                    f"(exact {exact / max(sc['test_events'], 1):.3f}), KS {sc['ks_incident']:.3f} ({time.time() - t0:.0f} s)")
            lam_e = np.mean([a[0] for a in arrays], 0)
            lam_g = np.mean([a[1] for a in arrays], 0)
            sc = nt.scores(lam_e, lam_g, arrays[0][2], arrays[0][3], arrays[0][4], D["Tc"])
            rows.append(dict(mission=M["m"], model=name, seed="ensemble", epochs=np.nan, **sc))
            if use_tc != tc_opts[0][1]:
                continue
            t0 = time.time()
            for seed in SEEDS:
                for r in range(nt.RUNS_PER_SEED):
                    rng = np.random.default_rng(10_000 * M["m"] + 100 * seed + r)
                    st, sk = simf(models[seed], D, rng)
                    ts_s = M["t0"] + (st - 1.0) * hm.DAY
                    zs = hm.z_at(M["tc"], ts_s)
                    ev = hm.draw_marks(pools, ts_s, sk, zs, rng, M["tc"] is not None)
                    sims.append(dict(mission=M["m"], source=f"{name} with channel sets", seed=seed, run=r,
                                     **hm.channel_metrics(ev, M["cut"], M["t1"], channels),
                                     **hm.incident_metrics(ts_s, M["cut"], M["t1"])))
            log(f"  M{M['m']} {name} simulations done ({time.time() - t0:.0f} s)")
    return pd.DataFrame(rows), pd.DataFrame(sims)


def main():
    """Run every mission and write the tables."""
    t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    tag = "_smoke" if nt.SMOKE else ""
    logf = open(os.path.join(OUT, f"run_log{tag}.txt"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"device {DEV}, seeds {SEEDS}")
    LL, SIM = [], []
    for m in hm.MISSIONS:
        M = hm.load_mission(m)
        ll, sim = mission(M, log)
        LL.append(ll)
        SIM.append(sim)
        log(f"M{m} done at {time.time() - t_start:.0f} s")
    LL, SIM = pd.concat(LL, ignore_index=True), pd.concat(SIM, ignore_index=True)
    ref = pd.read_csv(os.path.join(hm.OUT, "test_likelihood.csv"))
    pois = ref[ref.model == "Poisson"].set_index("mission")["test_ll_per_event"]
    LL["test_ll_gain_per_event_vs_poisson"] = LL["test_ll_per_event"] - LL["mission"].map(pois)
    LL.to_csv(os.path.join(OUT, f"test_likelihood{tag}.csv"), index=False, encoding="utf-8")
    SIM.to_csv(os.path.join(OUT, f"simulated_metrics_runs{tag}.csv"), index=False, encoding="utf-8")
    cols = [c for c in SIM.columns if c not in ("mission", "source", "seed", "run")]
    summ = SIM.groupby(["mission", "source"], sort=False)[cols].median().reset_index()
    summ.to_csv(os.path.join(OUT, f"simulated_metrics{tag}.csv"), index=False, encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        log(LL.round(3).to_string())
        log(summ.round(3).to_string())
    log(f"done in {time.time() - t_start:.0f} s")
    logf.close()


if __name__ == "__main__":
    main()
