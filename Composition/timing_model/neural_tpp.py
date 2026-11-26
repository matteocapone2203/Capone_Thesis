"""
Neural temporal point process for ESA incident timing.

A GRU reads the incident history (category, gap from the previous incident, rare-telecommand state,
mission age). Between incidents the intensity of category j is

    lambda_j(s) = exp(c_j) * softplus(MLP([h_n, log1p(144 (s - t_n)) / 5, log(s) / 8, z(s)]))_j

with h_n the state after the last incident before s, s in days from the first sample plus one day and
z(s) the rare-telecommand indicator of the reference model (hawkes_model.py). The compensator is a
midpoint sum on a 2.5-minute grid; the time-since-last feature varies on a 10-minute scale, so the grid
resolves it. Incidents with identical onsets share the same state, so a duplicate cannot raise the
intensity of its twin.

Protocol (same as the reference model):
- within mission: fit on the first 70% of the timeline; the number of epochs is chosen on the
  60%-70% slice with the model fitted on the first 60%, then the model is refitted on the full 70%;
  test on the last 30% (log-likelihood per incident, time-rescaling test, simulated metrics with
  channel sets drawn from training incidents);
- excluded mission: single category, shared network trained on two missions with one scale per
  mission; applied to the third with (a) the scale from the per-channel rate of the other missions,
  (b) only the scale refitted on its first 70% (closed form).

Outputs: neural_tpp\\ and figures\\fig_neural_tpp.png.
Run: python neural_tpp.py   (NTPP_SMOKE=1 for a short check)
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats

import hawkes_model as hm

OUT = os.path.join(hm.HERE, "neural_tpp")
SMOKE = os.environ.get("NTPP_SMOKE") == "1"
DEV = torch.device("cpu" if os.environ.get("EXP44_CPU") == "1" or not torch.cuda.is_available() else "cuda")
GRID_MIN = 2.5
DELTA = GRID_MIN / 1440.0
SEEDS = (0,) if SMOKE else (0, 1, 2, 3, 4)
RUNS_PER_SEED = 1 if SMOKE else 4
HIDDEN = 16
MLP_WIDTH = 32
EXCL_SEEDS = SEEDS[:3]
MAX_EPOCHS = 40 if SMOKE else 1500
PATIENCE = 150
EVAL_EVERY = 10
LR = 3e-3
WD = 1e-4
VAL_SHARE = 0.6
EXCL_VAL_SHARE = 0.9
CHUNK_DAYS = 30.0


# ---------------------------------------------------------------- data
def build(M, single=False):
    """Event, telecommand and grid tensors of one mission."""
    inc = M["inc"]
    T1 = hm.to_days(M, M["t1"])
    t = hm.to_days(M, inc.t.to_numpy())
    keep = t < T1
    t = t[keep]
    k = np.zeros(keep.sum(), int) if single else inc.k.to_numpy()[keep]
    z = inc.z.to_numpy()[keep].astype(float)
    J = 1 if single else len(M["types"])
    g = 1.0 + (np.arange(int(np.floor((T1 - 1.0) / DELTA))) + 0.5) * DELTA
    zg = hm.z_at(M["tc"], M["t0"] + (g - 1.0) * hm.DAY).astype(float)
    tpad = np.r_[1.0, t]
    n_ev = np.searchsorted(t, t, "left")
    n_g = np.searchsorted(t, g, "left")
    gap = np.diff(np.r_[1.0, t])
    x = np.concatenate([np.eye(J)[k], (np.log1p(gap * 24) / 5)[:, None], z[:, None], (np.log(t) / 8)[:, None]], 1)
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=DEV)
    return dict(M=M, J=J, t_np=t, k_np=k, g_np=g, T1=T1, Tc=hm.to_days(M, M["cut"]),
                t=T(t), k=T(k, torch.long), z=T(z), x=T(x), n_ev=T(n_ev, torch.long), dt_ev=T(t - tpad[n_ev]),
                g=T(g), zg=T(zg), n_g=T(n_g, torch.long), dt_g=T(g - tpad[n_g]), n_ch=M["n_ch"])


class NTPP(torch.nn.Module):
    """Recurrent neural point process of the incident onsets, one intensity per incident type."""
    def __init__(self, J, use_tc, n_scale=1):
        """Recurrent point process with a softplus intensity per incident type."""
        super().__init__()
        self.J, self.use_tc = J, float(use_tc)
        self.gru = torch.nn.GRU(J + 3, HIDDEN, batch_first=True)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(HIDDEN + 3, MLP_WIDTH), torch.nn.Tanh(),
                                       torch.nn.Linear(MLP_WIDTH, J))
        with torch.no_grad():
            self.mlp[2].weight.mul_(0.1)
            self.mlp[2].bias.zero_()
        self.c = torch.nn.Parameter(torch.zeros(n_scale, J))

    def inputs(self, x):
        """Inputs with the telecommand column switched off when not used."""
        x = x.clone()
        x[:, self.J + 1] *= self.use_tc
        return x

    def states(self, x):
        """Hidden states after each event, with a zero state before the first one."""
        h, _ = self.gru(self.inputs(x)[None])
        return torch.cat([torch.zeros(1, HIDDEN, device=x.device), h[0]], 0)

    def lam(self, Hrows, dt, age, z, c):
        """Intensity per type from the hidden state, elapsed time, age and telecommand state."""
        f = torch.stack([torch.log1p(dt * 144) / 5, torch.log(age) / 8, z * self.use_tc], 1)
        return torch.exp(c) * torch.nn.functional.softplus(self.mlp(torch.cat([Hrows, f], 1)))


def grid_range(D, a, b):
    """Grid indices of a time interval."""
    return int(np.searchsorted(D["g_np"], a, "left")), int(np.searchsorted(D["g_np"], b, "left"))


def loglik(model, D, a, b, si=0, c=None):
    """Log likelihood of the events inside an interval."""
    c = model.c[si] if c is None else c
    H = model.states(D["x"])
    i0, i1 = int(np.searchsorted(D["t_np"], a, "left")), int(np.searchsorted(D["t_np"], b, "left"))
    lam_e = model.lam(H[D["n_ev"][i0:i1]], D["dt_ev"][i0:i1], D["t"][i0:i1], D["z"][i0:i1], c)
    ev = torch.log(lam_e.gather(1, D["k"][i0:i1, None]).clamp_min(1e-30)).sum()
    g0, g1 = grid_range(D, a, b)
    lam_g = model.lam(H[D["n_g"][g0:g1]], D["dt_g"][g0:g1], D["g"][g0:g1], D["zg"][g0:g1], c)
    return ev - lam_g.sum() * DELTA, i1 - i0


def init_scale(model, D, a, b, si=0):
    """Set the type scales so that the expected counts match the observed ones."""
    i0, i1 = int(np.searchsorted(D["t_np"], a, "left")), int(np.searchsorted(D["t_np"], b, "left"))
    n = np.bincount(D["k_np"][i0:i1], minlength=D["J"]) + 0.5
    with torch.no_grad():
        model.c[si] = torch.as_tensor(np.log(n / (b - a) / np.log(2.0)), dtype=torch.float32, device=DEV)


def train(Ds, use_tc, seed, spans, epochs=None, vals=None):
    """Full-batch Adam on the summed log-likelihood of the given missions and spans."""
    torch.manual_seed(seed)
    model = NTPP(Ds[0]["J"], use_tc, n_scale=len(Ds)).to(DEV)
    for i, (D, (a, b)) in enumerate(zip(Ds, spans)):
        init_scale(model, D, a, b, i)
    others = [p for n, p in model.named_parameters() if n != "c"]
    opt = torch.optim.Adam([dict(params=others, weight_decay=WD), dict(params=[model.c], weight_decay=0.0)], lr=LR)
    best_ll, best_ep = -np.inf, 0
    n_max = epochs or MAX_EPOCHS
    for ep in range(1, n_max + 1):
        opt.zero_grad()
        tot, n = 0.0, 0
        for i, (D, (a, b)) in enumerate(zip(Ds, spans)):
            l, ni = loglik(model, D, a, b, i)
            tot, n = tot + l, n + ni
        (-tot / max(n, 1)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if vals is not None and ep % EVAL_EVERY == 0:
            with torch.no_grad():
                lv = sum(float(loglik(model, D, a, b, i)[0]) for i, (D, (a, b)) in enumerate(zip(Ds, vals)))
            if lv > best_ll:
                best_ll, best_ep = lv, ep
            elif ep - best_ep > PATIENCE:
                break
    return model, max(best_ep, EVAL_EVERY) if vals is not None else n_max


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def eval_arrays(model, D, a, b, si=0, c=None):
    """Intensities at the events and on the grid of an interval."""
    c = model.c[si] if c is None else c
    H = model.states(D["x"])
    i0, i1 = int(np.searchsorted(D["t_np"], a, "left")), int(np.searchsorted(D["t_np"], b, "left"))
    lam_e = model.lam(H[D["n_ev"][i0:i1]], D["dt_ev"][i0:i1], D["t"][i0:i1], D["z"][i0:i1], c).cpu().numpy()
    g0, g1 = grid_range(D, a, b)
    lam_g = model.lam(H[D["n_g"][g0:g1]], D["dt_g"][g0:g1], D["g"][g0:g1], D["zg"][g0:g1], c).cpu().numpy()
    return lam_e.astype(float), lam_g.astype(float), D["t_np"][i0:i1], D["k_np"][i0:i1], D["g_np"][g0:g1]


def scores(lam_e, lam_g, t_e, k_e, g, a):
    """Log likelihood and rescaled-time test of an interval."""
    n = len(t_e)
    ll = float(np.sum(np.log(np.maximum(lam_e[np.arange(n), k_e], 1e-300))) - lam_g.sum() * DELTA)
    u = []
    for j in range(lam_g.shape[1]):
        C = np.r_[0.0, np.cumsum(lam_g[:, j]) * DELTA]
        edges = np.r_[a, g + DELTA / 2]
        L = np.interp(np.r_[a, t_e[k_e == j]], edges, C)
        u += list(np.diff(L))
    ks = stats.kstest(np.array(u), "expon")
    return dict(test_ll=ll, test_events=n, test_ll_per_event=ll / max(n, 1), ks_incident=ks.statistic,
                ks_p=ks.pvalue, expected_events=float(lam_g.sum() * DELTA))


@torch.no_grad()
def simulate(model, D, rng):
    """Inversion sampling on the grid over the test period, starting from the real history."""
    M = D["M"]
    Tc, T1 = D["Tc"], D["T1"]
    nh = int(np.searchsorted(D["t_np"], Tc, "left"))
    h = model.states(D["x"][:nh])[-1][None]
    last = D["t_np"][nh - 1] if nh else 1.0
    c = model.c[0]
    s, E = Tc, rng.exponential()
    out_t, out_k = [], []
    while s < T1:
        e = min(s + CHUNK_DAYS, T1)
        g = s + (np.arange(max(int(np.ceil((e - s) / DELTA)), 1)) + 0.5) * DELTA
        g = g[g < T1] if (g < T1).any() else g[:1]
        zg = hm.z_at(M["tc"], M["t0"] + (g - 1.0) * hm.DAY).astype(float)
        T = lambda v: torch.as_tensor(v, dtype=torch.float32, device=DEV)
        lam = model.lam(h.expand(len(g), -1), T(g - last), T(g), T(zg), c).cpu().numpy().astype(float)
        C = np.cumsum(lam.sum(1)) * DELTA
        if C[-1] < E:
            E -= C[-1]
            s = g[-1] + DELTA / 2
            continue
        i = int(np.searchsorted(C, E))
        prev = C[i - 1] if i else 0.0
        te = g[i] - DELTA / 2 + DELTA * (E - prev) / max(C[i] - prev, 1e-300)
        j = int(rng.choice(D["J"], p=lam[i] / lam[i].sum()))
        zt = float(hm.z_at(M["tc"], np.array([M["t0"] + (te - 1.0) * hm.DAY]))[0])
        x = np.r_[np.eye(D["J"])[j], np.log1p((te - last) * 24) / 5, zt, np.log(te) / 8]
        _, hn = model.gru(model.inputs(T(x)[None])[None], h[None])
        h = hn[0]
        out_t.append(te)
        out_k.append(j)
        last, s, E = te, te, rng.exponential()
    return np.array(out_t), np.array(out_k, int)


# ---------------------------------------------------------------- studies
def within_mission(M, log):
    """Train and test the neural models on the last part of one mission."""
    D = build(M)
    Tv = 1.0 + VAL_SHARE * (D["T1"] - 1.0)
    variants = [("Neural, with telecommands", True), ("Neural, without telecommands", False)]
    if M["tc"] is None:
        variants = [("Neural", False)]
    rows, sims, models = [], [], {}
    for name, use_tc in variants:
        arrays = []
        for seed in SEEDS:
            t0 = time.time()
            _, ep = train([D], use_tc, seed, [(1.0, Tv)], vals=[(Tv, D["Tc"])])
            model, _ = train([D], use_tc, seed, [(1.0, D["Tc"])], epochs=ep)
            arr = eval_arrays(model, D, D["Tc"], D["T1"])
            arrays.append(arr)
            sc = scores(*arr, D["Tc"])
            rows.append(dict(mission=M["m"], model=name, seed=seed, epochs=ep, **sc))
            models[(name, seed)] = model
            log(f"  M{M['m']} {name} seed {seed}: epochs {ep}, test ll/incident {sc['test_ll_per_event']:.3f}, "
                f"KS {sc['ks_incident']:.3f} ({time.time() - t0:.0f} s)")
        lam_e = np.mean([a[0] for a in arrays], 0)
        lam_g = np.mean([a[1] for a in arrays], 0)
        sc = scores(lam_e, lam_g, arrays[0][2], arrays[0][3], arrays[0][4], D["Tc"])
        rows.append(dict(mission=M["m"], model=name, seed="ensemble", epochs=np.nan, **sc))
    # Simulation with channel sets from the variant that uses telecommands when available.
    name = variants[0][0]
    pools = hm.marks_table(M)
    channels = sorted(M["ch"]["Channel"].unique())
    for seed in SEEDS:
        for r in range(RUNS_PER_SEED):
            rng = np.random.default_rng(10_000 * M["m"] + 100 * seed + r)
            st, sk = simulate(models[(name, seed)], D, rng)
            ts_s = M["t0"] + (st - 1.0) * hm.DAY
            zs = hm.z_at(M["tc"], ts_s)
            ev = hm.draw_marks(pools, ts_s, sk, zs, rng, M["tc"] is not None)
            sims.append(dict(mission=M["m"], source=f"{name} with channel sets", seed=seed, run=r,
                             **hm.channel_metrics(ev, M["cut"], M["t1"], channels),
                             **hm.incident_metrics(ts_s, M["cut"], M["t1"])))
    log(f"  M{M['m']} simulations done")
    return pd.DataFrame(rows), pd.DataFrame(sims)


def excluded_mission(Ms, log):
    """Train on two missions and test on the third."""
    out = []
    Dall = {M["m"]: build(M, single=True) for M in Ms}
    for held in Ms:
        tr = [Dall[M["m"]] for M in Ms if M["m"] != held["m"]]
        D = Dall[held["m"]]
        spans_v = [(1.0, 1.0 + EXCL_VAL_SHARE * (d["T1"] - 1.0)) for d in tr]
        vals = [(b, d["T1"]) for (a, b), d in zip(spans_v, tr)]
        spans = [(1.0, d["T1"]) for d in tr]
        res = []
        for seed in EXCL_SEEDS:
            _, ep = train(tr, True, seed, spans_v, vals=vals)
            model, _ = train(tr, True, seed, spans, epochs=ep)
            with torch.no_grad():
                cm = model.c[:, 0].cpu().numpy()
            per_ch = np.mean([c - np.log(d["n_ch"]) for c, d in zip(cm, tr)])
            c_a = torch.tensor([per_ch + np.log(D["n_ch"])], dtype=torch.float32, device=DEV)
            zero = torch.zeros(1, device=DEV)
            _, lam_g, _, _, _ = eval_arrays(model, D, 1.0, D["Tc"], c=zero)
            n_tr = int(np.searchsorted(D["t_np"], D["Tc"], "left"))
            c_b = torch.tensor([np.log(n_tr / (lam_g.sum() * DELTA))], dtype=torch.float32, device=DEV)
            for label, c in (("Neural, scale from other missions", c_a), ("Neural, scale refitted on first 70%", c_b)):
                sc = scores(*eval_arrays(model, D, D["Tc"], D["T1"], c=c), D["Tc"])
                res.append(dict(held_out=held["m"], model=label, seed=seed, epochs=ep, **sc))
        # Reference: the same single-category network fitted on the held-out mission alone.
        Tv = 1.0 + VAL_SHARE * (D["T1"] - 1.0)
        for seed in EXCL_SEEDS:
            _, ep = train([D], held["tc"] is not None, seed, [(1.0, Tv)], vals=[(Tv, D["Tc"])])
            model, _ = train([D], held["tc"] is not None, seed, [(1.0, D["Tc"])], epochs=ep)
            sc = scores(*eval_arrays(model, D, D["Tc"], D["T1"]), D["Tc"])
            res.append(dict(held_out=held["m"], model="Neural, fitted on first 70% of this mission", seed=seed,
                            epochs=ep, **sc))
        out += res
        log(f"  excluded M{held['m']} done")
    return pd.DataFrame(out)


def main():
    """Run every mission and write the tables."""
    t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(hm.FIG, exist_ok=True)
    tag = "_smoke" if SMOKE else ""
    logf = open(os.path.join(OUT, f"run_log{tag}.txt"), "w", encoding="utf-8", newline="\n")

    def log(s):
        """Print a line and write it to the log file."""
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log(f"device {DEV}, grid {GRID_MIN} min, seeds {SEEDS}")
    Ms = [hm.load_mission(m) for m in hm.MISSIONS]
    LL, SIM = [], []
    for M in Ms:
        ll, sim = within_mission(M, log)
        LL.append(ll)
        SIM.append(sim)
        log(f"M{M['m']} done at {time.time() - t_start:.0f} s")
    LL, SIM = pd.concat(LL, ignore_index=True), pd.concat(SIM, ignore_index=True)
    ref = pd.read_csv(os.path.join(hm.OUT, "test_likelihood.csv"))
    pois = ref[ref.model == "Poisson"].set_index("mission")["test_ll_per_event"]
    LL["test_ll_gain_per_event_vs_poisson"] = LL["test_ll_per_event"] - LL["mission"].map(pois)
    LL.to_csv(os.path.join(OUT, f"test_likelihood{tag}.csv"), index=False, encoding="utf-8")
    SIM.to_csv(os.path.join(OUT, f"simulated_metrics_runs{tag}.csv"), index=False, encoding="utf-8")
    cols = [c for c in SIM.columns if c not in ("mission", "source", "seed", "run")]
    summ = SIM.groupby(["mission", "source"], sort=False)[cols].median().reset_index()
    summ.to_csv(os.path.join(OUT, f"simulated_metrics{tag}.csv"), index=False, encoding="utf-8")
    EX = excluded_mission(Ms, log)
    EX.to_csv(os.path.join(OUT, f"excluded_mission{tag}.csv"), index=False, encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        log(LL.round(3).to_string())
        log(summ.round(3).to_string())
        log(EX.groupby(["held_out", "model"])[["test_ll_per_event", "ks_incident", "expected_events", "test_events"]]
            .agg(["mean", "std"]).round(3).to_string())
    if not SMOKE:
        plot()
    log(f"done in {time.time() - t_start:.0f} s")
    logf.close()


def plot():
    """Figures of the neural point process results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    LL = pd.read_csv(os.path.join(OUT, "test_likelihood.csv"))
    ref = pd.read_csv(os.path.join(hm.OUT, "test_likelihood.csv"))
    hs = pd.read_csv(os.path.join(hm.OUT, "simulated_metrics.csv"))
    ns = pd.read_csv(os.path.join(OUT, "simulated_metrics.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", gridspec_kw=dict(width_ratios=[1.4, 1]))
    width = 0.26
    for i, m in enumerate(hm.MISSIONS):
        r = ref[(ref.mission == m) & (ref.model != "Poisson")]
        best = r.loc[r.test_ll_gain_per_event_vs_poisson.idxmax()]
        ax[0].bar(i - width, best.test_ll_gain_per_event_vs_poisson, width * 0.9, color="#0072B2",
                  label="Best statistical model" if i == 0 else None)
        s = LL[(LL.mission == m) & (LL.seed != "ensemble")]
        for jv, (name, col, lab) in enumerate(((("Neural, without telecommands", "Neural"), "#E69F00", "Neural, without telecommands"),
                                                (("Neural, with telecommands",), "#D55E00", "Neural, with telecommands"))):
            v = s[s.model.isin(name)].test_ll_gain_per_event_vs_poisson
            if v.empty or (jv == 1 and m == 3):
                continue
            ax[0].bar(i + jv * width, v.mean(), width * 0.9, yerr=v.std(), capsize=3, color=col,
                      label=lab if lab not in [h.get_label() for h in ax[0].patches] and i in (0,) else None)
    ax[0].axhline(0, color="#888888", lw=1)
    ax[0].set_xticks(range(3))
    ax[0].set_xticklabels([f"Mission {m}" for m in hm.MISSIONS])
    ax[0].set_ylabel("Test log-likelihood gain per incident\nover a constant rate (nats)")
    ax[0].set_title("Incident timing on the last 30% of each mission\n(neural: mean and spread of 5 seeds)", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False, loc="upper left")
    ax[0].spines[["top", "right"]].set_visible(False)
    a = ax[1]
    for i, m in enumerate(hm.MISSIONS):
        real = hs[(hs.mission == m) & (hs.source == "Real, last 30%")].incident_dispersion.item()
        pois = hs[(hs.mission == m) & (hs.source == "Poisson incidents with channel sets")].incident_dispersion.item()
        stat = hs[(hs.mission == m) & hs.source.isin(["Full model with channel sets", "Weibull + Hawkes with channel sets"])].incident_dispersion.item()
        neu = ns[ns.mission == m].incident_dispersion.item()
        for v, mk, col, lab, sz in ((pois, "s", "#56B4E9", "Constant rate", 55), (stat, "D", "#0072B2", "Statistical model", 55),
                                    (neu, "o", "#D55E00", "Neural model", 55), (real, "*", "#000000", "Real, last 30%", 110)):
            a.scatter(v, i, marker=mk, color=col, s=sz, zorder=3, label=lab if i == 0 else None)
    a.set_yticks(range(3))
    a.set_yticklabels([f"Mission {m}" for m in hm.MISSIONS])
    a.invert_yaxis()
    a.set_xlabel("Variance-to-mean ratio of incident counts\nper 30 days (median of 20 simulated runs)")
    a.grid(axis="x", color="#EEEEEE")
    a.spines[["top", "right"]].set_visible(False)
    a.legend(fontsize=8, frameon=False, loc="lower right")
    fig.savefig(os.path.join(hm.FIG, "fig_neural_tpp.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if "--plot-only" in sys.argv:
        plot()
    else:
        main()
