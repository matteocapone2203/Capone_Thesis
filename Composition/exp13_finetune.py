"""
Discriminator-guided fine-tuning of a copy of the official segment model.

The official checkpoint is only read; the fine-tuned weights are written to
BaselineStudy/cache/ft/. A conditional discriminator (projection
discriminator, spectral normalization) learns to separate the real segments of
every class from the segments sampled by the model with the DDIM sampler and
the adopted per-class guidance scales. The model is updated with

  loss = MSE of the standard denoising objective on real segments
       + W_ADV * non-saturating adversarial loss of its samples

where the adversarial gradient flows through the last K_GRAD sampler steps
only (truncated backpropagation through the sampler; the earlier steps run
without gradient). The denoising term keeps the model close to the data; the
adversarial term targets what a learned critic still finds in the samples.

Checkpoints are scored every EVAL_EVERY iterations by the segment-level
discriminative score (standard protocol metric) against the real segments of
every class on a sampling seed distinct from the evaluation seeds; the best
one is kept. With "pools" the segment pools of the evaluation seeds are then
regenerated (same size, guidance and seeds as the official pools) in
cache/ftpools/, every class from the checkpoint with its lowest score on the
selection seed (the official pool when no checkpoint improves on it), and
"eval" scores the windows composed from them.

Usage: python exp13_finetune.py train | pools | segeval | eval | cnn
       (eval with TC_SPLIT=channel and NT_SPLIT=channel for the held-out protocol)
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import bs_common as B
import ConditionalDiffusionUNet_Unified as U
from ConditionalDiffusionUNet_ProofOfConcept import ConditionalUNet1D, predict_eps_cfg, sample_ddim

GUIDANCE = {"Bias": 2.0, "Drifting": 1.0, "Erratic_Behavior": 1.5, "Spikes": 1.5,
            "Anomalies": 1.0, "Rare_Events": 2.0, "Comm_Gaps": 1.0}
ITERS = int(os.environ.get("FT_ITERS", "600"))
BATCH = 28
K_GRAD = 5
W_ADV = float(os.environ.get("FT_WADV", "0.1"))
LR_G, LR_D = 1e-5, 2e-4
EMA_DECAY = 0.98
EVAL_EVERY = 100
EVAL_N = 200
EVAL_SEED = 100
FT_DIR = os.path.join(B.HERE, "cache", "ft")
POOL_DIR = os.path.join(B.HERE, "cache", "ftpools")
OFFICIAL = os.path.join(B.TESI, "Scripts", "Diffusion", "ConditionalDiffusionUNet_Unified.pth")
OFFICIAL_POOLS = os.path.join(B.TESI, "MatchedBackgroundEvaluation", "pools")

args = U.build_arg_parser().parse_args([])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T = args.timesteps
alpha_bar = torch.cumprod(1.0 - torch.linspace(0.0001, 0.02, T, device=device), dim=0)
STEPS = torch.unique(torch.linspace(0, T - 1, args.ddim_steps, device=device).round().long(), sorted=True)


def load_model(path):
    """Load a segment diffusion checkpoint and return the network and the checkpoint dictionary."""
    ck = torch.load(path, map_location=device, weights_only=False)
    net = ConditionalUNet1D(num_classes=len(ck["class_names"]), base_ch=ck["base_ch"]).to(device)
    net.load_state_dict(ck["state_dict"])
    return net, ck


class SegDisc(nn.Module):
    """Projection discriminator on a segment and its first difference."""

    def __init__(self, n_classes, ch=48):
        """Build the spectrally normalized 1D convolutional discriminator."""
        super().__init__()
        sn = nn.utils.spectral_norm
        self.body = nn.Sequential(
            sn(nn.Conv1d(2, ch, 5, padding=2)), nn.LeakyReLU(0.2),
            sn(nn.Conv1d(ch, ch, 5, stride=2, padding=2)), nn.LeakyReLU(0.2),
            sn(nn.Conv1d(ch, 2 * ch, 5, stride=2, padding=2)), nn.LeakyReLU(0.2),
            sn(nn.Conv1d(2 * ch, 2 * ch, 5, stride=2, padding=2)), nn.LeakyReLU(0.2),
            sn(nn.Conv1d(2 * ch, 4 * ch, 5, stride=2, padding=2)), nn.LeakyReLU(0.2))
        self.lin = sn(nn.Linear(8 * ch, 1))
        self.emb = sn(nn.Embedding(n_classes, 8 * ch))

    def forward(self, x, y):
        """Score a batch of segments, using the segment and its first difference as inputs."""
        d = F.pad(x[:, :, 1:] - x[:, :, :-1], (1, 0)) * 10.0
        h = self.body(torch.cat([x, d], dim=1))
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.lin(h)[:, 0] + (self.emb(y) * h).sum(dim=1)


def sample_with_grad(net, y, gs):
    """DDIM sampling (eta = 0) with gradient through the last K_GRAD steps only."""
    x = torch.randn((len(y), 1, args.seg_len), device=device)
    for i in reversed(range(len(STEPS))):
        t = int(STEPS[i])
        with torch.set_grad_enabled(i < K_GRAD):
            tt = torch.full((len(y),), t, dtype=torch.long, device=device)
            eps = torch.cat([predict_eps_cfg(net, x[y == c], tt[y == c], y[y == c], net.null_class_idx, g)
                             for c, g in gs]) if len(gs) > 1 else predict_eps_cfg(net, x, tt, y, net.null_class_idx, gs[0][1])
            ab = alpha_bar[t]
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1.0, 1.0)
            ab_prev = alpha_bar[int(STEPS[i - 1])] if i > 0 else torch.tensor(1.0, device=device)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
    return x


def real_segments(class_names):
    """Real segments per class index, scaled to the range from -1 to 1."""
    _, meta = B.pool()
    seg = np.load(os.path.join(B.HERE, "cache", "segments.npy"))
    return {ci: torch.from_numpy(seg[meta.cls.values == c][:, None, :] * 2.0 - 1.0).float().to(device)
            for ci, c in enumerate(class_names)}


def gen(net, ci, n, seed, gs, chunk=400):
    """Generate n segments of one class with guidance scale gs, in chunks to bound GPU memory."""
    torch.manual_seed(seed)
    parts = []
    for start in range(0, n, chunk):
        m = min(chunk, n - start)
        y = torch.full((m,), ci, dtype=torch.long, device=device)
        with torch.no_grad():
            x = sample_ddim(net, m, args.seg_len, y, alpha_bar, T, args.ddim_steps, net.null_class_idx, gs, device)
        parts.append((((x.cpu().numpy() + 1.0) / 2.0).clip(0, 1))[:, 0, :])
    return np.concatenate(parts).astype(np.float32)


def seg_score(net, class_names, real, seed=EVAL_SEED, n=EVAL_N):
    """Discriminator score per class between real and generated segments."""
    out = {}
    for ci, c in enumerate(class_names):
        r = ((real[ci][:, 0].cpu().numpy() + 1) / 2)
        rr = r[np.random.default_rng(seed).choice(len(r), min(n, len(r)), replace=False)]
        out[c] = float(B.metrics(rr, gen(net, ci, len(rr), seed, GUIDANCE[c]), seed)[2])
    return out


def train():
    """Fine-tune a copy of the segment model against the discriminator and save the best checkpoint."""
    os.makedirs(FT_DIR, exist_ok=True)
    net, ck = load_model(OFFICIAL)
    names = ck["class_names"]
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    disc = SegDisc(len(names)).to(device)
    opt_g = torch.optim.AdamW(net.parameters(), lr=LR_G, weight_decay=1e-4)
    opt_d = torch.optim.Adam(disc.parameters(), lr=LR_D, betas=(0.5, 0.999))
    real = real_segments(names)
    log = {"config": dict(iters=ITERS, batch=BATCH, k_grad=K_GRAD, w_adv=W_ADV, lr_g=LR_G, lr_d=LR_D), "evals": []}
    torch.manual_seed(0)
    g = torch.Generator(device="cpu").manual_seed(0)
    base = seg_score(ema, names, real)
    log["evals"].append({"iter": 0, "disc": base})
    best, best_it = np.mean(list(base.values())), 0
    torch.save({**ck, "state_dict": ema.state_dict()}, os.path.join(FT_DIR, "ft_best.pth"))
    print("iter 0", {k: round(v, 3) for k, v in base.items()}, "mean", round(best, 3), flush=True)
    t0 = time.time()
    for it in range(1, ITERS + 1):
        # Class-balanced batch, grouped by class so that every group is sampled at its own guidance scale.
        cls = torch.sort(torch.randint(0, len(names), (BATCH,), generator=g))[0].to(device)
        gs = [(c, GUIDANCE[names[c]]) for c in torch.unique(cls).tolist()]
        xr = torch.cat([real[c][torch.randint(0, len(real[c]), ((cls == c).sum().item(),), generator=g).to(device)]
                        for c, _ in gs])
        net.train()
        xf = sample_with_grad(net, cls, gs)
        # Discriminator step.
        ld = F.softplus(-disc(xr, cls)).mean() + F.softplus(disc(xf.detach(), cls)).mean()
        opt_d.zero_grad(set_to_none=True)
        ld.backward()
        opt_d.step()
        # Model step: denoising objective on the real batch plus the adversarial term on the samples.
        tt = torch.randint(0, T, (BATCH,), device=device)
        noise = torch.randn_like(xr)
        ab = alpha_bar[tt].view(-1, 1, 1)
        y_in = cls.clone()
        y_in[torch.rand(BATCH, device=device) < args.cfg_dropout] = net.null_class_idx
        l_mse = F.mse_loss(net(ab.sqrt() * xr + (1 - ab).sqrt() * noise, tt, y_in), noise)
        l_adv = F.softplus(-disc(xf, cls)).mean()
        loss = l_mse + W_ADV * l_adv
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt_g.step()
        with torch.no_grad():
            for s, m in zip(ema.parameters(), net.parameters()):
                s.mul_(EMA_DECAY).add_(m, alpha=1 - EMA_DECAY)
        if it % 20 == 0:
            print(f"iter {it} mse {l_mse.item():.4f} adv {l_adv.item():.3f} d {ld.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
        if it % EVAL_EVERY == 0:
            sc = seg_score(ema, names, real)
            log["evals"].append({"iter": it, "disc": sc})
            m = float(np.mean(list(sc.values())))
            print(f"iter {it}", {k: round(v, 3) for k, v in sc.items()}, "mean", round(m, 3), flush=True)
            torch.save({**ck, "state_dict": ema.state_dict()}, os.path.join(FT_DIR, f"ft_{it}.pth"))
            if m < best:
                best, best_it = m, it
                torch.save({**ck, "state_dict": ema.state_dict()}, os.path.join(FT_DIR, "ft_best.pth"))
            json.dump(log, open(os.path.join(B.HERE, "results", "exp13_finetune_train.json"), "w"), indent=1)
    log["best_iter"] = best_it
    json.dump(log, open(os.path.join(B.HERE, "results", "exp13_finetune_train.json"), "w"), indent=1)
    print("best iter", best_it, "mean", round(best, 3), flush=True)


def class_checkpoints():
    """Per-class checkpoint: the iteration with the lowest segment score of that class on the selection seed (0 = official)."""
    log = json.load(open(os.path.join(B.HERE, "results", "exp13_finetune_train.json")))
    best = {}
    for c in log["evals"][0]["disc"]:
        it = min(log["evals"], key=lambda e: (e["disc"][c], e["iter"]))["iter"]
        best[c] = it
    return best


def pools():
    """Pools of the evaluation seeds, sized as the official ones, each class from its own selected checkpoint."""
    os.makedirs(POOL_DIR, exist_ok=True)
    sel = class_checkpoints()
    json.dump(sel, open(os.path.join(B.HERE, "results", "exp13_finetune_selection.json"), "w"), indent=1)
    print("selected iterations", sel, flush=True)
    nets = {}
    for it in sorted(set(sel.values())):
        nets[it] = load_model(OFFICIAL if it == 0 else os.path.join(FT_DIR, f"ft_{it}.pth"))
        nets[it][0].eval()
    for c, it in sel.items():
        net, ck = nets[it]
        ci = ck["class_names"].index(c)
        for s in B.SEEDS:
            path = os.path.join(POOL_DIR, f"pool_{c}_{s}.npy")
            if os.path.exists(path):
                continue
            official = np.load(os.path.join(OFFICIAL_POOLS, f"pool_{c}_{s}.npy"))
            # A class whose best checkpoint is the official model keeps the official pool unchanged.
            np.save(path, official if it == 0 else gen(net, ci, len(official), s, GUIDANCE[c]))
            print("pool", c, s, len(official), "iter", it, flush=True)


def segeval():
    """Segment-level metrics of the official and fine-tuned pools against the real segments, six seeds."""
    _, meta = B.pool()
    seg = np.load(os.path.join(B.HERE, "cache", "segments.npy"))
    res = {}
    for c in B.CLASSES:
        r = seg[meta.cls.values == c]
        for name, d in (("official", OFFICIAL_POOLS), ("finetuned", POOL_DIR)):
            vals = []
            for s in B.SEEDS:
                rng = np.random.default_rng(s)
                n = min(len(r), B.N_MAX)
                p = np.load(os.path.join(d, f"pool_{c}_{s}.npy"))
                vals.append(B.metrics(r[rng.choice(len(r), n, replace=False)], p[rng.choice(len(p), n, replace=False)], s))
            v = np.array(vals)
            res[f"{c}|{name}"] = {"mean": np.nanmean(v, axis=0).tolist(), "std": np.nanstd(v, axis=0).tolist()}
            print(f"{c:17s} {name:9s} Fr {res[f'{c}|{name}']['mean'][0]:.4f} Disc {res[f'{c}|{name}']['mean'][2]:.3f}"
                  f"+-{res[f'{c}|{name}']['std'][2]:.3f}", flush=True)
    json.dump(res, open(os.path.join(B.HERE, "results", "exp13_finetune_seg.json"), "w"), indent=1)


def evaluate_windows():
    """Window-level protocol with the adopted compositions on the fine-tuned pools."""
    import exp6_junction  # noqa: F401  (registers TCS)
    import exp10_noise  # noqa: F401  (registers TCSn)
    import exp7_nasa_outside  # noqa: F401  (registers N3p)
    import nasa_eval as NE
    import tc_eval as E
    E.segments_for = lambda ctx, seed, n, rng: U.snap_constant_segments(
        U.match_constant_fraction(np.load(os.path.join(POOL_DIR, f"pool_{ctx.cname}_{seed}.npy")), n, ctx.share, rng))
    NE.gen_pool = lambda cname, seed: np.load(os.path.join(POOL_DIR, f"pool_{cname}_{seed}.npy"))
    suffix = "heldout" if (E.SPLIT == "channel" or NE.SPLIT == "channel") else "default"
    E.run(["Anomalies", "Rare_Events", "Comm_Gaps"], ["TCS", "TCSn"], f"exp13_ft_{suffix}_esa")
    NE.run(["Bias", "Drifting", "Erratic_Behavior", "Spikes"], ["N3", "N3p"], f"exp13_ft_{suffix}_nasa")


def cnn_windows():
    """CNN discriminator (exp5_xai) on the windows composed from the fine-tuned pools, default protocol."""
    import exp10_noise as NZ
    import exp5_xai as X
    import exp6_junction as J
    import exp7_nasa_outside as N7
    import nasa_eval as NE
    import tc_eval as E
    E.segments_for = lambda ctx, seed, n, rng: U.snap_constant_segments(
        U.match_constant_fraction(np.load(os.path.join(POOL_DIR, f"pool_{ctx.cname}_{seed}.npy")), n, ctx.share, rng))
    NE.gen_pool = lambda cname, seed: np.load(os.path.join(POOL_DIR, f"pool_{cname}_{seed}.npy"))
    path = os.path.join(B.HERE, "results", "exp13_ft_cnn.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    X.OUT = os.path.join(B.HERE, "exp13_finetune")
    os.makedirs(X.OUT, exist_ok=True)
    jobs = [(c, "TCS", lambda ctx, s, n, a: J.method(ctx, s, n, a, None, return_iv=True)) for c in ["Anomalies", "Rare_Events", "Comm_Gaps"]]
    jobs += [(c, "TCSn", lambda ctx, s, n, a: NZ.method(ctx, s, n, a, return_iv=True)) for c in ["Anomalies", "Rare_Events", "Comm_Gaps"]]
    jobs += [(c, m, (lambda md: lambda ctx, s, n, a: N7.method(ctx, s, n, a, md, return_iv=True))(md))
             for c in ["Bias", "Drifting", "Erratic_Behavior", "Spikes"] for m, md in (("N3", None), ("N3p", "paired"))]
    for cname, mname, fn in jobs:
        key = f"{cname}|{mname}"
        if key in res:
            continue
        t0 = time.time()
        nasa = mname.startswith("N3")
        ctx = NE.NCtx(cname) if nasa else E.Ctx(cname)
        iv_real = N7.class_intervals(cname) if nasa else np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
        X.CUR = f"{cname}_{mname}"
        rows = []
        for s in X.CNN_SEEDS:
            pick, allowed = NE.split_sets(ctx, s) if nasa else NZ.default_split(ctx, s)
            synth, iv_s = fn(ctx, s, len(pick), allowed)
            r = X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)
            r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
            rows.append(r)
        res[key] = rows
        json.dump(res, open(path, "w"), indent=1)
        print(f"[CNN] {cname:17s} {mname:4s} cnn {np.mean([r['disc'] for r in rows]):.3f}+-{np.std([r['disc'] for r in rows]):.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    {"train": train, "pools": pools, "segeval": segeval, "eval": evaluate_windows, "cnn": cnn_windows}[sys.argv[1]]()
