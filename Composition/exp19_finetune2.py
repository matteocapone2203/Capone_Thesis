"""
Fine-tuning of the segment model, second round: checkpoint selection on the
composed windows over several seeds, and a discriminator on the windows.

exp13_finetune selected, for every class, the checkpoint with the lowest
segment-level score on one sampling seed (at most 200 segments). That score is
noisy for the small classes and is not the quantity that is finally evaluated.
Here:

  selection  every checkpoint of a run (and the official model, iteration 0)
             samples the segment pools of SEL_SEEDS, three seeds disjoint from
             the evaluation seeds; the adopted composition (resampled-noise
             chain for ESA, paired background for NASA) is applied with the
             default protocol on those seeds, and each class takes the
             checkpoint with the lowest mean window score. The segment score
             on the same pools is recorded for comparison.
  win        fine-tuning as in exp13 with a second discriminator on the
             composed window: the generated segment (with gradient) is
             stretched on the interval of a real window of the class whose
             levels just outside the interval are closest to the segment
             ends, the outside part of that window is kept, and the window is
             normalized as the dataset (minimum to zero, range of the real
             window) and averaged to WIN_LEN samples. A projection
             discriminator separates these windows from real windows of the
             class. The model loss is the denoising objective plus W_ADV
             times the adversarial terms of the segment and of the window.
  winr       as win, with both adversarial terms restricted to Bias, Spikes
             and Rare_Events (the classes that the first fine-tuning did not
             improve); the denoising objective covers every class.

The configuration in use takes its Erratic_Behavior segments from the run
winr, checkpoint selected at iteration 300 (cache/ft19pools/winr). Training
settings are those of exp13_finetune (600 iterations, batch 28, K_GRAD 5,
adversarial weight 0.1, EMA 0.98, a checkpoint every 100 iterations); the
window discriminator works on windows averaged to WIN_LEN = 1000 samples.

The official checkpoint and pools are only read. Checkpoints go to
cache/ft19_<run>/, selection pools to cache/ft19sel/, evaluation pools to
cache/ft19pools/<run>/.

Usage: python exp19_finetune2.py train <win|winr>
       python exp19_finetune2.py selpools | select | pools | eval <seg|win|winr>
       ("seg" are the checkpoints of exp13_finetune; eval with TC_SPLIT=channel
       and NT_SPLIT=channel for the held-out protocol)
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import bs_common as B
import ConditionalDiffusionUNet_Unified as U
import exp13_finetune as F13

SEL_SEEDS = (100, 101, 102)
SEL_POOL = 600
WIN_LEN = 1000
N_CAND = 32
RESTRICT = ("Bias", "Spikes", "Rare_Events")
ESA = ("Anomalies", "Rare_Events", "Comm_Gaps")
device = F13.device


def ckpt_dir(run):
    """Checkpoint folder of a run ("seg" points to the checkpoints of exp13_finetune)."""
    return os.path.join(B.HERE, "cache", "ft" if run == "seg" else f"ft19_{run}")


def checkpoints(run):
    """Iterations of the stored checkpoints of a run, with 0 standing for the official model."""
    d = ckpt_dir(run)
    its = sorted(int(f[3:-4]) for f in os.listdir(d) if f.startswith("ft_") and f[3:-4].isdigit())
    return [0] + its


def ckpt_path(run, it):
    """Path of the checkpoint of a run at a given iteration (official checkpoint for iteration 0)."""
    return F13.OFFICIAL if it == 0 else os.path.join(ckpt_dir(run), f"ft_{it}.pth")


def sel_pool_path(run, it, c, s):
    """Path of the selection pool of a class and seed for a checkpoint of a run."""
    sub = "official" if it == 0 else f"{run}_{it}"
    return os.path.join(B.HERE, "cache", "ft19sel", sub, f"pool_{c}_{s}.npy")


def pool_size(c):
    """Number of segments in the official pool of a class (seed 0)."""
    return len(np.load(os.path.join(F13.OFFICIAL_POOLS, f"pool_{c}_0.npy"), mmap_mode="r"))


# ----------------------------------------------------------------------------------------------- training

def real_windows(names):
    """Real windows of every class averaged to WIN_LEN samples, their intervals and range, on the device."""
    import exp7_nasa_outside as N7
    import nasa_eval as NE
    import tc_eval as E
    f = B.L // WIN_LEN
    out = {}
    for ci, c in enumerate(names):
        if c in ESA:
            ctx = E.Ctx(c)
            iv = np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
        else:
            ctx = NE.NCtx(c)
            iv = N7.class_intervals(c).astype(int)
        x = ctx.real.astype(np.float32)
        ds = x.reshape(len(x), WIN_LEN, f).mean(axis=2)
        a = np.clip(iv[:, 0] // f, 0, WIN_LEN - 2)
        b = np.clip(iv[:, 1] // f + 1, a + 2, WIN_LEN)
        left = np.array([ds[i, max(a[i] - 2, 0):a[i]].mean() if a[i] >= 2 else np.nan for i in range(len(ds))])
        right = np.array([ds[i, b[i]:b[i] + 2].mean() if b[i] + 2 <= WIN_LEN else np.nan for i in range(len(ds))])
        out[ci] = dict(ds=torch.from_numpy(ds).to(device), a=a, b=b, ptp=np.ptp(x, axis=1),
                       out=np.column_stack([left, right]))
    return out


def compose_windows(xf, cls, wins, g):
    """Composed windows (with gradient through the segment) for generated segments xf in [-1, 1]."""
    s01 = (xf[:, 0] + 1.0) / 2.0
    ends = s01[:, [0, -1]].detach().cpu().numpy()
    out = []
    for i in range(len(xf)):
        W = wins[int(cls[i])]
        cand = torch.randint(0, len(W["a"]), (N_CAND,), generator=g).numpy()
        mis = np.nansum(np.abs(W["out"][cand] - ends[i]), axis=1)
        j = cand[int(np.argmin(mis))]
        a, b = int(W["a"][j]), int(W["b"][j])
        seg = F.interpolate(s01[i].view(1, 1, -1), size=b - a, mode="linear", align_corners=True)[0, 0]
        w = torch.cat([W["ds"][j, :a], seg, W["ds"][j, b:]])
        w = (w - w.min()) / (w.max() - w.min()).clamp_min(1e-6) * float(W["ptp"][j])
        out.append(w)
    return torch.stack(out)[:, None, :]


def real_window_batch(cls, wins, g):
    """Batch of real averaged windows, one random window of the class of each entry of cls."""
    return torch.stack([wins[int(c)]["ds"][int(torch.randint(0, len(wins[int(c)]["a"]), (1,), generator=g))]
                        for c in cls])[:, None, :]


def train(run):
    """Fine-tune the official segment model with the segment and window discriminators of a run."""
    out_dir = ckpt_dir(run)
    os.makedirs(out_dir, exist_ok=True)
    net, ck = F13.load_model(F13.OFFICIAL)
    names = ck["class_names"]
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    d_seg = F13.SegDisc(len(names)).to(device)
    d_win = F13.SegDisc(len(names)).to(device)
    opt_g = torch.optim.AdamW(net.parameters(), lr=F13.LR_G, weight_decay=1e-4)
    opt_d = torch.optim.Adam(list(d_seg.parameters()) + list(d_win.parameters()), lr=F13.LR_D, betas=(0.5, 0.999))
    real = F13.real_segments(names)
    wins = real_windows(names)
    adv_cls = [names.index(c) for c in (RESTRICT if run == "winr" else names)]
    log = {"config": dict(run=run, iters=F13.ITERS, batch=F13.BATCH, k_grad=F13.K_GRAD, w_adv=F13.W_ADV,
                          win_len=WIN_LEN, adv_classes=[names[c] for c in adv_cls]), "loss": []}
    torch.manual_seed(0)
    g = torch.Generator(device="cpu").manual_seed(0)
    t0 = time.time()
    for it in range(1, F13.ITERS + 1):
        # Adversarial batch from the classes of the run; denoising batch from every class.
        cls = torch.sort(torch.tensor(adv_cls)[torch.randint(0, len(adv_cls), (F13.BATCH,), generator=g)])[0].to(device)
        gs = [(c, F13.GUIDANCE[names[c]]) for c in torch.unique(cls).tolist()]
        xr = torch.cat([real[c][torch.randint(0, len(real[c]), ((cls == c).sum().item(),), generator=g).to(device)]
                        for c, _ in gs])
        net.train()
        xf = F13.sample_with_grad(net, cls, gs)
        wf = compose_windows(xf, cls, wins, g)
        wr = real_window_batch(cls, wins, g)
        ld = (F.softplus(-d_seg(xr, cls)).mean() + F.softplus(d_seg(xf.detach(), cls)).mean()
              + F.softplus(-d_win(wr, cls)).mean() + F.softplus(d_win(wf.detach(), cls)).mean())
        opt_d.zero_grad(set_to_none=True)
        ld.backward()
        opt_d.step()
        cm = torch.sort(torch.randint(0, len(names), (F13.BATCH,), generator=g))[0].to(device)
        xm = torch.cat([real[c][torch.randint(0, len(real[c]), ((cm == c).sum().item(),), generator=g).to(device)]
                        for c in torch.unique(cm).tolist()])
        tt = torch.randint(0, F13.T, (F13.BATCH,), device=device)
        noise = torch.randn_like(xm)
        ab = F13.alpha_bar[tt].view(-1, 1, 1)
        y_in = cm.clone()
        y_in[torch.rand(F13.BATCH, device=device) < F13.args.cfg_dropout] = net.null_class_idx
        l_mse = F.mse_loss(net(ab.sqrt() * xm + (1 - ab).sqrt() * noise, tt, y_in), noise)
        l_seg = F.softplus(-d_seg(xf, cls)).mean()
        l_win = F.softplus(-d_win(wf, cls)).mean()
        loss = l_mse + F13.W_ADV * (l_seg + l_win)
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt_g.step()
        with torch.no_grad():
            for s, m in zip(ema.parameters(), net.parameters()):
                s.mul_(F13.EMA_DECAY).add_(m, alpha=1 - F13.EMA_DECAY)
        if it % 20 == 0:
            log["loss"].append([it, l_mse.item(), l_seg.item(), l_win.item(), ld.item()])
            print(f"iter {it} mse {l_mse.item():.4f} seg {l_seg.item():.3f} win {l_win.item():.3f} d {ld.item():.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        if it % F13.EVAL_EVERY == 0:
            torch.save({**ck, "state_dict": ema.state_dict()}, os.path.join(out_dir, f"ft_{it}.pth"))
            json.dump(log, open(os.path.join(B.HERE, "results", f"exp19_train_{run}.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------- selection

def selpools(run):
    """Sample the selection pools of every checkpoint of a run on the selection seeds."""
    for it in checkpoints(run):
        todo = [(c, s) for c in B.CLASSES for s in SEL_SEEDS if not os.path.exists(sel_pool_path(run, it, c, s))]
        if not todo:
            continue
        net, ck = F13.load_model(ckpt_path(run, it))
        net.eval()
        t0 = time.time()
        for c, s in todo:
            p = sel_pool_path(run, it, c, s)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.save(p, F13.gen(net, ck["class_names"].index(c), min(pool_size(c), SEL_POOL), s, F13.GUIDANCE[c]))
        print(f"selection pools {run} iter {it} ({time.time() - t0:.0f}s)", flush=True)
        del net
        torch.cuda.empty_cache()


def use_pools(path_fn):
    """Point the compositions in use at the pools given by path_fn(class, seed)."""
    import nasa_eval as NE
    import tc_eval as E
    E.segments_for = lambda ctx, seed, n, rng: U.snap_constant_segments(
        U.match_constant_fraction(np.load(path_fn(ctx.cname, seed)), n, ctx.share, rng))
    NE.gen_pool = lambda cname, seed: np.load(path_fn(cname, seed))


def window_score(cname, seeds):
    """Random-forest window score of the composition in use for a class, one value per seed."""
    import exp10_noise as NZ
    import exp7_nasa_outside as N7
    import nasa_eval as NE
    import tc_eval as E
    vals = []
    if cname in ESA:
        ctx = E.Ctx(cname)
        for s in seeds:
            pick, allowed = NZ.default_split(ctx, s)
            vals.append(B.metrics(ctx.real[pick], NZ.method(ctx, s, len(pick), allowed), s)[2])
    else:
        ctx = NE.NCtx(cname)
        for s in seeds:
            pick, allowed = NE.split_sets(ctx, s)
            vals.append(B.metrics(ctx.real[pick], N7.method(ctx, s, len(pick), allowed, "paired"), s)[2])
    return vals


def segment_score(cname, path_fn, seeds):
    """Random-forest segment score of the pools given by path_fn against the real segments of a class."""
    _, meta = B.pool()
    seg = np.load(os.path.join(B.HERE, "cache", "segments.npy"))
    r = seg[meta.cls.values == cname]
    vals = []
    for s in seeds:
        rng = np.random.default_rng(s)
        n = min(len(r), B.N_MAX)
        p = np.load(path_fn(cname, s))
        vals.append(B.metrics(r[rng.choice(len(r), n, replace=False)], p[rng.choice(len(p), n, replace=False)], s)[2])
    return vals


def select(run):
    """Score every checkpoint of a run and keep, per class, the one with the lowest mean window score."""
    path = os.path.join(B.HERE, "results", f"exp19_select_{run}.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for it in checkpoints(run):
        use_pools(lambda c, s, it=it: sel_pool_path(run, it, c, s))
        for c in B.CLASSES:
            key = f"{c}|{it}"
            if key in res:
                continue
            w = window_score(c, SEL_SEEDS)
            sg = segment_score(c, lambda cc, s, it=it: sel_pool_path(run, it, cc, s), SEL_SEEDS)
            res[key] = dict(window=w, segment=sg)
            json.dump(res, open(path, "w"), indent=1)
            print(f"{run} iter {it:4d} {c:17s} window {np.mean(w):.3f}+-{np.std(w):.3f} segment {np.mean(sg):.3f}",
                  flush=True)
    sel = {}
    for c in B.CLASSES:
        its = sorted(int(k.split("|")[1]) for k in res if k.startswith(c + "|"))
        sel[c] = min(its, key=lambda i: (np.mean(res[f"{c}|{i}"]["window"]), i))
    json.dump(sel, open(os.path.join(B.HERE, "results", f"exp19_selection_{run}.json"), "w"), indent=1)
    print("selected", sel, flush=True)
    return sel


# --------------------------------------------------------------------------------------------- evaluation

def pool_dir(run):
    """Folder of the evaluation pools of a run."""
    return os.path.join(B.HERE, "cache", "ft19pools", run)


def pools(run):
    """Write the evaluation pools of a run from the selected checkpoint of every class."""
    sel = json.load(open(os.path.join(B.HERE, "results", f"exp19_selection_{run}.json")))
    os.makedirs(pool_dir(run), exist_ok=True)
    for c, it in sel.items():
        net = None
        for s in B.SEEDS:
            path = os.path.join(pool_dir(run), f"pool_{c}_{s}.npy")
            if os.path.exists(path):
                continue
            official = np.load(os.path.join(F13.OFFICIAL_POOLS, f"pool_{c}_{s}.npy"))
            if it == 0:
                np.save(path, official)
                continue
            if net is None:
                net, ck = F13.load_model(ckpt_path(run, it))
                net.eval()
            np.save(path, F13.gen(net, ck["class_names"].index(c), len(official), s, F13.GUIDANCE[c]))
            print("pool", run, c, s, "iter", it, flush=True)
        del net
        torch.cuda.empty_cache()


def evaluate(run):
    """Evaluate the compositions in use with the pools of a run on the ESA and NASA classes."""
    import exp10_noise  # noqa: F401  (registers TCSn)
    import exp7_nasa_outside  # noqa: F401  (registers N3p)
    import nasa_eval as NE
    import tc_eval as E
    use_pools(lambda c, s: os.path.join(pool_dir(run), f"pool_{c}_{s}.npy"))
    suffix = "heldout" if (E.SPLIT == "channel" or NE.SPLIT == "channel") else "default"
    E.run(list(ESA), ["TCSn"], f"exp19_{run}_{suffix}_esa")
    NE.run(["Bias", "Drifting", "Erratic_Behavior", "Spikes"], ["N3p"], f"exp19_{run}_{suffix}_nasa")


if __name__ == "__main__":
    cmd, run = sys.argv[1], sys.argv[2]
    {"train": train, "selpools": selpools, "select": select, "pools": pools, "eval": evaluate}[cmd](run)
