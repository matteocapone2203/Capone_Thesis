"""
Training of the shape generator conditioned on the time plan (shape_model.py).

Data: data/canvases.npy with its masks and metadata (prepare_canvases.py merge).
Only the train split is used; the held-out incidents stay out for the copying
test.

Sampling: every class has the same mass; inside a class, every domain has a
mass proportional to the square root of its number of incidents (large domains
do not drown small ones, small ones are not repeated without limit); inside a
domain, every incident has the same mass, shared by its canvases, so that an
incident seen on many channels does not dominate.

Recipe of the existing generators: linear betas between 1e-4 and 0.02 over 500
steps, AdamW with weight decay 1e-4, linear warm-up and cosine decay, gradient
clipping at 1.0, EMA of the weights, dropout of class and domain to the null
indices with probability CFG_DROPOUT. Values are mapped to [-1, 1].

Usage: python train_shapes.py selfcheck
       python train_shapes.py train <tag> [--steps S] [--batch B] [--save-every N] [--stop-after N]
       SHAPES_CPU=1 python train_shapes.py smoke    (a few steps of a small network on the CPU)
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MODELS = os.path.join(HERE, "models")
LOGS = os.path.join(HERE, "logs")

T_STEPS = 500
LR = 2e-4
BASE_CH = 64
CH_MULTS = (1, 2, 4)
EMA_DECAY = 0.995
CFG_DROPOUT = 0.1
SEED = 42


def training_set():
    """Arrays, metadata and sampling weights of the train split."""
    from shape_model import CLASSES, PARTS

    meta = pd.read_csv(os.path.join(DATA, "canvases_meta.csv"))
    x = np.load(os.path.join(DATA, "canvases.npy"))
    ev = np.load(os.path.join(DATA, "event_mask.npy"))
    va = np.load(os.path.join(DATA, "valid_mask.npy"))
    if not (len(meta) == len(x) == len(ev) == len(va)):
        raise RuntimeError("canvases, masks and metadata differ in length")
    keep = (meta["split"] == "train").to_numpy()
    meta, x, ev, va = meta[keep].reset_index(drop=True), x[keep], ev[keep], va[keep]
    domains = sorted(meta["domain"].unique())
    unknown = set(meta["cls"]) - set(CLASSES)
    if unknown:
        raise RuntimeError(f"classes outside the list: {unknown}")
    w = np.zeros(len(meta))
    for c, g in meta.groupby("cls"):
        inc = g.groupby("domain")["incident"].nunique()
        dom_mass = np.sqrt(inc) / np.sqrt(inc).sum()
        for d, h in g.groupby("domain"):
            per_inc = dom_mass[d] / h["incident"].nunique()
            sizes = h.groupby("incident")["incident"].transform("size")
            w[h.index] = per_inc / sizes.to_numpy()
    w /= w.sum()
    idx = dict(cls=np.array([CLASSES.index(c) for c in meta["cls"]]),
               dom=np.array([domains.index(d) for d in meta["domain"]]),
               part=np.array([PARTS.index(p) for p in meta["part"]]),
               lf=np.round(np.log2(meta["f"].to_numpy())).astype(int))
    return x, ev, va, meta, idx, w, domains


def selfcheck():
    """Sanity checks of the training set: finite values in range, masks and weights consistent."""
    from shape_model import CLASSES

    x, ev, va, meta, idx, w, domains = training_set()
    if not np.isfinite(x).all() or x.min() < -1e-6 or x.max() > 1 + 1e-6:
        raise RuntimeError("canvases outside [0, 1] or not finite")
    if (ev.sum(1) == 0).any():
        raise RuntimeError("canvases without event points")
    mass = pd.Series(w).groupby(meta["cls"]).sum()
    if not np.allclose(mass.to_numpy(), 1.0 / len(mass)):
        raise RuntimeError(f"class masses differ: {mass.to_dict()}")
    tab = pd.DataFrame(dict(cls=meta["cls"], domain=meta["domain"], w=w)).groupby(["cls", "domain"]).agg(
        canvases=("w", "size"), mass=("w", "sum")).reset_index()
    print(tab.to_string(), flush=True)
    print(f"train canvases {len(x)}, domains {domains}, classes present "
          f"{sorted(set(meta['cls']), key=CLASSES.index)}, log2 f range {idx['lf'].min()} to {idx['lf'].max()}",
          flush=True)
    print("selfcheck passed", flush=True)


def train(tag, steps, batch, save_every, stop_after, small=False):
    """Train the plan-conditioned shape generator and save checkpoints."""
    import torch
    import torch.optim as optim
    from shape_model import EMA, CLASSES, PlanConditionedUNet1D, masked_loss, schedule

    model_file, resume = os.path.join(MODELS, f"{tag}.pth"), os.path.join(MODELS, f"resume_{tag}.pth")
    if os.path.exists(model_file):
        print("already trained", model_file, flush=True)
        return
    os.makedirs(MODELS, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    cpu = os.environ.get("SHAPES_CPU", "") == "1"
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    x, ev, va, meta, idx, w, domains = training_set()
    data = torch.tensor(x[:, None, :] * 2.0 - 1.0, dtype=torch.float32, device=device)
    evt = torch.tensor(ev[:, None, :], dtype=torch.float32, device=device)
    vat = torch.tensor(va[:, None, :], dtype=torch.float32, device=device)
    cond = {k: torch.tensor(v, dtype=torch.long, device=device) for k, v in idx.items()}
    weights = torch.tensor(w, dtype=torch.float64)
    base_ch, mults = (16, (1, 2)) if small else (BASE_CH, CH_MULTS)
    model = PlanConditionedUNet1D(len(CLASSES), len(domains), base_ch=base_ch, ch_mults=mults).to(device)
    ema = EMA(model, decay=EMA_DECAY)
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    warm = max(1, min(1000, steps // 20))
    sched = optim.lr_scheduler.SequentialLR(
        opt, [optim.lr_scheduler.LinearLR(opt, start_factor=1e-3, end_factor=1.0, total_iters=warm),
              optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps - warm))], milestones=[warm])
    ab_all = schedule(T_STEPS, device)
    start, log, done = 0, [], 0.0
    if os.path.exists(resume):
        st = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        ema.shadow.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["rng_cpu"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(st["rng_cuda"].cpu())
        start, log, done = st["step"], st["log"], st["minutes"]
        print(f"resumed at step {start} ({done:.1f} min)", flush=True)
    print(f"device {device}, train canvases {len(x)}, domains {len(domains)}, {steps} steps of {batch}", flush=True)
    t0, tot, nb = time.time(), 0.0, 0
    block = 2000
    draws = None
    for step in range(start, steps):
        k = (step - start) % block
        if k == 0:
            draws = torch.multinomial(weights, block * batch, replacement=True).view(block, batch)
        b = draws[k].to(device)
        x0, e, v = data[b], evt[b], vat[b]
        c, d, p, lf = cond["cls"][b].clone(), cond["dom"][b].clone(), cond["part"][b], cond["lf"][b]
        drop = torch.rand(len(b), device=device) < CFG_DROPOUT
        c[drop], d[drop] = model.null_class, model.null_domain
        t = torch.randint(0, T_STEPS, (len(b),), device=device)
        noise = torch.randn_like(x0)
        ab = ab_all[t].view(-1, 1, 1)
        opt.zero_grad(set_to_none=True)
        loss = masked_loss(model(ab.sqrt() * x0 + (1 - ab).sqrt() * noise, t, e, v, c, d, p, lf), noise, v)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model)
        tot = tot + loss.detach()
        nb += 1
        minutes = done + (time.time() - t0) / 60
        if (step + 1) % 5000 == 0 or step == start or step + 1 == steps:
            log.append((step + 1, float(tot) / max(nb, 1), minutes))
            print(f"step {step + 1}/{steps} loss {log[-1][1]:.5f} {minutes:.1f} min", flush=True)
            tot, nb = 0.0, 0
        if (step + 1) % save_every == 0 and step + 1 < steps:
            torch.save(dict(model=model.state_dict(), ema=ema.shadow.state_dict(), opt=opt.state_dict(),
                            sched=sched.state_dict(), rng_cpu=torch.get_rng_state(),
                            rng_cuda=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                            step=step + 1, log=log, minutes=minutes), resume + ".tmp")
            os.replace(resume + ".tmp", resume)
        if stop_after and step + 1 == stop_after:
            print(f"stopped after step {step + 1}", flush=True)
            return
    torch.save(dict(state_dict=ema.shadow.state_dict(), classes=CLASSES, domains=domains, base_ch=base_ch,
                    ch_mults=list(mults), steps=steps, batch=batch, log=log, timesteps=T_STEPS,
                    cfg_dropout=CFG_DROPOUT), model_file + ".tmp")
    os.replace(model_file + ".tmp", model_file)
    print("saved", model_file, flush=True)


def smoke():
    """A few CPU steps of a small network, one resume and one sampling call."""
    import torch
    from shape_model import load, sample

    tag = "smoke_cpu"
    for f in (f"{tag}.pth", f"resume_{tag}.pth"):
        p = os.path.join(MODELS, f)
        if os.path.exists(p):
            os.remove(p)
    train(tag, steps=6, batch=4, save_every=3, stop_after=3, small=True)
    train(tag, steps=6, batch=4, save_every=3, stop_after=0, small=True)
    model, st = load(os.path.join(MODELS, f"{tag}.pth"))
    ev = torch.zeros(2, 512)
    ev[:, 100:300] = 1
    out = sample(model, ev, torch.tensor([0, 6]), torch.tensor([0, 1]), torch.tensor([0, 0]), torch.tensor([3, 0]),
                 steps=4)
    print("sample", out.shape, float(out.min()), float(out.max()), flush=True)
    for f in (f"{tag}.pth", f"resume_{tag}.pth"):
        p = os.path.join(MODELS, f)
        if os.path.exists(p):
            os.remove(p)
    print("smoke passed", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selfcheck", "train", "smoke"])
    ap.add_argument("tag", nargs="?")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--stop-after", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "selfcheck":
        selfcheck()
    elif a.cmd == "smoke":
        smoke()
    else:
        if not a.tag:
            raise SystemExit("a tag is required")
        os.makedirs(LOGS, exist_ok=True)
        train(a.tag, a.steps, a.batch, a.save_every, a.stop_after)
