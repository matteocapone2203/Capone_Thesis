"""
Class-conditional diffusion model of the NASA windows at native resolution.

The NASA windows are 250 samples long and already cropped around the fault;
the model generates the whole native window (classes Bias, Drifting,
Erratic_Behavior, Spikes), which is then upsampled to the common length with
the same linear resampling used when the windows are loaded. Architecture,
noise schedule, classifier-free-guidance dropout and DDIM sampler are those of
ConditionalDiffusionUNet_ProofOfConcept.py; the official checkpoint is not used.

Usage:
  python nasa_native_train.py train <tag> [--split all|ch<seed>] [--epochs E] [--minutes M]
  python nasa_native_train.py sample <tag> [--gs G] [--n N]
With --split ch<seed> the model is trained only on the windows of the channels
that the channel split of nasa_eval.py (NT_SPLIT=channel, same seed) assigns to
the pairing bank, so the reference half is never seen in training.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import bs_common as B

sys.path.insert(0, os.path.join(B.REPO_ROOT, "Scripts", "Diffusion"))
from ConditionalDiffusionUNet_ProofOfConcept import ConditionalUNet1D, sample_ddim  # noqa: E402
from DiffusionUNet_ProofOfConcept import EMA  # noqa: E402

CLASSES = ["Bias", "Drifting", "Erratic_Behavior", "Spikes"]
NATIVE = 250
T_STEPS = 500
CACHE = os.path.join(B.HERE, "cache", "nasa_native")
os.makedirs(CACHE, exist_ok=True)


def channel_half(meta, seed):
    """Boolean mask of the reference half of the channels, drawn exactly as in nasa_eval.split_sets."""
    ch = np.unique(meta.channel.values)
    rng = np.random.default_rng(seed)
    half = set(rng.choice(ch, len(ch) // 2, replace=False))
    return np.array([c in half for c in meta.channel.values])


def load_native(split="all"):
    xs, ys = [], []
    for k, c in enumerate(CLASSES):
        _, meta = B.real_class(c)
        keep = np.ones(len(meta), dtype=bool)
        if split.startswith("ch"):
            keep = ~channel_half(meta, int(split[2:]))
        for p in meta.path[keep]:
            xs.append(np.load(p).squeeze().astype(np.float32))
            ys.append(k)
    return np.stack(xs), np.array(ys)


def schedule(device):
    beta = torch.linspace(0.0001, 0.02, T_STEPS, device=device)
    return torch.cumprod(1.0 - beta, dim=0)


def train(tag, split, epochs, minutes, batch, lr, base_ch, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = load_native(split)
    counts = np.bincount(y, minlength=len(CLASSES))
    print(f"split {split}: {len(x)} windows, per class {dict(zip(CLASSES, counts.tolist()))}", flush=True)
    data = torch.tensor(x[:, None, :] * 2.0 - 1.0, device=dev)
    lab = torch.tensor(y, device=dev)
    w = torch.tensor(1.0 / counts[y], dtype=torch.double)
    alpha_bar = schedule(dev)
    model = ConditionalUNet1D(num_classes=len(CLASSES), base_ch=base_ch).to(dev)
    ema = EMA(model, decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(x) / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    print(f"parameters {sum(p.numel() for p in model.parameters()):,}", flush=True)
    t0, log = time.time(), []
    for ep in range(epochs):
        model.train()
        idx = torch.multinomial(w, len(x), replacement=True).to(dev)
        tot = torch.zeros((), device=dev)
        for i in range(0, len(x), batch):
            b = idx[i:i + batch]
            x0, yb = data[b], lab[b].clone()
            yb[torch.rand(len(b), device=dev) < 0.1] = model.null_class_idx
            t = torch.randint(0, T_STEPS, (len(b),), device=dev)
            noise = torch.randn_like(x0)
            ab = alpha_bar[t].view(-1, 1, 1)
            xt = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
            opt.zero_grad(set_to_none=True)
            # Full precision: half-precision kernels produce NaN losses on this GPU family.
            loss = nn.functional.mse_loss(model(xt, t, yb), noise)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model)
            tot += loss.detach()
        if (ep + 1) % 50 == 0 or ep == 0:
            el = (time.time() - t0) / 60
            l = (tot / steps_per_epoch).item()
            log.append((ep + 1, l, el))
            print(f"epoch {ep + 1}/{epochs} loss {l:.5f} {el:.1f} min", flush=True)
            if el > minutes:
                print("time budget reached", flush=True)
                break
    torch.save(dict(state=ema.shadow.state_dict(), classes=CLASSES, base_ch=base_ch, split=split, log=log),
               os.path.join(CACHE, f"{tag}.pth"))
    print("saved", flush=True)


@torch.no_grad()
def sample(tag, gs, n, seeds, steps):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(os.path.join(CACHE, f"{tag}.pth"), map_location=dev)
    model = ConditionalUNet1D(num_classes=len(CLASSES), base_ch=ck["base_ch"]).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    alpha_bar = schedule(dev)
    for k, c in enumerate(CLASSES):
        for s in seeds:
            torch.manual_seed(1000 + s)
            out = []
            for i in range(0, n, 200):
                m = min(200, n - i)
                yv = torch.full((m,), k, dtype=torch.long, device=dev)
                xs = sample_ddim(model, m, NATIVE, yv, alpha_bar, T_STEPS, steps, model.null_class_idx, gs, dev)
                out.append(((xs[:, 0].float().cpu().numpy() + 1) / 2).clip(0, 1))
            np.save(os.path.join(CACHE, f"pool_{tag}_g{gs:g}_{c}_{s}.npy"), np.concatenate(out))
        print(c, "done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "sample"])
    ap.add_argument("tag")
    ap.add_argument("--split", default="all")
    ap.add_argument("--epochs", type=int, default=4000)
    ap.add_argument("--minutes", type=float, default=90)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base-ch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gs", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--steps", type=int, default=100)
    a = ap.parse_args()
    if a.mode == "train":
        train(a.tag, a.split, a.epochs, a.minutes, a.batch, a.lr, a.base_ch, a.seed)
    else:
        sample(a.tag, a.gs, a.n, [int(v) for v in a.seeds.split(",")], a.steps)
