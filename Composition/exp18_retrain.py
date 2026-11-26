"""
Segment model retrained without the evaluation windows.

The official model is trained on every real window, including those that the
held-out protocol later uses as reference, so the generator has seen the test
channels even when the pairing bank has not. Here a copy of the model is
trained from scratch with the official recipe (architecture, schedule,
optimizer, warm-up and cosine decay, EMA, classifier-free guidance dropout,
scarce-class augmentation, 800 epochs) on the cached real segments, after
removing one part of the data:

  ch<k>      for every class, the reference half of the channels drawn by the
             held-out protocol with seed k (tc_eval.run, nasa_eval.split_sets)
  mission<M> the ESA windows of mission M (all NASA windows are kept)

The official checkpoint and pools are only read; weights and pools are written
to cache/retrain/. Pools follow MatchedBackgroundEvaluation/mb_eval.py: three
times min(N, 400) segments per class and seed, torch seed equal to the
evaluation seed, adopted per-class guidance.

Evaluation ("eval") on the excluded part, against the same real reference and
the same pairing bank, with the segments of the official model and of the
retrained one composed by the adopted methods (ESA: resampled-noise chain
composition; NASA: background paired with a real window):

  ch<k>      reference windows from the excluded half of every class (at most
             400, drawn with the evaluation seed), pairing bank from the other
             half; the channel split is fixed (seed k) for all evaluation seeds
  mission<M> reference windows of mission M (at most 400), pairing bank from
             the other missions (ESA classes with at least 40 windows in M)

Usage: python exp18_retrain.py train <ch0|missionM1|...> [--epochs E]
       python exp18_retrain.py pools <tag>
       python exp18_retrain.py eval <tag>
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

import bs_common as B

RT_DIR = os.path.join(B.HERE, "cache", "retrain")
GUIDANCE = {"Bias": 2.0, "Drifting": 1.0, "Erratic_Behavior": 1.5, "Spikes": 1.5,
            "Anomalies": 1.0, "Rare_Events": 2.0, "Comm_Gaps": 1.0}
MIN_MISSION = 40


def channel_half(meta, seed):
    """Reference half of the channels of one class, drawn as in the held-out protocol."""
    ch = np.unique(meta.channel.values)
    half = set(np.random.default_rng(seed).choice(ch, len(ch) // 2, replace=False))
    return np.array([c in half for c in meta.channel.values])


def excluded(cname, tag):
    """Boolean mask over the real windows of a class: True for the windows removed from training."""
    _, meta = B.real_class(cname)
    if tag.startswith("ch"):
        return channel_half(meta, int(tag[2:]))
    if tag.startswith("mission"):
        return (meta.source.values == "ESA") & (meta.mission.values == tag[len("mission"):])
    raise ValueError(tag)


def training_segments(tag, names):
    """Cached real segments of the kept windows, with labels in the class order of the official checkpoint."""
    _, meta = B.pool()
    seg = np.load(os.path.join(B.HERE, "cache", "segments.npy"))
    xs, ys = [], []
    for ci, c in enumerate(names):
        idx = np.flatnonzero(meta.cls.values == c)
        keep = idx[~excluded(c, tag)]
        xs.append(seg[keep])
        ys.append(np.full(len(keep), ci, dtype=np.int64))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)


def train(tag, epochs):
    """Retrain the segment model without the evaluation windows and save the checkpoint."""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import ConditionalDiffusionUNet_Unified as U
    from ConditionalDiffusionUNet_ProofOfConcept import ConditionalUNet1D
    from DiffusionUNet_ProofOfConcept import EMA

    args = U.build_arg_parser().parse_args([])
    os.makedirs(RT_DIR, exist_ok=True)
    official = torch.load(os.path.join(B.TESI, "Scripts", "Diffusion", "ConditionalDiffusionUNet_Unified.pth"),
                          map_location="cpu", weights_only=False)
    names = official["class_names"]
    B.cu.set_seed(args.seed)
    device = B.cu.get_device(False)
    seg, lab = training_segments(tag, names)
    print("kept real segments per class", dict(zip(names, np.bincount(lab, minlength=len(names)).tolist())), flush=True)
    seg, lab = U.augment_segments_if_scarce(seg, lab, len(names), args.augment_threshold, args.seed)
    n = len(seg)
    print(f"training segments after augmentation: {n}", flush=True)
    data = torch.tensor(seg[:, None, :] * 2.0 - 1.0, device=device)
    labels = torch.tensor(lab, device=device)
    counts = torch.bincount(torch.tensor(lab), minlength=len(names)).float()
    weights = (1.0 / counts[torch.tensor(lab)]).double()
    T = args.timesteps
    alpha_bar = torch.cumprod(1.0 - torch.linspace(0.0001, 0.02, T, device=device), dim=0)
    model = ConditionalUNet1D(num_classes=len(names), base_ch=args.base_ch).to(device)
    ema = EMA(model, decay=args.ema_decay)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total = epochs * math.ceil(n / args.batch_size)
    warm = max(1, min(200, total // 20))
    sched = optim.lr_scheduler.SequentialLR(
        opt, [optim.lr_scheduler.LinearLR(opt, start_factor=1e-3, end_factor=1.0, total_iters=warm),
              optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warm)], milestones=[warm])
    t0, log = time.time(), []
    for ep in range(epochs):
        model.train()
        idx = torch.multinomial(weights, n, replacement=True)
        tot, nb = torch.zeros((), device=device), 0
        for i in range(0, n, args.batch_size):
            b = idx[i:i + args.batch_size].to(device)
            x0, y = data[b], labels[b].clone()
            y[torch.rand(len(b), device=device) < args.cfg_dropout] = model.null_class_idx
            t = torch.randint(0, T, (len(b),), device=device)
            noise = torch.randn_like(x0)
            ab = alpha_bar[t].view(-1, 1, 1)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(ab.sqrt() * x0 + (1 - ab).sqrt() * noise, t, y), noise)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model)
            tot += loss.detach()
            nb += 1
        if (ep + 1) % 50 == 0 or ep == 0:
            log.append((ep + 1, (tot / nb).item(), (time.time() - t0) / 60))
            print(f"epoch {ep + 1}/{epochs} loss {log[-1][1]:.5f} {log[-1][2]:.1f} min", flush=True)
    torch.save({**{k: v for k, v in official.items() if k != "state_dict"}, "state_dict": ema.shadow.state_dict(),
                "excluded": tag, "epochs": epochs, "log": log}, os.path.join(RT_DIR, f"{tag}.pth"))
    print("saved", flush=True)


def pools(tag):
    """Generate the segment pools of a retrained checkpoint."""
    import torch
    import exp13_finetune as F
    net, ck = F.load_model(os.path.join(RT_DIR, f"{tag}.pth"))
    net.eval()
    out = os.path.join(RT_DIR, f"pools_{tag}")
    os.makedirs(out, exist_ok=True)
    for ci, c in enumerate(ck["class_names"]):
        for s in B.SEEDS:
            path = os.path.join(out, f"pool_{c}_{s}.npy")
            if os.path.exists(path):
                continue
            n = len(np.load(os.path.join(F.OFFICIAL_POOLS, f"pool_{c}_{s}.npy"), mmap_mode="r"))
            np.save(path, F.gen(net, ci, n, s, GUIDANCE[c]))
        print("pools", c, flush=True)
    torch.cuda.empty_cache()


def official_pool(cname, seed):
    """Segment pool of the original model for one class and seed."""
    return np.load(os.path.join(B.TESI, "MatchedBackgroundEvaluation", "pools", f"pool_{cname}_{seed}.npy"))


def evaluate(tag):
    """Standard metrics on the excluded part, official versus retrained segments, same reference and bank."""
    import ConditionalDiffusionUNet_Unified as U
    import exp10_noise as NZ
    import exp7_nasa_outside as EO
    import nasa_eval as NE
    import tc_eval as E

    rt = os.path.join(RT_DIR, f"pools_{tag}")
    sources = {"official": official_pool, "retrained": lambda c, s: np.load(os.path.join(rt, f"pool_{c}_{s}.npy"))}
    path = os.path.join(B.HERE, "results", f"exp18_{tag}.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for cname in B.CLASSES:
        nasa = B.SOURCE[cname] == "NASA"
        if tag.startswith("mission") and nasa:
            continue
        ctx = NE.NCtx(cname) if nasa else E.Ctx(cname)
        ex = excluded(cname, tag)
        if ex.sum() < MIN_MISSION:
            continue
        for sname, src in sources.items():
            key = f"{cname}|{sname}"
            if key in res:
                continue
            t0 = time.time()
            vals = []
            for s in B.SEEDS:
                pick = np.flatnonzero(ex)
                if len(pick) > B.N_MAX:
                    pick = np.sort(np.random.default_rng(s).choice(pick, B.N_MAX, replace=False))
                allowed = ~ex
                if nasa:
                    NE.gen_pool = lambda c, sd, f=src: f(c, sd)
                    synth = EO.method(ctx, s, len(pick), allowed, "paired")
                else:
                    E.segments_for = lambda cx, sd, n, rng, f=src: U.snap_constant_segments(
                        U.match_constant_fraction(f(cx.cname, sd), n, cx.share, rng))
                    synth = NZ.method(ctx, s, len(pick), allowed)
                vals.append(B.metrics(ctx.real[pick], synth, s))
            v = np.array(vals, dtype=float)
            res[key] = dict(mean=np.nanmean(v, axis=0).tolist(), std=np.nanstd(v, axis=0).tolist(),
                            n_ref=int(min(ex.sum(), B.N_MAX)))
            json.dump(res, open(path, "w"), indent=1)
            m, sd = res[key]["mean"], res[key]["std"]
            print(f"{cname:17s} {sname:9s} Fr {m[0]:.4f} ACF {m[1]:.3f} Disc {m[2]:.3f}+-{sd[2]:.3f} TSTR {m[3]:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "pools", "eval", "all"])
    ap.add_argument("tag")
    ap.add_argument("--epochs", type=int, default=800)
    a = ap.parse_args()
    if a.mode in ("train", "all"):
        train(a.tag, a.epochs)
    if a.mode in ("pools", "all"):
        pools(a.tag)
    if a.mode in ("eval", "all"):
        evaluate(a.tag)
