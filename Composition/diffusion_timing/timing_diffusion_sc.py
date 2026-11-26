"""Joint diffusion model for incident sequences, with the group set of the system and self-conditioning.

Differences from timing_diffusion.py:
  1. Every window is conditioned on the set of level-1 and level-2 groups that its system touched in
     the training period (the whole vocabulary for a system without training incidents). Generated
     groups are restricted to that set.
  2. Self-conditioning as proposed for analog bits: the denoiser also receives its previous estimate
     of the clean window. During training the estimate is computed without gradient and kept for
     half of the samples; during sampling it is the estimate of the previous step.
Data, normalisation, windows, schedule and loss are those of timing_diffusion.py.

Usage:
    python timing_diffusion_sc.py --minutes 30 --seeds 1 2 3 --tag full2
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import timing_diffusion as td


def system_allowed(x, inc, lay):
    """Per incident row: groups (level 1 then level 2) touched by its system in the training period."""
    default = inc["Default training set"].values.astype(bool)
    train = (inc["Split"] == "train").values & default
    bits = np.concatenate([x[:, lay.b1], x[:, lay.b2]], axis=1) > 0
    allowed = np.ones((len(inc), lay.v1 + lay.v2), dtype=np.float32)
    systems = inc["System"].values
    for system in np.unique(systems):
        rows = np.where(systems == system)[0]
        tr = rows[train[rows]]
        if len(tr):
            allowed[rows] = bits[tr].any(axis=0)
    return allowed


class DenoiserSC(nn.Module):
    """Transformer denoiser conditioned on the system group set, with a self-conditioning input."""
    def __init__(self, dim, n_allowed, n_sources, n_vocab, d=192, layers=4, heads=4):
        """Build the transformer denoiser with the system group set and self-conditioning inputs."""
        super().__init__()
        self.d = d
        self.inp = nn.Linear(2 * dim, d)
        self.pos = nn.Parameter(torch.zeros(1, td.WINDOW, d))
        self.src = nn.Embedding(n_sources, d)
        self.voc = nn.Embedding(n_vocab, d)
        self.allow = nn.Linear(n_allowed, d)
        self.tmlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dim))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x, x0_prev, t, src, voc, allowed, pad):
        """Predict the noise from the noisy window and the previous clean estimate."""
        cond = self.tmlp(td.timestep_embedding(t, self.d)) + self.src(src) + self.voc(voc) + self.allow(allowed)
        h = self.inp(torch.cat([x, x0_prev], dim=-1)) + self.pos[:, : x.shape[1]] + cond[:, None, :]
        h = self.body(h, src_key_padding_mask=pad)
        return self.out(h)


def batch_sc(win_list, x, m, meta, allowed, device):
    """Training batch with the allowed group set of each window, mapped to plus and minus one."""
    xb, mb, pad, src, voc = td.batch_from_windows(win_list, x, m, meta, device)
    al = np.stack([allowed[rows[0]] for rows in win_list]) * 2.0 - 1.0
    return xb, mb, pad, src, voc, torch.from_numpy(al.astype(np.float32)).to(device)


def x0_from_eps(xt, eps, a):
    """Clean estimate from the noisy input and the predicted noise, clipped."""
    return ((xt - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-6, 6)


def held_out_loss_sc(model, ab, xb, mb, pad, src, voc, al, lay, levels=(50, 250, 500, 900), seed=123):
    """Denoising loss on fixed held-out windows with fixed noise; the self-conditioning pass is always used."""
    g = torch.Generator(device=xb.device).manual_seed(seed)
    out = {}
    with torch.no_grad():
        for tv in levels:
            t = torch.full((xb.shape[0],), tv, device=xb.device, dtype=torch.long)
            eps = torch.randn(xb.shape, generator=g, device=xb.device)
            a = ab[t][:, None, None]
            xt = a.sqrt() * xb + (1 - a).sqrt() * eps
            e0 = model(xt, torch.zeros_like(xt), t, src, voc, al, pad)
            e1 = model(xt, x0_from_eps(xt, e0, a), t, src, voc, al, pad)
            l, _ = td.masked_group_loss(e1, eps, mb, lay)
            out[str(tv)] = float(l)
    return out


@torch.no_grad()
def ddim_sample_sc(model, ab, src, voc, al, pad, dim, steps=50, device="cpu"):
    """DDIM sampling with self-conditioning on the previous clean estimate."""
    b = src.shape[0]
    x = torch.randn(b, td.WINDOW, dim, device=device)
    x0p = torch.zeros_like(x)
    ts = torch.linspace(td.T_STEPS - 1, 0, steps, device=device).long()
    for i, t in enumerate(ts):
        a_t = ab[t]
        a_prev = ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=device)
        eps = model(x, x0p, t.repeat(b), src, voc, al, pad)
        x0 = x0_from_eps(x, eps, a_t)
        x0p = x0
        x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
    return x


def generate_test_period_sc(model, ab, meta, lay, inc, allowed, vocab_sizes, factor, ddim_steps, device):
    """Generate about `factor` times the test incidents of every system; groups restricted to the system set."""
    nm = meta["norm"]
    default = inc["Default training set"].values.astype(bool)
    test = (inc["Split"] == "test").values & default
    records = []
    for system, d in inc[test].groupby("System", sort=True):
        first = int(d["Row"].values[0])
        n_real = len(d)
        n_win = max(1, int(math.ceil(factor * n_real / td.WINDOW)))
        s1, s2 = vocab_sizes[int(meta["vocab"][first])]
        al_np = allowed[first]
        a1 = al_np[: lay.v1][:s1] > 0
        a2 = al_np[lay.v1:][:s2] > 0
        pos = 0
        onset = 0.0
        for c0 in range(0, n_win, 64):
            k = min(64, n_win - c0)
            src = torch.full((k,), int(meta["source"][first]), device=device, dtype=torch.long)
            voc = torch.full((k,), int(meta["vocab"][first]), device=device, dtype=torch.long)
            al = torch.from_numpy(np.tile(al_np * 2.0 - 1.0, (k, 1)).astype(np.float32)).to(device)
            pad = torch.zeros((k, td.WINDOW), dtype=torch.bool, device=device)
            gen = ddim_sample_sc(model, ab, src, voc, al, pad, lay.dim, steps=ddim_steps, device=device).cpu().numpy()
            for w in gen:
                for v in w:
                    # The inverse of log10(x + 1) is clipped at zero: values below zero have no meaning.
                    gap = max(float(10 ** (v[0] * nm["gap_sd"] + nm["gap_mu"]) - 1.0), 0.0)
                    dur = max(float(10 ** (v[1] * nm["dur_sd"] + nm["dur_mu"]) - 1.0), 0.0)
                    on1 = v[lay.b1][:s1] > 0
                    on2 = v[lay.b2][:s2] > 0
                    g1 = np.where(on1 & a1)[0]
                    g2 = np.where(on2 & a2)[0]
                    dl1 = np.maximum(10 ** (v[lay.d1][g1] * nm["delay_sd"] + nm["delay_mu"]) - 1.0, 0.0)
                    dl2 = np.maximum(10 ** (v[lay.d2][g2] * nm["delay_sd"] + nm["delay_mu"]) - 1.0, 0.0)
                    onset += gap
                    records.append({
                        "Source": d["Source"].values[0], "System": system, "Position": pos,
                        "Real test incidents": n_real, "Gap (s)": gap, "Onset (s)": onset, "Duration (s)": dur,
                        "Groups level 1": ";".join(map(str, g1)), "Groups level 2": ";".join(map(str, g2)),
                        "Delays level 1 (s)": ";".join(f"{q:.3f}" for q in dl1),
                        "Delays level 2 (s)": ";".join(f"{q:.3f}" for q in dl2),
                        "Level-1 groups switched on outside the system set": int((on1 & ~a1).sum()),
                        "Finite": bool(np.isfinite(v).all()),
                    })
                    pos += 1
    return pd.DataFrame.from_records(records)


def train(args):
    """Train the corrected joint diffusion model and generate the test period."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res_dir = args.out or td.RESULTS
    cache_dir = args.out or td.CACHE
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    paths = {}
    for seed in args.seeds:
        paths[seed] = (os.path.join(res_dir, f"train_{args.tag}_seed{seed}.json"),
                       os.path.join(cache_dir, f"train_{args.tag}_seed{seed}.pt"),
                       os.path.join(res_dir, f"generated_{args.tag}_seed{seed}.csv"))
        for p in paths[seed]:
            if os.path.exists(p):
                raise FileExistsError("output already exists: " + p)

    x, m, windows, meta, lay, inc = td.load_dataset()
    allowed = system_allowed(x, inc, lay)
    vocab_sizes = td.vocabulary_sizes()
    ab = td.cosine_alpha_bar(td.T_STEPS).to(device)
    rng_fixed = np.random.default_rng(999)
    fixed = [windows["test"][i] for i in rng_fixed.choice(len(windows["test"]), size=min(256, len(windows["test"])),
                                                            replace=False)]
    held = batch_sc(fixed, x, m, meta, allowed, device)
    n_allowed = lay.v1 + lay.v2

    for seed in args.seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = DenoiserSC(lay.dim, n_allowed, meta["n_sources"], meta["n_vocab"]).to(device)
        ema = DenoiserSC(lay.dim, n_allowed, meta["n_sources"], meta["n_vocab"]).to(device)
        ema.load_state_dict(model.state_dict())
        ema.eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        draw = td.source_weighted_sampler(windows["train"], meta, rng)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        history, curve = [], []
        step = 0
        t_start = time.time()
        budget = args.minutes * 60
        next_eval = 0.0
        while True:
            frac = (time.time() - t_start) / budget
            if frac >= 1.0:
                break
            warm = min(1.0, (step + 1) / 1000)
            lr = args.lr * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
            for gparam in opt.param_groups:
                gparam["lr"] = lr
            model.train()
            xb, mb, pad, src, voc, al = batch_sc(draw(args.batch), x, m, meta, allowed, device)
            t = torch.randint(0, td.T_STEPS, (xb.shape[0],), device=device)
            eps = torch.randn_like(xb)
            a = ab[t][:, None, None]
            xt = a.sqrt() * xb + (1 - a).sqrt() * eps
            with torch.no_grad():
                e0 = model(xt, torch.zeros_like(xt), t, src, voc, al, pad)
                keep = (torch.rand(xb.shape[0], device=device) < 0.5).float()[:, None, None]
                x0p = x0_from_eps(xt, e0, a) * keep
            eps_hat = model(xt, x0p, t, src, voc, al, pad)
            loss, parts = td.masked_group_loss(eps_hat, eps, mb, lay)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(args.ema).add_(pm, alpha=1 - args.ema)
            if step % 200 == 0:
                history.append({"step": step, "seconds": round(time.time() - t_start, 1), "lr": lr,
                                "loss": loss.item(), **parts})
            if frac >= next_eval:
                curve.append({"step": step, "seconds": round(time.time() - t_start, 1),
                              "held-out loss, averaged weights": held_out_loss_sc(ema, ab, *held, lay)})
                next_eval = (math.floor(frac / 0.05) + 1) * 0.05
                print(f"seed {seed} step {step} frac {frac:.2f} loss {loss.item():.3f} held {curve[-1]}", flush=True)
            step += 1
        t_train = time.time() - t_start
        curve.append({"step": step, "seconds": round(t_train, 1),
                      "held-out loss, averaged weights": held_out_loss_sc(ema, ab, *held, lay)})
        model.eval()
        final_raw = held_out_loss_sc(model, ab, *held, lay)

        t_g = time.time()
        gen = generate_test_period_sc(ema, ab, meta, lay, inc, allowed, vocab_sizes, args.factor, args.ddim_steps,
                                      device)
        t_gen = time.time() - t_g

        js, pt, csv = paths[seed]
        gen.to_csv(csv, index=False, encoding="utf-8", lineterminator="\n")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "norm": meta["norm"], "dim": lay.dim,
                    "v1": lay.v1, "v2": lay.v2}, pt)
        report = {
            "seed": seed, "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "minutes": args.minutes, "batch": args.batch, "learning rate": args.lr, "ema decay": args.ema,
            "self-conditioning": True, "system group set": True,
            "training steps": step, "seconds training": round(t_train, 1), "seconds generating": round(t_gen, 1),
            "peak gpu memory MiB": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device == "cuda" else None,
            "training windows": len(windows["train"]), "test windows": len(windows["test"]),
            "held-out loss curve": curve, "held-out loss, final raw weights": final_raw,
            "generated incidents": len(gen), "generated finite share": float(gen["Finite"].mean()),
            "generation factor": args.factor, "ddim steps": args.ddim_steps,
            "normalisation": meta["norm"], "history": history,
        }
        with open(js, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2)
        print(f"seed {seed} done: steps {step}, generated {len(gen)}, final held {curve[-1]}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ddim_steps", type=int, default=50)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--factor", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    train(ap.parse_args())
