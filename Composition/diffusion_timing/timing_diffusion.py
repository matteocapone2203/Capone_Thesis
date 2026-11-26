"""Joint diffusion model for incident sequences: gaps, durations, touched groups and group delays.

Each incident is encoded as one continuous vector:
    [log gap, log duration, level-1 bits, level-2 bits, level-1 delays, level-2 delays]
Group sets are encoded as analog bits in {-1, +1} over the vocabulary of the system, so
incidents touching many groups need no slot limit. Delays are stored per vocabulary
position and are masked where the group is not touched or the delay is unknown.
A transformer denoiser works on windows of consecutive incidents of one system and is
conditioned on the source and on the vocabulary key. Missing quantities (unusable gaps,
unknown durations, unknown delays, padding) are excluded from the loss.

Usage:
    python timing_diffusion.py smoke --minutes 3.5 --tag smoke1
    python timing_diffusion.py train --minutes 30 --seeds 1 2 3 --tag full1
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
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
CACHE = os.path.join(HERE, "cache")

WINDOW = 64
STRIDE = 16
T_STEPS = 1000
SECONDS_PER_DAY = 86400.0


# ---------------------------------------------------------------- data

class Layout:
    """Positions of the feature groups inside the incident vector."""

    def __init__(self, v1, v2):
        """Column layout of one incident vector: gap, duration, level-1 bits, level-2 bits and delays."""
        self.v1, self.v2 = v1, v2
        self.gap = slice(0, 1)
        self.dur = slice(1, 2)
        self.b1 = slice(2, 2 + v1)
        self.b2 = slice(2 + v1, 2 + v1 + v2)
        self.d1 = slice(2 + v1 + v2, 2 + 2 * v1 + v2)
        self.d2 = slice(2 + 2 * v1 + v2, 2 + 2 * v1 + 2 * v2)
        self.dim = 2 + 2 * v1 + 2 * v2
        self.groups = {"gap": self.gap, "duration": self.dur, "groups level 1": self.b1,
                       "groups level 2": self.b2, "delays level 1": self.d1, "delays level 2": self.d2}


def log_seconds(x):
    """Base-10 logarithm of one plus a duration in seconds."""
    return np.log10(np.asarray(x, dtype=float) + 1.0)


def load_dataset():
    """Build per-incident vectors, masks and the window list of the default training set."""
    inc = pd.read_csv(os.path.join(DATA, "incidents.csv"), low_memory=False)
    grp = pd.read_csv(os.path.join(DATA, "incident_groups.csv"), low_memory=False)
    voc = pd.read_csv(os.path.join(DATA, "vocabulary.csv"))
    with open(os.path.join(DATA, "codes.json"), encoding="utf-8") as f:
        codes = json.load(f)

    vsize = voc.groupby(["Vocabulary key", "Level"])["Index"].max().add(1)
    v1 = int(vsize.xs(1, level="Level").max())
    v2 = int(vsize.xs(2, level="Level").max())
    lay = Layout(v1, v2)
    n = len(inc)

    raw_gap = log_seconds(inc["Gap (s)"].fillna(0.0).values)
    raw_dur = log_seconds(inc["Duration (s)"].fillna(0.0).values)
    gap_ok = (inc["Gaps usable"].values.astype(bool)) & (~inc["First of system"].values.astype(bool))
    dur_ok = inc["Duration (s)"].notna().values
    train = (inc["Split"] == "train").values
    default = inc["Default training set"].values.astype(bool)

    x = np.zeros((n, lay.dim), dtype=np.float32)
    m = np.zeros((n, lay.dim), dtype=np.float32)

    # Standardisation constants from the training split only.
    sel = gap_ok & train & default
    gap_mu, gap_sd = raw_gap[sel].mean(), raw_gap[sel].std()
    sel = dur_ok & train & default
    dur_mu, dur_sd = raw_dur[sel].mean(), raw_dur[sel].std()
    x[:, 0] = (raw_gap - gap_mu) / gap_sd
    m[:, 0] = gap_ok
    x[:, 1] = (raw_dur - dur_mu) / dur_sd
    m[:, 1] = dur_ok

    # Analog bits: -1 everywhere, learned only inside the vocabulary of the incident.
    x[:, lay.b1] = -1.0
    x[:, lay.b2] = -1.0
    keys = inc["Vocabulary key"].values
    for key in np.unique(keys):
        rows = np.where(keys == key)[0]
        s1 = int(vsize.get((key, 1), 0))
        s2 = int(vsize.get((key, 2), 0))
        m[np.ix_(rows, np.arange(lay.b1.start, lay.b1.start + s1))] = 1.0
        m[np.ix_(rows, np.arange(lay.b2.start, lay.b2.start + s2))] = 1.0

    r = grp["Row"].values
    idx = grp["Index"].values.astype(int)
    lev = grp["Level"].values.astype(int)
    dl = log_seconds(grp["Delay (s)"].fillna(0.0).values)
    known = grp["Delay known"].values.astype(bool)
    sel = known & train[r] & default[r]
    del_mu, del_sd = dl[sel].mean(), max(dl[sel].std(), 1e-3)
    for level, bs, ds in ((1, lay.b1, lay.d1), (2, lay.b2, lay.d2)):
        k = lev == level
        x[r[k], bs.start + idx[k]] = 1.0
        x[r[k], ds.start + idx[k]] = (dl[k] - del_mu) / del_sd
        kk = k & known
        m[r[kk], ds.start + idx[kk]] = 1.0

    inc["_order"] = np.where(inc["Gaps usable"].values.astype(bool), inc["Onset (s)"].values, inc["Row"].values)
    windows = {"train": [], "test": []}
    for split in ("train", "test"):
        part = inc[(inc["Split"] == split) & default]
        for system, d in part.groupby("System", sort=True):
            rows = d.sort_values(["_order", "Row"])["Row"].values
            if len(rows) <= WINDOW:
                windows[split].append(rows)
                continue
            starts = list(range(0, len(rows) - WINDOW + 1, STRIDE))
            if starts[-1] != len(rows) - WINDOW:
                starts.append(len(rows) - WINDOW)
            for s in starts:
                windows[split].append(rows[s:s + WINDOW])

    meta = {
        "source": inc["Source"].map(codes["source"]).values.astype(np.int64),
        "vocab": inc["Vocabulary key"].map(codes["vocabulary"]).values.astype(np.int64),
        "source_names": inc["Source"].values,
        "n_sources": len(codes["source"]),
        "n_vocab": len(codes["vocabulary"]),
        "norm": {"gap_mu": float(gap_mu), "gap_sd": float(gap_sd), "dur_mu": float(dur_mu),
                 "dur_sd": float(dur_sd), "delay_mu": float(del_mu), "delay_sd": float(del_sd)},
        "v1": v1, "v2": v2,
    }
    return x, m, windows, meta, lay, inc


def batch_from_windows(win_list, x, m, meta, device):
    """Pad a list of windows to WINDOW tokens."""
    b = len(win_list)
    xb = np.zeros((b, WINDOW, x.shape[1]), dtype=np.float32)
    mb = np.zeros((b, WINDOW, x.shape[1]), dtype=np.float32)
    pad = np.ones((b, WINDOW), dtype=bool)
    src = np.zeros(b, dtype=np.int64)
    voc = np.zeros(b, dtype=np.int64)
    for i, rows in enumerate(win_list):
        k = len(rows)
        xb[i, :k] = x[rows]
        mb[i, :k] = m[rows]
        pad[i, :k] = False
        src[i] = meta["source"][rows[0]]
        voc[i] = meta["vocab"][rows[0]]
    t = lambda a: torch.from_numpy(a).to(device)
    return t(xb), t(mb), t(pad), t(src), t(voc)


# ---------------------------------------------------------------- model

def timestep_embedding(t, dim):
    """Sinusoidal embedding of the diffusion step."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], dim=1)


class Denoiser(nn.Module):
    """Transformer denoiser of incident windows, conditioned on the source and on the vocabulary size."""
    def __init__(self, dim_in, n_sources, n_vocab, d=192, layers=4, heads=4):
        """Build the transformer denoiser with source and vocabulary-size conditions."""
        super().__init__()
        self.d = d
        self.inp = nn.Linear(dim_in, d)
        self.pos = nn.Parameter(torch.zeros(1, WINDOW, d))
        self.src = nn.Embedding(n_sources, d)
        self.voc = nn.Embedding(n_vocab, d)
        self.tmlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dim_in))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x, t, src, voc, pad):
        """Predict the noise of a window of incident vectors."""
        cond = self.tmlp(timestep_embedding(t, self.d)) + self.src(src) + self.voc(voc)
        h = self.inp(x) + self.pos[:, : x.shape[1]] + cond[:, None, :]
        h = self.body(h, src_key_padding_mask=pad)
        return self.out(h)


def cosine_alpha_bar(T):
    """Cosine schedule of the cumulative signal share over T steps."""
    s = 0.008
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos((steps / T + s) / (1 + s) * math.pi / 2) ** 2
    ab = (f / f[0]).clamp(min=1e-5)
    return ab[1:].float()


def masked_group_loss(eps_hat, eps, mask, lay):
    """Mean squared error per feature group, each group weighted equally."""
    out = {}
    for name, sl in lay.groups.items():
        mm = mask[..., sl]
        cnt = mm.sum()
        if cnt > 0:
            out[name] = ((eps_hat[..., sl] - eps[..., sl]) ** 2 * mm).sum() / cnt
    total = sum(out.values()) / len(out)
    return total, {k: float(v.detach()) for k, v in out.items()}


@torch.no_grad()
def ddim_sample(model, ab, src, voc, pad, dim, steps=50, device="cpu"):
    """Deterministic DDIM sampling of incident windows in the given number of steps."""
    b = src.shape[0]
    x = torch.randn(b, WINDOW, dim, device=device)
    ts = torch.linspace(T_STEPS - 1, 0, steps, device=device).long()
    for i, t in enumerate(ts):
        a_t = ab[t]
        a_prev = ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=device)
        eps = model(x, t.repeat(b), src, voc, pad)
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        x0 = x0.clamp(-6, 6)
        x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
    return x


def source_weighted_sampler(windows, meta, rng):
    """Sampler that gives every source the same weight in the training batches."""
    src = np.array([meta["source"][w[0]] for w in windows])
    counts = np.bincount(src, minlength=meta["n_sources"])
    w = 1.0 / counts[src]
    w = w / w.sum()
    return lambda k: [windows[i] for i in rng.choice(len(windows), size=k, p=w)]


# ---------------------------------------------------------------- smoke test

def decode(xs, pad, lay, meta, vocab_sizes, voc_code):
    """Convert generated vectors to gaps (days), group counts per incident."""
    nm = meta["norm"]
    res = []
    for i in range(xs.shape[0]):
        keep = ~pad[i]
        v = xs[i][keep]
        gap_days = (10 ** (v[:, 0] * nm["gap_sd"] + nm["gap_mu"]) - 1.0) / SECONDS_PER_DAY
        s1, s2 = vocab_sizes[voc_code[i]]
        n1 = (v[:, lay.b1][:, :s1] > 0).sum(axis=1)
        n2 = (v[:, lay.b2][:, :s2] > 0).sum(axis=1)
        res.append((gap_days, n1, n2))
    return res


def smoke(args):
    """Short training and sampling run that checks shapes, losses and finiteness."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    t0 = time.time()
    x, m, windows, meta, lay, inc = load_dataset()
    t_load = time.time() - t0

    model = Denoiser(lay.dim, meta["n_sources"], meta["n_vocab"]).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    ab = cosine_alpha_bar(T_STEPS).to(device)
    draw = source_weighted_sampler(windows["train"], meta, rng)

    history = []
    step = 0
    t_start = time.time()
    while time.time() - t_start < args.minutes * 60:
        xb, mb, pad, src, voc = batch_from_windows(draw(args.batch), x, m, meta, device)
        t = torch.randint(0, T_STEPS, (xb.shape[0],), device=device)
        eps = torch.randn_like(xb)
        a = ab[t][:, None, None]
        xt = a.sqrt() * xb + (1 - a).sqrt() * eps
        eps_hat = model(xt, t, src, voc, pad)
        loss, parts = masked_group_loss(eps_hat, eps, mb, lay)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            history.append({"step": step, "seconds": round(time.time() - t_start, 1), "loss": float(loss), **parts})
        step += 1
    t_train = time.time() - t_start

    # Held-out denoising loss at fixed noise levels, as a sanity check against the training loss.
    model.eval()
    test_loss = {}
    with torch.no_grad():
        tw = windows["test"][:256]
        xb, mb, pad, src, voc = batch_from_windows(tw, x, m, meta, device)
        for tv in (50, 250, 500, 900):
            t = torch.full((xb.shape[0],), tv, device=device, dtype=torch.long)
            eps = torch.randn_like(xb)
            a = ab[t][:, None, None]
            l, _ = masked_group_loss(model((a.sqrt() * xb + (1 - a).sqrt() * eps), t, src, voc, pad), eps, mb, lay)
            test_loss[str(tv)] = float(l)

    # Sample a few windows per source and compare simple statistics with the training data.
    voc_tab = pd.read_csv(os.path.join(DATA, "vocabulary.csv"))
    with open(os.path.join(DATA, "codes.json"), encoding="utf-8") as f:
        codes = json.load(f)
    vs = voc_tab.groupby(["Vocabulary key", "Level"])["Index"].max().add(1)
    vocab_sizes = {c: (int(vs.get((k, 1), 0)), int(vs.get((k, 2), 0))) for k, c in codes["vocabulary"].items()}
    by_source = {}
    for w in windows["train"]:
        by_source.setdefault(inc["Source"].values[w[0]], []).append(w)
    t_s = time.time()
    checks = {}
    for name, ws in sorted(by_source.items()):
        pick = [ws[i] for i in rng.choice(len(ws), size=min(args.samples, len(ws)), replace=False)]
        _, _, pad, src, voc = batch_from_windows(pick, x, m, meta, device)
        gen = ddim_sample(model, ab, src, voc, pad, lay.dim, steps=args.ddim_steps, device=device).cpu().numpy()
        dec = decode(gen, pad.cpu().numpy(), lay, meta, vocab_sizes, voc.cpu().numpy())
        g_gap = np.concatenate([d[0] for d in dec])
        g_n1 = np.concatenate([d[1] for d in dec])
        rows = np.concatenate(pick)
        real_gap = inc["Gap (s)"].values[rows] / SECONDS_PER_DAY
        ok = m[rows, 0] > 0
        real_n1 = inc["Groups level 1"].values[rows]
        checks[name] = {
            "windows sampled": len(pick),
            "gap usable": bool(ok.any()),
            "median gap days generated": float(np.median(g_gap)) if ok.any() else None,
            "median gap days real": float(np.median(real_gap[ok])) if ok.any() else None,
            "mean level-1 groups generated": float(g_n1.mean()),
            "mean level-1 groups real": float(real_n1.mean()),
            "share of incidents with no level-1 group generated": float((g_n1 == 0).mean()),
            "finite": bool(np.isfinite(gen).all()),
        }
    t_sample = time.time() - t_s

    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    out_json = os.path.join(RESULTS, f"smoke_test_{args.tag}.json")
    out_pt = os.path.join(CACHE, f"smoke_test_{args.tag}.pt")
    if os.path.exists(out_json) or os.path.exists(out_pt):
        raise FileExistsError("tag already used: " + args.tag)
    report = {
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "parameters": n_par,
        "incident vector size": lay.dim,
        "vocabulary width level 1": lay.v1,
        "vocabulary width level 2": lay.v2,
        "training windows": len(windows["train"]),
        "test windows": len(windows["test"]),
        "seconds loading": round(t_load, 1),
        "seconds training": round(t_train, 1),
        "seconds sampling": round(t_sample, 1),
        "training steps": step,
        "batch": args.batch,
        "peak gpu memory MiB": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device == "cuda" else None,
        "loss first": history[0] if history else None,
        "loss last": history[-1] if history else None,
        "held-out loss by noise step": test_loss,
        "normalisation": meta["norm"],
        "checks by source": checks,
        "history": history,
    }
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
    torch.save({"model": model.state_dict(), "norm": meta["norm"], "dim": lay.dim}, out_pt)
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))


# ---------------------------------------------------------------- full training

def vocabulary_sizes():
    """Vocabulary sizes of the level-1 and level-2 groups per system."""
    voc_tab = pd.read_csv(os.path.join(DATA, "vocabulary.csv"))
    with open(os.path.join(DATA, "codes.json"), encoding="utf-8") as f:
        codes = json.load(f)
    vs = voc_tab.groupby(["Vocabulary key", "Level"])["Index"].max().add(1)
    return {c: (int(vs.get((k, 1), 0)), int(vs.get((k, 2), 0))) for k, c in codes["vocabulary"].items()}


def held_out_loss(model, ab, xb, mb, pad, src, voc, lay, levels=(50, 250, 500, 900), seed=123):
    """Denoising loss on fixed held-out windows with fixed noise, per noise step."""
    g = torch.Generator(device=xb.device).manual_seed(seed)
    out = {}
    with torch.no_grad():
        for tv in levels:
            t = torch.full((xb.shape[0],), tv, device=xb.device, dtype=torch.long)
            eps = torch.randn(xb.shape, generator=g, device=xb.device)
            a = ab[t][:, None, None]
            l, _ = masked_group_loss(model(a.sqrt() * xb + (1 - a).sqrt() * eps, t, src, voc, pad), eps, mb, lay)
            out[str(tv)] = float(l)
    return out


def generate_test_period(model, ab, x, m, meta, lay, inc, vocab_sizes, factor, ddim_steps, device, rng):
    """Generate, for every system of the default set, about `factor` times the number of its test incidents.

    Windows are generated independently and concatenated in order; onsets are cumulative sums of
    the generated gaps. Group sets are restricted to the vocabulary of the system.
    """
    nm = meta["norm"]
    default = inc["Default training set"].values.astype(bool)
    test = (inc["Split"] == "test").values & default
    records = []
    for system, d in inc[test].groupby("System", sort=True):
        first = int(d["Row"].values[0])
        n_real = len(d)
        n_win = max(1, int(math.ceil(factor * n_real / WINDOW)))
        s1, s2 = vocab_sizes[int(meta["vocab"][first])]
        pos = 0
        onset = 0.0
        for c0 in range(0, n_win, 64):
            k = min(64, n_win - c0)
            src = torch.full((k,), int(meta["source"][first]), device=device, dtype=torch.long)
            voc = torch.full((k,), int(meta["vocab"][first]), device=device, dtype=torch.long)
            pad = torch.zeros((k, WINDOW), dtype=torch.bool, device=device)
            gen = ddim_sample(model, ab, src, voc, pad, lay.dim, steps=ddim_steps, device=device).cpu().numpy()
            for w in gen:
                for v in w:
                    # The inverse of log10(x + 1) is clipped at zero: values below zero have no meaning.
                    gap = max(float(10 ** (v[0] * nm["gap_sd"] + nm["gap_mu"]) - 1.0), 0.0)
                    dur = max(float(10 ** (v[1] * nm["dur_sd"] + nm["dur_mu"]) - 1.0), 0.0)
                    g1 = np.where(v[lay.b1][:s1] > 0)[0]
                    g2 = np.where(v[lay.b2][:s2] > 0)[0]
                    dl1 = np.maximum(10 ** (v[lay.d1][g1] * nm["delay_sd"] + nm["delay_mu"]) - 1.0, 0.0)
                    dl2 = np.maximum(10 ** (v[lay.d2][g2] * nm["delay_sd"] + nm["delay_mu"]) - 1.0, 0.0)
                    onset += gap
                    records.append({
                        "Source": d["Source"].values[0], "System": system, "Position": pos,
                        "Real test incidents": n_real, "Gap (s)": gap, "Onset (s)": onset, "Duration (s)": dur,
                        "Groups level 1": ";".join(map(str, g1)), "Groups level 2": ";".join(map(str, g2)),
                        "Delays level 1 (s)": ";".join(f"{q:.3f}" for q in dl1),
                        "Delays level 2 (s)": ";".join(f"{q:.3f}" for q in dl2),
                        "Finite": bool(np.isfinite(v).all()),
                    })
                    pos += 1
    return pd.DataFrame.from_records(records)


def train(args):
    """Train the joint diffusion model and generate the test period."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res_dir = args.out or RESULTS
    cache_dir = args.out or CACHE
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

    x, m, windows, meta, lay, inc = load_dataset()
    vocab_sizes = vocabulary_sizes()
    ab = cosine_alpha_bar(T_STEPS).to(device)
    rng_fixed = np.random.default_rng(999)
    fixed = [windows["test"][i] for i in rng_fixed.choice(len(windows["test"]), size=min(256, len(windows["test"])),
                                                            replace=False)]
    held = batch_from_windows(fixed, x, m, meta, device)

    for seed in args.seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = Denoiser(lay.dim, meta["n_sources"], meta["n_vocab"]).to(device)
        ema = Denoiser(lay.dim, meta["n_sources"], meta["n_vocab"]).to(device)
        ema.load_state_dict(model.state_dict())
        ema.eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        draw = source_weighted_sampler(windows["train"], meta, rng)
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
            xb, mb, pad, src, voc = batch_from_windows(draw(args.batch), x, m, meta, device)
            t = torch.randint(0, T_STEPS, (xb.shape[0],), device=device)
            eps = torch.randn_like(xb)
            a = ab[t][:, None, None]
            eps_hat = model(a.sqrt() * xb + (1 - a).sqrt() * eps, t, src, voc, pad)
            loss, parts = masked_group_loss(eps_hat, eps, mb, lay)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(args.ema).add_(pm, alpha=1 - args.ema)
            if step % 200 == 0:
                history.append({"step": step, "seconds": round(time.time() - t_start, 1), "lr": lr,
                                "loss": float(loss), **parts})
            if frac >= next_eval:
                curve.append({"step": step, "seconds": round(time.time() - t_start, 1),
                              "held-out loss, averaged weights": held_out_loss(ema, ab, *held, lay)})
                next_eval = (math.floor(frac / 0.05) + 1) * 0.05
                print(f"seed {seed} step {step} frac {frac:.2f} loss {float(loss):.3f} held {curve[-1]}", flush=True)
            step += 1
        t_train = time.time() - t_start
        curve.append({"step": step, "seconds": round(t_train, 1),
                      "held-out loss, averaged weights": held_out_loss(ema, ab, *held, lay)})
        model.eval()
        final_raw = held_out_loss(model, ab, *held, lay)

        t_g = time.time()
        gen = generate_test_period(ema, ab, x, m, meta, lay, inc, vocab_sizes, args.factor, args.ddim_steps,
                                   device, rng)
        t_gen = time.time() - t_g

        js, pt, csv = paths[seed]
        gen.to_csv(csv, index=False, encoding="utf-8", lineterminator="\n")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "norm": meta["norm"], "dim": lay.dim,
                    "v1": lay.v1, "v2": lay.v2}, pt)
        report = {
            "seed": seed, "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "minutes": args.minutes, "batch": args.batch, "learning rate": args.lr, "ema decay": args.ema,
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
    ap.add_argument("mode", choices=["smoke", "train"])
    ap.add_argument("--minutes", type=float, default=3.5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--ddim_steps", type=int, default=50)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--factor", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.mode == "smoke":
        smoke(a)
    else:
        train(a)
