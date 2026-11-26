"""Diagnostic of the generated group bits of a trained run.

The saved averaged weights generate the test period again (one window of 64 incidents at a time,
about as many incidents as the real test period) and the raw values of the group bits inside the
vocabulary of each system are kept. The summary separates three possible causes of excess groups:
values close to the zero threshold (uncertain bits), clearly positive values (the model asks for the
group), and groups that change from one incident to the next inside the same window.

Usage:
    python bit_check.py --tag full1 --seeds 1 2 3 --ddim_steps 50
    python bit_check.py --tag full1 --seeds 3 --ddim_steps 200
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch

import timing_diffusion as td

BINS = [-np.inf, -0.5, 0.0, 0.5, np.inf]
BIN_NAMES = ["below -0.5", "-0.5 to 0", "0 to 0.5", "above 0.5"]


def real_sets(x, inc, lay):
    """Level-1 groups touched by the real test incidents of every system."""
    default = inc["Default training set"].values.astype(bool)
    test = (inc["Split"] == "test").values & default
    out = {}
    for system, d in inc[test].groupby("System", sort=True):
        rows = d["Row"].values.astype(int)
        bits = x[rows][:, lay.b1] > 0
        out[system] = (rows, bits)
    return out


def window_distinct(bits_rows, size=64):
    """Mean number of distinct groups switched on inside consecutive blocks of `size` incidents."""
    vals = []
    for s in range(0, len(bits_rows), size):
        blk = bits_rows[s:s + size]
        if len(blk):
            vals.append(int(blk.any(axis=0).sum()))
    return float(np.mean(vals)) if vals else float("nan")


def run(tag, seed, ddim_steps, device):
    """Generate with one checkpoint and record, per incident, how many group bits are close to the decision threshold."""
    out_npz = os.path.join(td.RESULTS, f"bitcheck_{tag}_seed{seed}_ddim{ddim_steps}.npz")
    out_csv = os.path.join(td.RESULTS, f"bitcheck_{tag}_seed{seed}_ddim{ddim_steps}.csv")
    for p in (out_npz, out_csv):
        if os.path.exists(p):
            raise FileExistsError(p)
    x, m, windows, meta, lay, inc = td.load_dataset()
    vocab_sizes = td.vocabulary_sizes()
    ab = td.cosine_alpha_bar(td.T_STEPS).to(device)
    ck = torch.load(os.path.join(td.CACHE, f"train_{tag}_seed{seed}.pt"), map_location=device)
    model = td.Denoiser(lay.dim, meta["n_sources"], meta["n_vocab"]).to(device)
    model.load_state_dict(ck["ema"])
    model.eval()
    torch.manual_seed(1000 + seed)

    reals = real_sets(x, inc, lay)
    rows_out = []
    raw1, src_out, sys_out, win_out = [], [], [], []
    win_id = 0
    t0 = time.time()
    for system, (rows, rbits) in reals.items():
        first = int(rows[0])
        s1, _ = vocab_sizes[int(meta["vocab"][first])]
        n_win = max(1, int(math.ceil(len(rows) / td.WINDOW)))
        chunks = []
        for c0 in range(0, n_win, 64):
            k = min(64, n_win - c0)
            src = torch.full((k,), int(meta["source"][first]), device=device, dtype=torch.long)
            voc = torch.full((k,), int(meta["vocab"][first]), device=device, dtype=torch.long)
            pad = torch.zeros((k, td.WINDOW), dtype=torch.bool, device=device)
            g = td.ddim_sample(model, ab, src, voc, pad, lay.dim, steps=ddim_steps, device=device).cpu().numpy()
            chunks.append(g)
        g = np.concatenate(chunks)[:, :, lay.b1][:, :, :s1]  # windows x 64 x s1
        flat = g.reshape(-1, s1)
        pos = flat > 0
        real_union = rbits[:, :s1].any(axis=0)
        n_pos = pos.sum(axis=1)
        on_real = (pos & real_union[None, :]).sum()
        hist = np.histogram(flat.ravel(), bins=BINS)[0] / flat.size
        max_bit = flat.max(axis=1)
        top_ok = real_union[flat.argmax(axis=1)].mean()
        rows_out.append({
            "Seed": seed, "DDIM steps": ddim_steps, "Source": inc["Source"].values[first], "System": system,
            "Vocabulary size level 1": s1, "Real test incidents": len(rows), "Generated incidents": len(flat),
            "Real groups per incident": float(rbits[:, :s1].sum(axis=1).mean()),
            "Generated groups per incident, threshold 0": float(n_pos.mean()),
            "Generated groups per incident, threshold 0.5": float((flat > 0.5).sum(axis=1).mean()),
            "Generated incidents with no group": float((n_pos == 0).mean()),
            "Share of bit values below -0.5": hist[0], "Share of bit values -0.5 to 0": hist[1],
            "Share of bit values 0 to 0.5": hist[2], "Share of bit values above 0.5": hist[3],
            "Share of switched-on bits in groups of the real test period": float(on_real / max(pos.sum(), 1)),
            "Strongest bit in groups of the real test period": float(top_ok),
            "Median strongest bit value": float(np.median(max_bit)),
            "Distinct groups per 64 incidents, real": window_distinct(rbits[:, :s1]),
            "Distinct groups per 64 incidents, generated": window_distinct(pos),
            "Real distinct groups in the whole test period": int(real_union.sum()),
        })
        raw1.append(np.pad(flat, ((0, 0), (0, lay.v1 - s1)), constant_values=np.nan).astype(np.float32))
        src_out += [inc["Source"].values[first]] * len(flat)
        sys_out += [system] * len(flat)
        win_out += list(win_id + np.repeat(np.arange(g.shape[0]), td.WINDOW))
        win_id += g.shape[0]
    seconds = time.time() - t0
    np.savez_compressed(out_npz, bits_level1=np.concatenate(raw1), source=np.array(src_out),
                        system=np.array(sys_out), window=np.array(win_out))
    df = pd.DataFrame(rows_out)
    df.to_csv(out_csv, index=False, encoding="utf-8", lineterminator="\n")
    print(f"seed {seed} ddim {ddim_steps}: {len(src_out)} incidents in {seconds:.1f} s", flush=True)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--ddim_steps", type=int, default=50)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, flush=True)
    for s in a.seeds:
        run(a.tag, s, a.ddim_steps, dev)
