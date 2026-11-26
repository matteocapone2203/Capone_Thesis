"""Leave-one-source-out training of the corrected joint diffusion model (group set + self-conditioning).

The model, loss, schedule, sampler and training loop are those of timing_diffusion_sc.py. Changes:
  1. One source of the default training set can be left out. Its incidents are removed from the
     training windows and from the normalisation constants (the constants are computed on the training
     split of the remaining sources).
  2. An "unknown" condition is added: an extra index for the source embedding, an extra index for the
     vocabulary embedding, and as group set the whole vocabulary of the window (every level-1 and level-2
     slot that exists in its vocabulary). In a share of the training windows (default 10%) the true
     source, vocabulary and system group set are replaced by the unknown condition, so that the model
     learns to generate without them.
  3. The test period of every system is generated with its true condition, except for the left-out
     source, which is generated with the unknown condition. With --leave_out none (reference on all
     sources) a second table is generated with the unknown condition for every source.
  4. The held-out loss is recorded separately for test windows of the remaining sources (true
     condition) and of the left-out source (unknown condition).

Outputs (folder results\\leave_one_out and cache\\leave_one_out, existing files are never overwritten):
  train_<tag>_seed<seed>.json, train_<tag>_seed<seed>.pt, generated_<tag>_seed<seed>.csv and, for the
  reference, generated_<tag>unk_seed<seed>.csv.

Usage:
    python timing_diffusion_loso.py --leave_out ESA --tag loso_esa --seeds 1
    python timing_diffusion_loso.py --leave_out none --tag loso_ref --seeds 1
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
import timing_diffusion_sc as sc

OUT_RES = os.path.join(td.RESULTS, "leave_one_out")
OUT_CACHE = os.path.join(td.CACHE, "leave_one_out")


def load_dataset_loso(leave_out):
    """Copy of timing_diffusion.load_dataset with the left-out source removed from training and normalisation."""
    inc = pd.read_csv(os.path.join(td.DATA, "incidents.csv"), low_memory=False)
    grp = pd.read_csv(os.path.join(td.DATA, "incident_groups.csv"), low_memory=False)
    voc = pd.read_csv(os.path.join(td.DATA, "vocabulary.csv"))
    with open(os.path.join(td.DATA, "codes.json"), encoding="utf-8") as f:
        codes = json.load(f)
    if leave_out is not None and leave_out not in codes["source"]:
        raise ValueError("unknown source: " + str(leave_out))

    vsize = voc.groupby(["Vocabulary key", "Level"])["Index"].max().add(1)
    v1 = int(vsize.xs(1, level="Level").max())
    v2 = int(vsize.xs(2, level="Level").max())
    lay = td.Layout(v1, v2)
    n = len(inc)

    raw_gap = td.log_seconds(inc["Gap (s)"].fillna(0.0).values)
    raw_dur = td.log_seconds(inc["Duration (s)"].fillna(0.0).values)
    gap_ok = (inc["Gaps usable"].values.astype(bool)) & (~inc["First of system"].values.astype(bool))
    dur_ok = inc["Duration (s)"].notna().values
    train = (inc["Split"] == "train").values
    default = inc["Default training set"].values.astype(bool)
    kept = default & (inc["Source"].values != leave_out)

    x = np.zeros((n, lay.dim), dtype=np.float32)
    m = np.zeros((n, lay.dim), dtype=np.float32)

    # Standardisation constants from the training split of the kept sources only.
    sel = gap_ok & train & kept
    gap_mu, gap_sd = raw_gap[sel].mean(), raw_gap[sel].std()
    sel = dur_ok & train & kept
    dur_mu, dur_sd = raw_dur[sel].mean(), raw_dur[sel].std()
    x[:, 0] = (raw_gap - gap_mu) / gap_sd
    m[:, 0] = gap_ok
    x[:, 1] = (raw_dur - dur_mu) / dur_sd
    m[:, 1] = dur_ok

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
    dl = td.log_seconds(grp["Delay (s)"].fillna(0.0).values)
    known = grp["Delay known"].values.astype(bool)
    sel = known & train[r] & kept[r]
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
            if len(rows) <= td.WINDOW:
                wins = [rows]
            else:
                starts = list(range(0, len(rows) - td.WINDOW + 1, td.STRIDE))
                if starts[-1] != len(rows) - td.WINDOW:
                    starts.append(len(rows) - td.WINDOW)
                wins = [rows[s:s + td.WINDOW] for s in starts]
            if split == "train" and not kept[rows[0]]:
                continue
            windows[split].extend(wins)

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


def vocabulary_set(meta, lay, vocab_sizes):
    """Per incident row: every level-1 and level-2 slot of its vocabulary (the group set of the unknown condition)."""
    out = np.zeros((len(meta["vocab"]), lay.v1 + lay.v2), dtype=np.float32)
    for code in np.unique(meta["vocab"]):
        s1, s2 = vocab_sizes[int(code)]
        rows = meta["vocab"] == code
        out[np.ix_(rows, np.arange(s1))] = 1.0
        out[np.ix_(rows, lay.v1 + np.arange(s2))] = 1.0
    return out


def apply_unknown(src, voc, al, win_list, vocset, unk_src, unk_voc, mask):
    """Replace source, vocabulary and group set by the unknown condition where mask is true."""
    if not mask.any():
        return src, voc, al
    idx = torch.from_numpy(np.where(mask)[0]).to(src.device)
    src = src.clone()
    voc = voc.clone()
    al = al.clone()
    src[idx] = unk_src
    voc[idx] = unk_voc
    vs = np.stack([vocset[win_list[i][0]] for i in np.where(mask)[0]]) * 2.0 - 1.0
    al[idx] = torch.from_numpy(vs.astype(np.float32)).to(al.device)
    return src, voc, al


def generate_test_period_loso(model, ab, meta, lay, inc, allowed, vocset, vocab_sizes, factor, ddim_steps, device,
                              unknown_sources, unk_src, unk_voc):
    """As timing_diffusion_sc.generate_test_period_sc; sources in unknown_sources use the unknown condition."""
    nm = meta["norm"]
    default = inc["Default training set"].values.astype(bool)
    test = (inc["Split"] == "test").values & default
    records = []
    for system, d in inc[test].groupby("System", sort=True):
        first = int(d["Row"].values[0])
        n_real = len(d)
        n_win = max(1, int(math.ceil(factor * n_real / td.WINDOW)))
        s1, s2 = vocab_sizes[int(meta["vocab"][first])]
        unknown = d["Source"].values[0] in unknown_sources
        al_np = vocset[first] if unknown else allowed[first]
        src_code = unk_src if unknown else int(meta["source"][first])
        voc_code = unk_voc if unknown else int(meta["vocab"][first])
        a1 = al_np[: lay.v1][:s1] > 0
        a2 = al_np[lay.v1:][:s2] > 0
        pos = 0
        onset = 0.0
        for c0 in range(0, n_win, 64):
            k = min(64, n_win - c0)
            src = torch.full((k,), src_code, device=device, dtype=torch.long)
            voc = torch.full((k,), voc_code, device=device, dtype=torch.long)
            al = torch.from_numpy(np.tile(al_np * 2.0 - 1.0, (k, 1)).astype(np.float32)).to(device)
            pad = torch.zeros((k, td.WINDOW), dtype=torch.bool, device=device)
            gen = sc.ddim_sample_sc(model, ab, src, voc, al, pad, lay.dim, steps=ddim_steps,
                                    device=device).cpu().numpy()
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
                        "Unknown condition": bool(unknown),
                    })
                    pos += 1
    return pd.DataFrame.from_records(records)


def held_batch(win_list, x, m, meta, allowed, vocset, unk_src, unk_voc, unknown, device):
    """Held-out batch, optionally with the condition of the left-out source replaced by the unknown value."""
    xb, mb, pad, src, voc, al = sc.batch_sc(win_list, x, m, meta, allowed, device)
    if unknown:
        src, voc, al = apply_unknown(src, voc, al, win_list, vocset, unk_src, unk_voc,
                                     np.ones(len(win_list), dtype=bool))
    return xb, mb, pad, src, voc, al


def train(args):
    """Train the corrected model without one source and generate its test period."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    leave_out = None if args.leave_out.lower() == "none" else args.leave_out
    out_res = args.out or OUT_RES
    out_cache = args.out or OUT_CACHE
    os.makedirs(out_res, exist_ok=True)
    os.makedirs(out_cache, exist_ok=True)
    paths = {}
    for seed in args.seeds:
        p = [os.path.join(out_res, f"train_{args.tag}_seed{seed}.json"),
             os.path.join(out_cache, f"train_{args.tag}_seed{seed}.pt"),
             os.path.join(out_res, f"generated_{args.tag}_seed{seed}.csv")]
        if leave_out is None:
            p.append(os.path.join(out_res, f"generated_{args.tag}unk_seed{seed}.csv"))
        paths[seed] = p
        for q in p:
            if os.path.exists(q):
                raise FileExistsError("output already exists: " + q)

    x, m, windows, meta, lay, inc = load_dataset_loso(leave_out)
    allowed = sc.system_allowed(x, inc, lay)
    vocab_sizes = td.vocabulary_sizes()
    vocset = vocabulary_set(meta, lay, vocab_sizes)
    unk_src, unk_voc = meta["n_sources"], meta["n_vocab"]
    ab = td.cosine_alpha_bar(td.T_STEPS).to(device)
    names = meta["source_names"]
    left_test = [w for w in windows["test"] if names[w[0]] == leave_out]
    kept_test = [w for w in windows["test"] if names[w[0]] != leave_out]
    if leave_out is not None and (not left_test or any(names[w[0]] == leave_out for w in windows["train"])):
        raise RuntimeError("left-out source has no test windows or still has training windows")
    rng_fixed = np.random.default_rng(999)
    fixed = [kept_test[i] for i in rng_fixed.choice(len(kept_test), size=min(256, len(kept_test)), replace=False)]
    held = {"kept sources, true condition": held_batch(fixed, x, m, meta, allowed, vocset, unk_src, unk_voc,
                                                       False, device),
            "kept sources, unknown condition": held_batch(fixed, x, m, meta, allowed, vocset, unk_src, unk_voc,
                                                          True, device)}
    if left_test:
        fixed_l = [left_test[i] for i in rng_fixed.choice(len(left_test), size=min(256, len(left_test)),
                                                           replace=False)]
        held["left-out source, unknown condition"] = held_batch(fixed_l, x, m, meta, allowed, vocset, unk_src,
                                                                unk_voc, True, device)
    n_allowed = lay.v1 + lay.v2

    def held_losses(model):
        """Held-out loss of every held-out source."""
        return {k: sc.held_out_loss_sc(model, ab, *v, lay) for k, v in held.items()}

    for seed in args.seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = sc.DenoiserSC(lay.dim, n_allowed, meta["n_sources"] + 1, meta["n_vocab"] + 1).to(device)
        ema = sc.DenoiserSC(lay.dim, n_allowed, meta["n_sources"] + 1, meta["n_vocab"] + 1).to(device)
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
            wl = draw(args.batch)
            xb, mb, pad, src, voc, al = sc.batch_sc(wl, x, m, meta, allowed, device)
            src, voc, al = apply_unknown(src, voc, al, wl, vocset, unk_src, unk_voc,
                                         rng.random(len(wl)) < args.p_unknown)
            t = torch.randint(0, td.T_STEPS, (xb.shape[0],), device=device)
            eps = torch.randn_like(xb)
            a = ab[t][:, None, None]
            xt = a.sqrt() * xb + (1 - a).sqrt() * eps
            with torch.no_grad():
                e0 = model(xt, torch.zeros_like(xt), t, src, voc, al, pad)
                keep = (torch.rand(xb.shape[0], device=device) < 0.5).float()[:, None, None]
                x0p = sc.x0_from_eps(xt, e0, a) * keep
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
                              "held-out loss, averaged weights": held_losses(ema)})
                next_eval = (math.floor(frac / 0.05) + 1) * 0.05
                short = {k: v["50"] for k, v in curve[-1]["held-out loss, averaged weights"].items()}
                print(f"{args.tag} seed {seed} step {step} frac {frac:.2f} loss {loss.item():.3f} held@50 {short}",
                      flush=True)
            step += 1
        t_train = time.time() - t_start
        curve.append({"step": step, "seconds": round(t_train, 1),
                      "held-out loss, averaged weights": held_losses(ema)})
        model.eval()
        final_raw = held_losses(model)

        t_g = time.time()
        unknown_sources = set() if leave_out is None else {leave_out}
        gen = generate_test_period_loso(ema, ab, meta, lay, inc, allowed, vocset, vocab_sizes, args.factor,
                                        args.ddim_steps, device, unknown_sources, unk_src, unk_voc)
        gen_unk = None
        if leave_out is None:
            every = set(pd.unique(inc.loc[inc["Default training set"].astype(bool), "Source"]))
            gen_unk = generate_test_period_loso(ema, ab, meta, lay, inc, allowed, vocset, vocab_sizes, args.factor,
                                                args.ddim_steps, device, every, unk_src, unk_voc)
        t_gen = time.time() - t_g

        p = paths[seed]
        gen.to_csv(p[2], index=False, encoding="utf-8", lineterminator="\n")
        if gen_unk is not None:
            gen_unk.to_csv(p[3], index=False, encoding="utf-8", lineterminator="\n")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "norm": meta["norm"], "dim": lay.dim,
                    "v1": lay.v1, "v2": lay.v2, "leave out": leave_out, "unknown source index": unk_src,
                    "unknown vocabulary index": unk_voc}, p[1])
        report = {
            "seed": seed, "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "left-out source": leave_out, "unknown condition share": args.p_unknown,
            "minutes": args.minutes, "batch": args.batch, "learning rate": args.lr, "ema decay": args.ema,
            "self-conditioning": True, "system group set": True,
            "training steps": step, "seconds training": round(t_train, 1), "seconds generating": round(t_gen, 1),
            "peak gpu memory MiB": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device == "cuda" else None,
            "training windows": len(windows["train"]), "test windows": len(windows["test"]),
            "left-out test windows": len(left_test),
            "held-out loss curve": curve, "held-out loss, final raw weights": final_raw,
            "generated incidents": len(gen), "generated finite share": float(gen["Finite"].mean()),
            "generation factor": args.factor, "ddim steps": args.ddim_steps,
            "normalisation": meta["norm"], "history": history,
        }
        with open(p[0], "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2)
        print(f"{args.tag} seed {seed} done: steps {step}, generated {len(gen)}, "
              f"final held@50 { {k: v['50'] for k, v in curve[-1]['held-out loss, averaged weights'].items()} }",
              flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--leave_out", required=True, help="source name, or none for the reference on all sources")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ddim_steps", type=int, default=50)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--factor", type=float, default=2.0)
    ap.add_argument("--p_unknown", type=float, default=0.1)
    ap.add_argument("--out", default=None, help="one folder for every output, instead of the default folders")
    train(ap.parse_args())
