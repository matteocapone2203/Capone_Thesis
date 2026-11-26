"""
Segment model separated from the test channels, under the current configuration.

The official model is trained on every real window, so the channels-excluded
protocol holds out the pairing bank and the classifiers but not the generator.
exp18_retrain.py trained one model without the reference half of the channels
(split 0, cache/retrain/ch0.pth) and scored it on the composition of that time
with the random forest only. Here more splits are trained with the same recipe
(same exclusion in every class, 800 epochs, no fine-tuning) and every split is
scored with the adopted configuration.

The channel split is fixed by the split k for all the evaluation seeds. The real
reference and the pairing bank are the same for every segment source:

  adopted    pools of the adopted configuration (fine-tuned Erratic_Behavior)
  official   official pools; differs from adopted only for Erratic_Behavior and
             is the fair comparison there, since a retrained model is not fine-tuned
  retrained  pools of the model trained without the reference half of split k

Scores:
  rf          discriminative random forest of exp5_xai.rf_explain (first forest only)
  cnn         raw-window CNN of exp5_xai.cnn_explain
  downstream  exp14_downstream with the channel split fixed to k
  nearest     copying and diversity of the segments: nearest real segment among
              the training half and the excluded half, with the distances between
              real segments as control (no generated segment in them)

Classes with fewer than MIN_REF reference windows are not scored by the
discriminators (Drifting), as in exp18_retrain.py. Existing files of exp18 are
only read; every output goes to heldout_retrain/ and results/heldout_generator_*.

Usage: python exp44_heldout_generator.py train <ch1|ch2|...> [--epochs E] [--root R] [--save-every N] [--stop-after N]
       python exp44_heldout_generator.py pools <ch1|ch2|...>
       python exp44_heldout_generator.py rf <ch0|ch1|...>
       python exp44_heldout_generator.py cnn <ch0|ch1|...>
       python exp44_heldout_generator.py downstream <ch0|ch1|...> <NASA|ESA> <adopted|official|retrained>
       python exp44_heldout_generator.py nearest <ch0|ch1|...>
       python exp44_heldout_generator.py table
"""
import argparse
import json
import math
import os
import time

import numpy as np

if os.environ.get("EXP44_CPU"):
    # Keeps the scoring modes on the CPU without hiding the devices from the driver:
    # CUDA_VISIBLE_DEVICES=-1 ended these processes with 0xc0000005 in nvdxgdmal64.dll.
    import torch
    torch.cuda.is_available = lambda: False

import bs_common as B
import exp18_retrain as R18

ROOT = os.path.join(B.HERE, "heldout_retrain")
RES = os.path.join(B.HERE, "results")
OFFICIAL = os.path.join(B.TESI, "Scripts", "Diffusion", "ConditionalDiffusionUNet_Unified.pth")
MIN_REF = R18.MIN_MISSION
SAVE_EVERY = 50
SPLITS = ("ch0", "ch1", "ch2")
DOWNSTREAM_SETS = {"adopted": ["REAL", "ADOPTED", "REAL+ADOPTED"], "official": ["ADOPTED", "REAL+ADOPTED"],
                   "retrained": ["ADOPTED", "REAL+ADOPTED"]}
# Correlation above which a generated segment is counted as a copy of a real one.
COPY = 0.99
KNN = 3


def keep_awake():
    """Keeps the system out of idle sleep while the process runs; the request ends with the process."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def model_path(tag, root=ROOT):
    """Checkpoint path of a segment model trained without the test channels."""
    return os.path.join(R18.RT_DIR, f"{tag}.pth") if tag == "ch0" else os.path.join(root, f"{tag}.pth")


def pool_folder(tag):
    """Pool folder of a segment model trained without the test channels."""
    return os.path.join(R18.RT_DIR, f"pools_{tag}") if tag == "ch0" else os.path.join(ROOT, f"pools_{tag}")


# ------------------------------------------------------------------------------------------------ training

def train(tag, epochs, root, save_every, stop_after):
    """Recipe and data of exp18_retrain.train, with a resume checkpoint every save_every epochs."""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import ConditionalDiffusionUNet_Unified as U
    from ConditionalDiffusionUNet_ProofOfConcept import ConditionalUNet1D
    from DiffusionUNet_ProofOfConcept import EMA

    if tag == "ch0":
        raise ValueError("split 0 is the model of exp18_retrain.py, which is only read")
    model_file, resume = model_path(tag, root), os.path.join(root, f"resume_{tag}.pth")
    if os.path.exists(model_file):
        print("already trained", model_file, flush=True)
        return
    keep_awake()
    os.makedirs(root, exist_ok=True)
    args = U.build_arg_parser().parse_args([])
    official = torch.load(OFFICIAL, map_location="cpu", weights_only=False)
    names = official["class_names"]
    B.cu.set_seed(args.seed)
    device = B.cu.get_device(False)
    seg, lab = R18.training_segments(tag, names)
    print("kept real segments per class", dict(zip(names, np.bincount(lab, minlength=len(names)).tolist())), flush=True)
    seg, lab = U.augment_segments_if_scarce(seg, lab, len(names), args.augment_threshold, args.seed)
    n = len(seg)
    per_epoch = math.ceil(n / args.batch_size)
    total = epochs * per_epoch
    print(f"training segments after augmentation: {n}, {epochs} epochs, {total} steps", flush=True)
    data = torch.tensor(seg[:, None, :] * 2.0 - 1.0, device=device)
    labels = torch.tensor(lab, device=device)
    counts = torch.bincount(torch.tensor(lab), minlength=len(names)).float()
    weights = (1.0 / counts[torch.tensor(lab)]).double()
    T = args.timesteps
    alpha_bar = torch.cumprod(1.0 - torch.linspace(0.0001, 0.02, T, device=device), dim=0)
    model = ConditionalUNet1D(num_classes=len(names), base_ch=args.base_ch).to(device)
    ema = EMA(model, decay=args.ema_decay)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = max(1, min(200, total // 20))
    sched = optim.lr_scheduler.SequentialLR(
        opt, [optim.lr_scheduler.LinearLR(opt, start_factor=1e-3, end_factor=1.0, total_iters=warm),
              optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warm)], milestones=[warm])
    start, log, done = 0, [], 0.0
    if os.path.exists(resume):
        st = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        ema.shadow.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["rng_cpu"].cpu())
        torch.cuda.set_rng_state(st["rng_cuda"].cpu())
        start, log, done = st["epoch"], st["log"], st["minutes"]
        print(f"resumed at epoch {start} ({done:.1f} min)", flush=True)
    t0 = time.time()
    for ep in range(start, epochs):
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
        minutes = done + (time.time() - t0) / 60
        if (ep + 1) % 50 == 0 or ep == 0 or ep + 1 == epochs:
            log.append((ep + 1, (tot / nb).item(), minutes))
            print(f"epoch {ep + 1}/{epochs} loss {log[-1][1]:.5f} {minutes:.1f} min", flush=True)
        if (ep + 1) % save_every == 0 and ep + 1 < epochs:
            # The file is replaced only once fully written, so an interruption never leaves it truncated.
            torch.save(dict(model=model.state_dict(), ema=ema.shadow.state_dict(), opt=opt.state_dict(),
                            sched=sched.state_dict(), rng_cpu=torch.get_rng_state(),
                            rng_cuda=torch.cuda.get_rng_state(), epoch=ep + 1, log=log, minutes=minutes),
                       resume + ".tmp")
            os.replace(resume + ".tmp", resume)
        if stop_after and ep + 1 == stop_after:
            print(f"stopped after epoch {ep + 1}", flush=True)
            return
    torch.save({**{k: v for k, v in official.items() if k != "state_dict"}, "state_dict": ema.shadow.state_dict(),
                "excluded": tag, "epochs": epochs, "steps": total, "log": log}, model_file + ".tmp")
    os.replace(model_file + ".tmp", model_file)
    print("saved", model_file, flush=True)


def pools(tag):
    """Generate the segment pools of a model trained without the test channels."""
    import torch
    import exp13_finetune as F

    if tag == "ch0":
        raise ValueError("the pools of split 0 come from exp18_retrain.py, which are only read")
    keep_awake()
    net, ck = F.load_model(model_path(tag))
    net.eval()
    out = pool_folder(tag)
    os.makedirs(out, exist_ok=True)
    for ci, c in enumerate(ck["class_names"]):
        for s in B.SEEDS:
            path = os.path.join(out, f"pool_{c}_{s}.npy")
            if not os.path.exists(path):
                n = len(np.load(os.path.join(F.OFFICIAL_POOLS, f"pool_{c}_{s}.npy"), mmap_mode="r"))
                np.save(path + ".tmp.npy", F.gen(net, ci, n, s, R18.GUIDANCE[c]))
                os.replace(path + ".tmp.npy", path)
        print("pools", c, flush=True)
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ segment sources

def use_source(source, tag):
    """Points the composition of the adopted configuration to the segments of one source."""
    import adopted as A
    import exp13_finetune as F

    folder = {"adopted": A.POOLS, "official": F.OFFICIAL_POOLS}.get(source) or pool_folder(tag)
    A.pool_path = lambda c, seed, folder=folder: os.path.join(folder, f"pool_{c}_{seed}.npy")
    A.use_adopted_pools()


def sources_of(cname):
    """Segment sources compared for one class."""
    return ("adopted", "official", "retrained") if cname == "Erratic_Behavior" else ("adopted", "retrained")


def context(cname):
    """Evaluation context of one class, ESA or NASA."""
    import adopted as A
    import nasa_eval as NE
    import tc_eval as E

    ctx = E.Ctx(cname) if cname in A.ESA else NE.NCtx(cname)
    if not np.array_equal(ctx.meta.channel.values, B.real_class(cname)[1].channel.values):
        raise RuntimeError(f"{cname}: context rows differ from the real rows")
    return ctx


def real_intervals(cname, ctx):
    """Real fault intervals of the windows of one class."""
    import adopted as A
    import exp7_nasa_outside as N7

    if cname in A.ESA:
        return np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
    return N7.class_intervals(cname)


def reference(ex, seed):
    """Reference windows of one evaluation seed: the excluded rows, at most B.N_MAX (as in exp18_retrain.evaluate)."""
    pick = np.flatnonzero(ex)
    if len(pick) > B.N_MAX:
        pick = np.sort(np.random.default_rng(seed).choice(pick, B.N_MAX, replace=False))
    return pick


# ------------------------------------------------------------------------------------------------ discriminators

def rf_disc(real, synth, seed):
    """First forest of exp5_xai.rf_explain: same features, split and trees."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    X = np.nan_to_num(np.concatenate([B.cu.extract_features(real), B.cu.extract_features(synth)]))
    y = np.concatenate([np.ones(len(real)), np.zeros(len(synth))])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=int(os.environ.get("EXP44_WORKERS", 4))).fit(Xtr, ytr)
    return abs(float((clf.predict(Xte) == yte).mean()) - 0.5)


def discriminators(tag, kind):
    """Discriminator evaluation of the pools of one held-out generator."""
    import adopted as A

    keep_awake()
    path = os.path.join(RES, f"heldout_generator_{kind}_{tag}.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    if kind == "cnn":
        import exp5_xai as X
        X.OUT = os.path.join(ROOT, "saliency")
        os.makedirs(X.OUT, exist_ok=True)
    for cname in B.CLASSES:
        ex = R18.excluded(cname, tag)
        if ex.sum() < MIN_REF:
            continue
        ctx = context(cname)
        iv_real = real_intervals(cname, ctx)
        for source in sources_of(cname):
            key = f"{cname}|{source}"
            if key in res:
                continue
            t0 = time.time()
            use_source(source, tag)
            rows = []
            for s in B.SEEDS:
                pick = reference(ex, s)
                synth, iv_s = A.generate(cname, ctx, s, len(pick), ~ex, return_iv=True)
                if kind == "rf":
                    rows.append(rf_disc(ctx.real[pick], synth, s))
                else:
                    X.CUR = f"{tag}_{source}_{cname}"
                    rows.append(X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)["disc"])
            res[key] = dict(rows=rows, mean=float(np.mean(rows)), std=float(np.std(rows)), n_ref=int(len(pick)))
            json.dump(res, open(path, "w"), indent=1)
            print(f"[{kind} {tag}] {cname:17s} {source:9s} n {len(pick):4d}  {np.mean(rows):.3f}+-{np.std(rows):.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------ downstream

def downstream(tag, src, source):
    """Downstream test of the pools of one held-out generator."""
    import adopted as A  # noqa: F401  (registers ADOPTED in the evaluation loops)
    import exp14_downstream as D

    keep_awake()
    k = int(tag[2:])
    workers = int(os.environ.get("EXP44_WORKERS", 4))
    forest, split = D.RandomForestClassifier, D.channel_split
    D.RandomForestClassifier = lambda n, n_jobs, random_state, class_weight: forest(
        n, n_jobs=workers, random_state=random_state, class_weight=class_weight)
    D.channel_split = lambda channels, s, cap=B.N_MAX: split(channels, k, cap)
    for c in D.CLASSES[src]:
        test, _, allowed = D.channel_split(B.real_class(c)[1].channel.values, 0)
        ex = R18.excluded(c, tag)
        if not ex[test].all() or (allowed & ex).any():
            raise RuntimeError(f"{c}: the downstream split differs from the excluded half of {tag}")
    use_source(source, tag)
    D.run(src, DOWNSTREAM_SETS[source], tag=f"heldout_generator_downstream_{src}_{tag}_{source}")


# ------------------------------------------------------------------------------------------------ copying and diversity

def standardized(x):
    """Segments with zero mean and unit deviation, without the constant ones (correlation undefined)."""
    x = np.asarray(x, dtype=np.float64)
    sd = x.std(axis=1)
    keep = sd > 1e-6
    return (x[keep] - x[keep].mean(axis=1, keepdims=True)) / sd[keep, None]


def nearest_corr(a, b, skip_self=False):
    """Largest correlation of every row of a with the rows of b, in blocks."""
    out = np.empty(len(a))
    for i in range(0, len(a), 256):
        c = a[i:i + 256] @ b.T / b.shape[1]
        if skip_self:
            c[np.arange(c.shape[0]), np.arange(i, i + c.shape[0])] = -np.inf
        out[i:i + 256] = c.max(axis=1)
    return out


def knn_radius(x, k=KNN):
    """Distance of every row of x to its k-th nearest neighbour in x."""
    from scipy.spatial.distance import cdist
    return np.sort(cdist(x, x), axis=1)[:, k]


def coverage(points, support, radius):
    """Share of the points inside at least one ball of the support (improved precision and recall)."""
    from scipy.spatial.distance import cdist
    return float((cdist(points, support) <= radius[None, :]).any(axis=1).mean())


def nearest(tag):
    """
    Copying: for the generated segments of the retrained and of the official
    model, share with correlation above COPY with a real segment of the training
    half and of the excluded half, with the same share for the real segments of
    the excluded half against the training half (control without any generator).
    The closer-to-training share compares each generated segment with equally many
    segments of the two halves; a value near .5 means that the generator is no
    closer to its training data than to unseen data of the same class.
    Diversity: precision and recall of the k-nearest-neighbour supports of real
    (excluded half) and generated segments (Kynkaanniemi et al., 2019).
    """
    import exp13_finetune as F

    keep_awake()
    _, meta = B.pool()
    seg = np.load(os.path.join(B.HERE, "cache", "segments.npy"))
    res = {}
    for cname in B.CLASSES:
        idx = np.flatnonzero(meta.cls.values == cname)
        ex = R18.excluded(cname, tag)
        tr, ho = seg[idx[~ex]], seg[idx[ex]]
        zt, zh = standardized(tr), standardized(ho)
        row = dict(n_train=len(tr), n_excluded=len(ho), n_train_varying=len(zt), n_excluded_varying=len(zh))
        if min(len(zt), len(zh)) <= KNN:
            res[cname] = row
            continue
        row["real_excluded_vs_train"] = float((nearest_corr(zh, zt) > COPY).mean())
        row["real_train_vs_train"] = float((nearest_corr(zt, zt, skip_self=True) > COPY).mean())
        row["median_real_excluded_vs_train"] = float(np.median(nearest_corr(zh, zt)))
        for source, folder in (("retrained", pool_folder(tag)), ("official", F.OFFICIAL_POOLS)):
            g = np.concatenate([np.load(os.path.join(folder, f"pool_{cname}_{s}.npy")) for s in B.SEEDS])
            g = g[np.random.default_rng(0).permutation(len(g))[:1500]]
            zg = standardized(g)
            best_t, best_h = nearest_corr(zg, zt), nearest_corr(zg, zh)
            m = min(len(zt), len(zh))
            closer = []
            for rep in range(20):
                r = np.random.default_rng(rep)
                a = nearest_corr(zg, zt[r.choice(len(zt), m, replace=False)])
                b = nearest_corr(zg, zh[r.choice(len(zh), m, replace=False)])
                closer.append(float((a > b).mean() + 0.5 * (a == b).mean()))
            r_h = knn_radius(zh)
            r_g = knn_radius(zg[:1000])
            row[source] = dict(n_generated=len(g), n_varying=len(zg),
                               copy_of_train=float((best_t > COPY).mean()), copy_of_excluded=float((best_h > COPY).mean()),
                               median_train=float(np.median(best_t)), median_excluded=float(np.median(best_h)),
                               closer_to_train=float(np.mean(closer)),
                               precision=coverage(zg, zh, r_h), recall=coverage(zh, zg[:1000], r_g))
        res[cname] = row
        print(f"[nearest {tag}] {cname:17s} control {row['real_excluded_vs_train']:.3f}  " + "  ".join(
            f"{s}: copy train {row[s]['copy_of_train']:.3f} excluded {row[s]['copy_of_excluded']:.3f} closer "
            f"{row[s]['closer_to_train']:.3f} prec {row[s]['precision']:.3f} rec {row[s]['recall']:.3f}"
            for s in ("retrained", "official")), flush=True)
        json.dump(res, open(os.path.join(RES, f"heldout_generator_nearest_{tag}.json"), "w"), indent=1)


# ------------------------------------------------------------------------------------------------ tables

def table():
    """Per-class scores of every available split, with their mean over the splits."""
    def load(name):
        """Result file of the given name, or None when it is missing."""
        p = os.path.join(RES, name)
        return json.load(open(p)) if os.path.exists(p) else None

    for kind in ("rf", "cnn"):
        print(f"\nDiscriminator {kind} (0 = indistinguishable, .5 = separable)")
        for cname in B.CLASSES:
            for source in sources_of(cname):
                vals = [(t, (load(f"heldout_generator_{kind}_{t}.json") or {}).get(f"{cname}|{source}")) for t in SPLITS]
                vals = [(t, v["mean"]) for t, v in vals if v]
                if vals:
                    print(f"  {cname:17s} {source:9s} " + "  ".join(f"{t} {v:.3f}" for t, v in vals)
                          + f"  mean {np.mean([v for _, v in vals]):.3f}")
    print("\nDownstream (fault type macro F1 / detector balanced accuracy / false alarms)")
    for src in ("ESA", "NASA"):
        for source in ("adopted", "official", "retrained"):
            for st in DOWNSTREAM_SETS[source]:
                parts = []
                for t in SPLITS:
                    d = load(f"heldout_generator_downstream_{src}_{t}_{source}.json")
                    if d and st in d:
                        parts.append((t, *(float(np.mean([r[m] for r in d[st]])) for m in ("f1", "bacc", "fpr"))))
                if parts:
                    print(f"  {src:4s} {source:9s} {st:14s} " + "  ".join(f"{p[0]} {p[1]:.3f}/{p[2]:.3f}/{p[3]:.3f}" for p in parts)
                          + "  mean " + "/".join(f"{np.mean([p[i] for p in parts]):.3f}" for i in (1, 2, 3)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "pools", "rf", "cnn", "downstream", "nearest", "table"])
    ap.add_argument("tag", nargs="?")
    ap.add_argument("src", nargs="?")
    ap.add_argument("source", nargs="?")
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--save-every", type=int, default=SAVE_EVERY)
    ap.add_argument("--stop-after", type=int, default=0)
    a = ap.parse_args()
    if a.mode == "train":
        train(a.tag, a.epochs, a.root, a.save_every, a.stop_after)
    elif a.mode == "pools":
        pools(a.tag)
    elif a.mode in ("rf", "cnn"):
        discriminators(a.tag, a.mode)
    elif a.mode == "downstream":
        downstream(a.tag, a.src, a.source)
    elif a.mode == "nearest":
        nearest(a.tag)
    else:
        table()
