"""
Explanations of the adopted pipeline (checkpoint and pools only read).

A  Discriminative random forest of the standard evaluation, rebuilt with the
   same features, split and seed: permutation importance of each summary
   feature on the test split, accuracy of a forest trained on that feature
   alone, and standardized difference of the feature between synthetic and
   real windows.
B  Real-vs-synthetic 1-D CNN on the raw full windows (same 70/30 split):
   held-out accuracy and gradient x (input - window mean) saliency, expressed
   in coordinates relative to the anomalous interval of each window.
C  Official class-conditional U-Net on real segments of each class: attention
   received by every bottleneck position and magnitude of the class effect
   |eps(x, t, c) - eps(x, t, null)| along the segment.

Synthetic windows are the adopted compositions: acquisition chain over the
satellite dynamics for the ESA classes and interval composition for the NASA
classes.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import bs_common as B
import common_utils as cu
import ConditionalDiffusionUNet_Unified as U
import nasa_eval as NE
import tc_core as TC
import tc_eval as TE
import tc_sat as TS
from ConditionalDiffusionUNet_ProofOfConcept import ConditionalUNet1D

OUT = os.path.join(B.HERE, "exp5_xai")
os.makedirs(OUT, exist_ok=True)
FEATS = ["mean", "std", "min", "max", "range", "lag1"]
CNN_SEEDS = (0, 1, 2)
BORDER = 100
N_BINS = 60
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- compositions with their intervals
def esa_tc(ctx, seed, n, allowed):
    """tc_sat.method with the side fits kept (chain over the satellite dynamics), returning also the intervals."""
    rng = np.random.default_rng(seed)
    sat_rng = np.random.default_rng(seed + 101)
    segs = TE.segments_for(ctx, seed, n, rng)
    fz = (TE.pair_features(segs) - ctx.f_mu) / ctx.f_sd
    cand = np.flatnonzero(allowed)
    out = np.empty((n, B.L), dtype=np.float32)
    iv = np.empty((n, 2), dtype=int)
    for i in range(n):
        d = ((ctx.fz[cand] - fz[i]) ** 2).sum(axis=1)
        j = cand[rng.choice(np.argsort(d)[:TE.k_pairing(len(cand))])]
        b = ctx.bank.iloc[j]
        y = TS.sat_slow(segs[i], b, TS.sat_chunk(sat_rng), True)
        tex = {k: float(b[k]) for k in TC.TEX_KEYS + TC.IMP_KEYS}
        out[i] = TE.normalize(TC.apply_texture(y, tex, rng), b)
        iv[i] = int(b.lo), int(b.hi)
    return out, iv


def nasa_n3(ctx, seed, n, allowed, iv_class):
    """nasa_eval.method_n3 returning also the interval of every composite."""
    segs = NE.gen_pool(ctx.cname, seed)[:n]
    iv = iv_class[allowed]
    rng = np.random.default_rng(seed)
    out = np.empty((n, B.L), dtype=np.float32)
    used = np.empty((n, 2), dtype=int)
    for i, s in enumerate(segs):
        lo, hi = iv[rng.integers(len(iv))]
        dur = int(hi - lo + 1)
        out[i, :lo] = s[0]
        out[i, lo:lo + dur] = U.stretch_segment(s, dur, nearest=False)
        out[i, lo + dur:] = s[-1]
        used[i] = lo, hi
    return out, used


def class_sets(cname):
    """Generator of (seed, real reference, real intervals, synthetic, synthetic intervals) for the adopted composition."""
    if B.SOURCE[cname] == "ESA":
        ctx = TE.Ctx(cname)
        N = len(ctx.real)
        iv_real = np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
        for s in B.SEEDS:
            n = min(N, B.N_MAX)
            pick = np.sort(np.random.default_rng(s).choice(N, n, replace=False)) if N > n else np.arange(N)
            allowed = np.ones(N, dtype=bool)
            allowed[pick] = False
            synth, iv_s = esa_tc(ctx, s, n, allowed)
            if s == 0:
                assert np.allclose(synth, TS.method(ctx, s, n, allowed, keep_lines=True)), "ESA replica mismatch"
            yield s, ctx.real[pick], iv_real[pick], synth, iv_s
    else:
        ctx = NE.NCtx(cname)
        _, meta = B.pool()
        iv_class = np.load(os.path.join(B.HERE, "cache", "intervals.npy"))[np.flatnonzero(meta.cls.values == cname)]
        for s in B.SEEDS:
            pick, allowed = NE.split_sets(ctx, s)
            synth, iv_s = nasa_n3(ctx, s, len(pick), allowed, iv_class)
            if s == 0:
                assert np.allclose(synth, NE.method_n3(ctx, s, len(pick), allowed)), "NASA replica mismatch"
            yield s, ctx.real[pick], iv_class[pick], synth, iv_s


# ----------------------------------------------------------------------------- A: discriminative random forest
def rf_explain(real, synth, seed):
    """Random forest real-versus-synthetic classifier and permutation importances of its features."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split
    Fr, Fs = cu.extract_features(real), cu.extract_features(synth)
    X = np.concatenate([Fr, Fs])
    y = np.concatenate([np.ones(len(real)), np.zeros(len(synth))])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, random_state=seed).fit(Xtr, ytr)
    acc = float((clf.predict(Xte) == yte).mean())
    perm = permutation_importance(clf, Xte, yte, n_repeats=20, random_state=seed, scoring="accuracy").importances_mean
    single = []
    for f in range(X.shape[1]):
        c1 = RandomForestClassifier(n_estimators=100, random_state=seed).fit(Xtr[:, [f]], ytr)
        single.append(abs(float((c1.predict(Xte[:, [f]]) == yte).mean()) - 0.5))
    sd = np.sqrt(0.5 * (Fr.var(axis=0) + Fs.var(axis=0))) + 1e-12
    smd = (Fs.mean(axis=0) - Fr.mean(axis=0)) / sd
    return dict(disc=abs(acc - 0.5), perm=perm.tolist(), single=single, smd=smd.tolist(),
                impurity=clf.feature_importances_.tolist())


# ----------------------------------------------------------------------------- B: raw-window CNN
class WinCNN(nn.Module):
    """Four convolutional stages on the window and its scaled first difference, global mean and max pooling."""

    def __init__(self):
        """Build the small 1D convolutional real-versus-synthetic classifier."""
        super().__init__()
        ch = [2, 16, 32, 64, 64]
        layers = []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv1d(a, b, 9, padding=4), nn.BatchNorm1d(b), nn.ReLU(), nn.MaxPool1d(4)]
        self.f = nn.Sequential(*layers[:-1])
        self.head = nn.Linear(2 * ch[-1], 1)

    def forward(self, x):
        """Score a batch of windows, using the window and its scaled first difference."""
        x = torch.cat([x, 10 * torch.diff(x, dim=-1, prepend=x[..., :1])], dim=1)
        h = self.f(x)
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)).squeeze(-1)


def relative_profile(sal, iv):
    """Saliency density (1 = uniform) binned on u: [-1,0) before the interval, [0,1] inside, (1,2] after."""
    acc, cnt = np.zeros(N_BINS), np.zeros(N_BINS)
    t = np.arange(B.L)
    for s, (lo, hi) in zip(sal, iv):
        d = s / max(s.sum(), 1e-12) * B.L
        u = np.where(t < lo, -1 + t / max(lo, 1), np.where(t <= hi, (t - lo) / max(hi - lo, 1), 1 + (t - hi) / max(B.L - 1 - hi, 1)))
        k = np.clip(((u + 1) / 3 * N_BINS).astype(int), 0, N_BINS - 1)
        a = np.bincount(k, d, N_BINS)
        c = np.bincount(k, None, N_BINS)
        m = c > 0
        acc[m] += a[m] / c[m]
        cnt[m] += 1
    return acc, cnt


def zone_shares(sal, iv):
    """Share of saliency mass and of length in: outside, interval borders (+-BORDER), interval interior."""
    mass, length = np.zeros(3), np.zeros(3)
    t = np.arange(B.L)
    for s, (lo, hi) in zip(sal, iv):
        d = s / max(s.sum(), 1e-12)
        border = ((np.abs(t - lo) <= BORDER) & (lo > 0)) | ((np.abs(t - hi) <= BORDER) & (hi < B.L - 1))
        inside = (t >= lo) & (t <= hi) & ~border
        outside = ~inside & ~border
        for z, m in enumerate((outside, border, inside)):
            mass[z] += d[m].sum()
            length[z] += m.mean()
    return (mass / len(sal)).tolist(), (length / len(sal)).tolist()


def cnn_explain(real, iv_r, synth, iv_s, seed):
    """Train the CNN real-versus-synthetic classifier and return its accuracy and saliency summary."""
    from sklearn.model_selection import train_test_split
    X = np.concatenate([real, synth]).astype(np.float32)
    y = np.concatenate([np.ones(len(real)), np.zeros(len(synth))]).astype(np.float32)
    IV = np.concatenate([iv_r, iv_s])
    idx = np.arange(len(X))
    tr, te = train_test_split(idx, test_size=0.3, random_state=seed, stratify=y)
    torch.manual_seed(seed)
    net = WinCNN().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X[:, None, :]).to(device)
    yt = torch.from_numpy(y).to(device)
    g = np.random.default_rng(seed)
    for ep in range(150):
        net.train()
        for b in np.array_split(g.permutation(tr), max(1, len(tr) // 32)):
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(net(Xt[b]), yt[b]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        p_tr = (net(Xt[tr]) > 0).float().eq(yt[tr]).float().mean().item()
        p_te = (net(Xt[te]) > 0).float().eq(yt[te]).float().mean().item()
    sal = np.empty((len(te), B.L), dtype=np.float32)
    for k in range(0, len(te), 32):
        b = te[k:k + 32]
        x = Xt[b].clone().requires_grad_(True)
        # Evidence for the true label: positive logit for real windows, negative for synthetic ones.
        sign = (2 * yt[b] - 1)
        (net(x) * sign).sum().backward()
        base = x.detach().mean(dim=-1, keepdim=True)
        sal[k:k + len(b)] = (x.grad * (x.detach() - base)).abs()[:, 0].cpu().numpy()
    out = dict(acc_train=p_tr, disc=abs(p_te - 0.5))
    for name, m in (("real", y[te] == 1), ("synth", y[te] == 0)):
        a, c = relative_profile(sal[m], IV[te][m])
        out[f"prof_{name}"], out[f"cnt_{name}"] = a.tolist(), c.tolist()
        out[f"mass_{name}"], out[f"len_{name}"] = zone_shares(sal[m], IV[te][m])
    if seed == 0:
        np.savez_compressed(os.path.join(OUT, f"sal_{CUR}.npz"), x=X[te[:400]], y=y[te[:400]], iv=IV[te[:400]],
                            sal=sal[:400])
    return out


# ----------------------------------------------------------------------------- C: U-Net attention and class effect
def unet_explain(classes):
    """Saliency of the segment model inputs per class."""
    ck = torch.load(os.path.join(B.TESI, "Scripts", "Diffusion", "ConditionalDiffusionUNet_Unified.pth"),
                    map_location=device, weights_only=False)
    net = ConditionalUNet1D(num_classes=len(ck["class_names"]), base_ch=ck["base_ch"]).to(device)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    T = U.build_arg_parser().parse_args([]).timesteps
    alpha_bar = torch.cumprod(1.0 - torch.linspace(0.0001, 0.02, T, device=device), dim=0)
    _, meta = B.pool()
    allseg = np.load(os.path.join(B.HERE, "cache", "segments.npy"))
    res = {}
    for cname in classes:
        ci = ck["class_names"].index(cname)
        seg = allseg[np.flatnonzero(meta.cls.values == cname)]
        seg = seg[np.random.default_rng(0).permutation(len(seg))[:256]]
        x0 = torch.from_numpy(seg[:, None, :] * 2 - 1).float().to(device)
        r = {"absdiff": np.abs(np.diff(seg, axis=1)).mean(axis=0).tolist()}
        for t in (100, 250, 400):
            torch.manual_seed(t)
            eps = torch.randn_like(x0)
            ab = alpha_bar[t]
            xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
            tt = torch.full((len(seg),), t, dtype=torch.long, device=device)
            with torch.no_grad():
                e_c = net(xt, tt, torch.full_like(tt, ci))
                att = net.attention_block.last_attn_weights.mean(dim=1).cpu().numpy()
                e_n = net(xt, tt, torch.full_like(tt, net.null_class_idx))
            eff = (e_c - e_n).abs()[:, 0].cpu().numpy()
            r[f"att_{t}"] = att.mean(axis=0).tolist()
            r[f"eff_{t}"] = eff.mean(axis=0).tolist()
            r[f"effrel_{t}"] = float(eff.mean() / ((e_c - eps).abs().mean().item() + 1e-12))
            # Correlation, per segment, between the class effect and the local slope magnitude.
            sl = np.abs(np.gradient(seg, axis=1))
            cc = [np.corrcoef(a, b)[0, 1] for a, b in zip(eff, sl) if a.std() > 1e-9 and b.std() > 1e-9]
            r[f"effslope_{t}"] = float(np.mean(cc)) if cc else float("nan")
        res[cname] = r
        print(f"[U] {cname:17s} eff/err t250 {r['effrel_250']:.3f}  corr(eff,|slope|) {r['effslope_250']:.2f}", flush=True)
    return res


CUR = ""
if __name__ == "__main__":
    parts = sys.argv[1] if len(sys.argv) > 1 else "ABC"
    classes = sys.argv[2].split(",") if len(sys.argv) > 2 else B.CLASSES
    path = os.path.join(B.HERE, "results", "exp5_xai.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for cname in classes:
        if ("A" not in parts or f"A|{cname}" in res) and ("B" not in parts or f"B|{cname}" in res):
            continue
        CUR = cname
        t0 = time.time()
        ra, rb = [], []
        for s, real, iv_r, synth, iv_s in class_sets(cname):
            if "A" in parts:
                ra.append(rf_explain(real, synth, s))
            if "B" in parts and s in CNN_SEEDS:
                rb.append(cnn_explain(real, iv_r, synth, iv_s, s))
        if ra:
            res[f"A|{cname}"] = ra
            m = np.mean([r["perm"] for r in ra], axis=0)
            print(f"[A] {cname:17s} disc {np.mean([r['disc'] for r in ra]):.3f} perm " +
                  " ".join(f"{f}={v:.3f}" for f, v in zip(FEATS, m)), flush=True)
        if rb:
            res[f"B|{cname}"] = rb
            print(f"[B] {cname:17s} cnn disc {np.mean([r['disc'] for r in rb]):.3f} train acc "
                  f"{np.mean([r['acc_train'] for r in rb]):.3f} mass synth {np.round(np.mean([r['mass_synth'] for r in rb], axis=0), 3)} "
                  f"len {np.round(np.mean([r['len_synth'] for r in rb], axis=0), 3)} ({time.time() - t0:.0f}s)", flush=True)
        json.dump(res, open(path, "w"), indent=1)
    if "C" in parts and "C" not in res:
        res["C"] = unet_explain(classes)
        json.dump(res, open(path, "w"), indent=1)
