"""
Peephole diagnosis of the real-vs-synthetic discriminator (method of Capelli et al. 2026).

For every class and composition a 1-D CNN is trained to separate real from
synthetic windows (reference windows of the held-out protocol, 70/30 split).
Its classification head has a dense hidden layer y = [W|b][x;1] (128 -> 64);
the corevector of a window is v = Q'^T [x;1], with Q' the first KAPPA right
singular vectors of [W|b]. Corevectors are standardized and modelled with a
Gaussian mixture of C components (membership vector d).

Semantic tags come from a defect vocabulary built on real windows of the
pairing bank (other channels, never seen by the discriminator): each window
is kept clean (tag "real") or receives one controlled defect:

  flat_bg     background outside the interval held at the junction values
  busy_bg     random walk added to the background outside the interval
  step        constant offset on one side of the interval (junction step)
  smooth      moving average inside the interval (fine detail removed)
  noise       white Gaussian noise on the whole window
  spread      monotone power transform around the median (amplitude distribution)
  spikes      isolated impulses at random positions

U[tag, cluster] = Pr{tag | cluster} is estimated from the hard cluster
assignments of half of the vocabulary (bank windows split in two halves),
with a uniform prior over tags; clusters that no vocabulary example reaches
have an all-zero column, so 1 - sum(p) is the share left unexplained. The
peephole of a window is p = U d.

Reported per class, composition and seed: discriminator accuracy, confusion
of the tag read from the peephole on the other half of the vocabulary,
share of each defect flagged as synthetic by the discriminator, and the mean
peephole of the synthetic and real test windows.

Usage: python exp8_peephole.py [classes] [methods]
Methods: cur (adopted composition) and alt (background paired with a real
window for NASA, junction steps mapped on the real quantiles for ESA) and
tex (texture amplitude calibrated on the real roughness, exp9_texture.py).
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import uniform_filter1d
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split

import bs_common as B
import exp5_xai as X
import exp6_junction as J
import exp7_nasa_outside as N
import nasa_eval as NE
import tc_eval as E

NE.SPLIT = "channel"
TAGS = ["real", "flat_bg", "busy_bg", "step", "smooth", "noise", "spread", "spikes"]
KAPPA, C = 50, 50
SEEDS = (0, 1, 2)
PER_TAG = 200
MAX_REPS = 10
EPOCHS = 150
ESA_ALT = os.environ.get("PH_ESA_ALT", "quantile")
OUT = os.path.join(B.HERE, "exp8_peephole")
os.makedirs(OUT, exist_ok=True)
device = X.device


# ----------------------------------------------------------------------------- data
def esa_split(ctx, s):
    """Held-out protocol of tc_eval: reference from one half of the channels, bank from the other."""
    ch = np.unique(ctx.meta.channel.values)
    rs = np.random.default_rng(s)
    half = set(rs.choice(ch, len(ch) // 2, replace=False))
    in_ref = np.array([c in half for c in ctx.meta.channel.values])
    pick = np.flatnonzero(in_ref)
    if len(pick) > B.N_MAX:
        pick = np.sort(rs.choice(pick, B.N_MAX, replace=False))
    return pick, ~in_ref


def class_data(cname, mname, s):
    """Real reference windows, synthetic windows of the composition, bank windows with their intervals."""
    if B.SOURCE[cname] == "ESA":
        ctx = E.Ctx(cname)
        iv = np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
        pick, allowed = esa_split(ctx, s)
        if mname == "tex":
            import exp9_texture
            synth = exp9_texture.method(ctx, s, len(pick), allowed)
        else:
            synth = J.method(ctx, s, len(pick), allowed, None if mname == "cur" else ESA_ALT)
    else:
        ctx = NE.NCtx(cname)
        iv = N.class_intervals(cname)
        pick, allowed = NE.split_sets(ctx, s)
        if mname == "tex":
            import exp9_texture
            synth = exp9_texture.method(ctx, s, len(pick), allowed)
        else:
            synth = N.method(ctx, s, len(pick), allowed, None if mname == "cur" else "paired")
    bank = np.flatnonzero(allowed)
    return ctx.real[pick], synth, ctx.real[bank], iv[bank]


# ----------------------------------------------------------------------------- defect vocabulary
def outside_share(lo, hi):
    return 1 - (hi - lo + 1) / B.L


def defect(w, lo, hi, tag, rng):
    """Window w with one controlled defect, or None when the defect does not apply to it."""
    w = w.astype(np.float64)
    y = w.copy()
    t = np.arange(B.L)
    out = (t < lo) | (t > hi)
    if tag in ("flat_bg", "busy_bg", "step") and outside_share(lo, hi) < 0.1:
        return None
    if tag == "flat_bg":
        y[:lo] = w[lo]
        y[hi + 1:] = w[hi]
    elif tag == "busy_bg":
        # Random walk on 250 knots (native NASA resolution), standard deviation 0.08, zero at each junction.
        def walk(m):
            k = max(m // 40 + 2, 2)
            e = np.concatenate([[0.0], np.cumsum(rng.normal(size=k - 1))])
            e = e / max(e.std(), 1e-9) * 0.08
            return np.interp(np.arange(1, m + 1) / 40, np.arange(k), e)
        if lo > 0:
            y[:lo] += walk(lo)[::-1]
        if hi < B.L - 1:
            y[hi + 1:] += walk(B.L - 1 - hi)
    elif tag == "step":
        a = 0.2 * rng.choice((-1.0, 1.0))
        if lo >= B.L - 1 - hi:
            y[:lo] += a
        else:
            y[hi + 1:] += a
    elif tag == "smooth":
        y[lo:hi + 1] = uniform_filter1d(w[lo:hi + 1], 201, mode="reflect")
    elif tag == "noise":
        y += rng.normal(0.0, 0.03, B.L)
    elif tag == "spread":
        med = float(np.median(w))
        half = np.where(w >= med, max(w.max() - med, 1e-12), max(med - w.min(), 1e-12))
        u = (w - med) / half
        y = med + np.sign(u) * np.abs(u) ** rng.choice((0.5, 2.0)) * half
    elif tag == "spikes":
        for p in rng.choice(B.L - 3, 10, replace=False):
            y[p:p + rng.integers(1, 4)] += 0.3 * rng.choice((-1.0, 1.0))
    if tag != "real" and np.abs(y - w).mean() < 1e-4:
        return None
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def vocabulary(bank, iv, s):
    """
    Tagged windows from the bank: up to PER_TAG examples per tag, scanning the
    bank in random order (repeated draws of the defect when the bank is small;
    clean windows only once). Bank windows are split in two halves, U
    estimation and evaluation, so that a window and its variants share a half.
    """
    rng = np.random.default_rng(s + 7)
    perm = rng.permutation(len(bank))
    half_of = np.empty(len(bank), dtype=int)
    half_of[perm] = np.arange(len(bank)) % 2
    xs, tags, half = [], [], []
    for k, tag in enumerate(TAGS):
        cnt = 0
        for _ in range(1 if tag == "real" else MAX_REPS):
            for j in perm:
                if cnt >= PER_TAG:
                    break
                y = defect(bank[j], *iv[j], tag, rng)
                if y is not None:
                    xs.append(y)
                    tags.append(k)
                    half.append(half_of[j])
                    cnt += 1
    return np.array(xs), np.array(tags), np.array(half)


# ----------------------------------------------------------------------------- discriminator with a dense hidden layer
class PeepCNN(nn.Module):
    """Convolutional trunk of exp5_xai.WinCNN; head 128 -> 64 (target layer) -> ReLU -> 1."""

    def __init__(self):
        super().__init__()
        self.f = X.WinCNN().f
        self.dense = nn.Linear(128, 64)
        self.out = nn.Linear(64, 1)

    def pooled(self, x):
        x = torch.cat([x, 10 * torch.diff(x, dim=-1, prepend=x[..., :1])], dim=1)
        h = self.f(x)
        return torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)

    def forward(self, x):
        return self.out(torch.relu(self.dense(self.pooled(x)))).squeeze(-1)


def train(real, synth, s):
    Xw = np.concatenate([real, synth]).astype(np.float32)
    y = np.concatenate([np.ones(len(real)), np.zeros(len(synth))]).astype(np.float32)
    tr, te = train_test_split(np.arange(len(Xw)), test_size=0.3, random_state=s, stratify=y)
    torch.manual_seed(s)
    net = PeepCNN().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(Xw[:, None, :]).to(device)
    yt = torch.from_numpy(y).to(device)
    g = np.random.default_rng(s)
    for _ in range(EPOCHS):
        net.train()
        for b in np.array_split(g.permutation(tr), max(1, len(tr) // 32)):
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(net(Xt[b]), yt[b]).backward()
            opt.step()
    net.eval()
    return net, Xw, y, tr, te


@torch.no_grad()
def corevectors(net, windows):
    """v = Q'^T [x; 1] at the dense hidden layer, and the discriminator logit."""
    A = torch.cat([net.dense.weight, net.dense.bias[:, None]], dim=1)
    Q = torch.linalg.svd(A, full_matrices=True).Vh.T[:, :KAPPA]
    vs, lg = [], []
    for k in range(0, len(windows), 64):
        x = torch.from_numpy(np.asarray(windows[k:k + 64], dtype=np.float32)[:, None, :]).to(device)
        p = net.pooled(x)
        vs.append((torch.cat([p, torch.ones(len(p), 1, device=device)], dim=1) @ Q).cpu().numpy())
        lg.append(net.out(torch.relu(net.dense(p))).squeeze(-1).cpu().numpy())
    return np.concatenate(vs), np.concatenate(lg)


# ----------------------------------------------------------------------------- one class, composition and seed
def diagnose(cname, mname, s):
    real, synth, bank, iv_bank = class_data(cname, mname, s)
    net, Xw, y, tr, te = train(real, synth, s)
    voc, vtag, vhalf = vocabulary(bank, iv_bank, s)
    v_tr, _ = corevectors(net, Xw[tr])
    v_te, lg_te = corevectors(net, Xw[te])
    v_voc, lg_voc = corevectors(net, voc)
    fit = vhalf == 0
    # Standardization and mixture on the training windows and the U-estimation half of the vocabulary.
    V = np.concatenate([v_tr, v_voc[fit]])
    mu, sd = V.mean(axis=0), V.std(axis=0) + 1e-9
    gmm = GaussianMixture(C, covariance_type="diag", reg_covar=1e-3, random_state=s, max_iter=300).fit((V - mu) / sd)

    def member(v):
        return gmm.predict_proba((v - mu) / sd)

    d_voc = member(v_voc)
    cnt = np.zeros((len(TAGS), C))
    np.add.at(cnt, (vtag[fit], d_voc[fit].argmax(axis=1)), 1.0)
    cnt /= np.maximum(cnt.sum(axis=1, keepdims=True), 1.0)       # uniform prior over tags
    U = cnt / np.where(cnt.sum(axis=0, keepdims=True) > 0, cnt.sum(axis=0, keepdims=True), 1.0)
    p_voc = d_voc @ U.T
    p_te = member(v_te) @ U.T
    ev = ~fit
    conf = np.zeros((len(TAGS), len(TAGS)))
    np.add.at(conf, (vtag[ev], p_voc[ev].argmax(axis=1)), 1.0)
    conf /= np.maximum(conf.sum(axis=1, keepdims=True), 1.0)
    flagged = np.array([(lg_voc[ev & (vtag == k)] < 0).mean() if (ev & (vtag == k)).any() else np.nan
                        for k in range(len(TAGS))])
    ys = y[te]
    det = (ys == 0) & (lg_te < 0)
    return dict(
        disc=abs(float(((lg_te > 0) == (ys == 1)).mean()) - 0.5),
        n_vocab=np.bincount(vtag, minlength=len(TAGS)).tolist(),
        confusion=conf.tolist(),
        tag_acc=float(np.mean(np.diag(conf)[np.bincount(vtag[ev], minlength=len(TAGS)) > 0])),
        flagged=flagged.tolist(),
        p_synth=p_te[ys == 0].mean(axis=0).tolist(),
        p_synth_det=(p_te[det].mean(axis=0) if det.any() else np.full(len(TAGS), np.nan)).tolist(),
        p_real=p_te[ys == 1].mean(axis=0).tolist(),
        unexplained_synth=float(1 - p_te[ys == 0].sum(axis=1).mean()),
        unexplained_real=float(1 - p_te[ys == 1].sum(axis=1).mean()),
    )


if __name__ == "__main__":
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else B.CLASSES
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else ["cur", "alt"]
    path = os.path.join(B.HERE, "results", "exp8_peephole.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for cname in classes:
        for mname in methods:
            key = f"{cname}|{mname}"
            if key in res:
                continue
            t0 = time.time()
            rows = [diagnose(cname, mname, s) for s in SEEDS]
            res[key] = rows
            json.dump(res, open(path, "w"), indent=1)
            m = lambda f: np.nanmean([r[f] for r in rows], axis=0)
            print(f"{cname:17s} {mname} disc {m('disc'):.3f} tag acc {m('tag_acc'):.2f} "
                  f"flagged {' '.join(f'{t}={v:.2f}' for t, v in zip(TAGS, m('flagged')))}\n"
                  f"{'':21s} peephole synth {' '.join(f'{t}={v:.2f}' for t, v in zip(TAGS, m('p_synth')))} "
                  f"unexpl {m('unexplained_synth'):.2f} | real-tag on real {m('p_real')[0]:.2f} ({time.time() - t0:.0f}s)",
                  flush=True)
