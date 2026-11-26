"""
Shape generator conditioned on the time plan.

The network is the 1D U-Net of Scripts/Diffusion/DiffusionUNet_ProofOfConcept.py
(imported, not modified) with three changes:

  inputs        the noisy canvas plus two mask channels: the event mask (where
                the time plan places the event on the canvas) and the valid
                mask (where the canvas holds data); the output is the noise of
                the canvas channel only
  conditioning  embeddings of class, domain, resolution (log2 of the block
                factor f) and part (whole, onset, end) are added to the
                diffusion-step embedding, as the class embedding of
                ConditionalUNet1D does; class and domain share one null index
                each for classifier-free guidance
  loss          mean squared error on the noise over the valid points only

The event mask plays the role of the timestamp or duration mask of
audio generators: the time plan decides where the event starts and how long it
lasts, the network decides what it looks like.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
TESI = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(TESI, "Scripts", "Diffusion"))
from DiffusionUNet_ProofOfConcept import UNet1D, EMA  # noqa: E402

CLASSES = ["Anomalies", "Rare_Events", "Comm_Gaps", "Bias", "Drifting", "Erratic_Behavior", "Spikes"]
PARTS = ["whole", "onset", "end"]
LOG2F_MAX = 15


class PlanConditionedUNet1D(UNet1D):
    """UNet1D with mask channels at the input and plan embeddings added to the step embedding."""

    def __init__(self, n_classes, n_domains, base_ch=64, ch_mults=(1, 2, 4), time_dim=128):
        """Build the conditional 1D U-Net with plan channels, class and domain embeddings."""
        super().__init__(in_channels=3, base_ch=base_ch, ch_mults=ch_mults, time_dim=time_dim)
        out_ch = base_ch * ch_mults[0]
        self.out_conv = nn.Sequential(nn.GroupNorm(min(8, out_ch), out_ch), nn.SiLU(), nn.Conv1d(out_ch, 1, 1))
        self.n_classes, self.n_domains = n_classes, n_domains
        self.null_class, self.null_domain = n_classes, n_domains
        self.class_embed = nn.Embedding(n_classes + 1, time_dim)
        self.domain_embed = nn.Embedding(n_domains + 1, time_dim)
        self.part_embed = nn.Embedding(len(PARTS), time_dim)
        self.res_embed = nn.Embedding(LOG2F_MAX + 1, time_dim)

    def forward(self, x, t, event, valid, cls, dom, part, lf):
        """Noise of the canvas x (batch, 1, length) given masks (batch, 1, length) and plan indices (batch,)."""
        emb = (self.time_embed(t) + self.class_embed(cls) + self.domain_embed(dom) + self.part_embed(part)
               + self.res_embed(lf.clamp(0, LOG2F_MAX)))
        h = torch.cat([x, event, valid], dim=1)
        factor = 2 ** len(self.encoders)
        n = h.shape[-1]
        pad = (factor - n % factor) % factor
        if pad:
            h = nn.functional.pad(h, (0, pad))
        skips = []
        for (res1, res2), down in zip(self.encoders, self.downsamples):
            h = res2(res1(h, emb), emb)
            skips.append(h)
            h = down(h)
        h = self.bottleneck[0](h, emb)
        h = self.bottleneck[1](h)
        h = self.bottleneck[2](h, emb)
        for up, (res1, res2) in zip(self.upsamples, self.decoders):
            h = up(h)
            skip = skips.pop()
            if h.shape[-1] != skip.shape[-1]:
                h = nn.functional.pad(h, (0, skip.shape[-1] - h.shape[-1]))
            h = res2(res1(torch.cat([h, skip], dim=1), emb), emb)
        h = self.out_conv(h)
        return h[..., :n] if pad else h


def schedule(T, device):
    """Linear betas of the existing generators."""
    beta = torch.linspace(1e-4, 0.02, T, device=device)
    return torch.cumprod(1.0 - beta, dim=0)


def masked_loss(pred, noise, valid):
    """Mean squared error over the valid points."""
    w = valid.float()
    return ((pred - noise) ** 2 * w).sum() / w.sum().clamp_min(1.0)


@torch.no_grad()
def sample(model, event, cls, dom, part, lf, T=500, steps=50, guidance=2.0, generator=None):
    """
    Deterministic DDIM sampling of canvases in [0, 1] for the given plans.

    event (n, length) is the event mask built from the time plan; the valid mask is all ones.
    Classifier-free guidance mixes the conditional prediction with the one where class and domain
    are replaced by their null indices.
    """
    dev = next(model.parameters()).device
    n, L = event.shape
    ev = event.to(dev).float().view(n, 1, L)
    va = torch.ones_like(ev)
    cls, dom, part, lf = (v.to(dev).long() for v in (cls, dom, part, lf))
    null_c = torch.full_like(cls, model.null_class)
    null_d = torch.full_like(dom, model.null_domain)
    ab = schedule(T, dev)
    x = torch.randn(n, 1, L, device=dev, generator=generator)
    ts = torch.linspace(T - 1, 0, steps, device=dev).round().long()
    for i, t in enumerate(ts):
        tt = t.repeat(n)
        e_c = model(x, tt, ev, va, cls, dom, part, lf)
        if guidance != 1.0:
            e_u = model(x, tt, ev, va, null_c, null_d, part, lf)
            e_c = e_u + guidance * (e_c - e_u)
        a_t = ab[t]
        a_p = ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=dev)
        x0 = ((x - (1 - a_t).sqrt() * e_c) / a_t.sqrt()).clamp(-1, 1)
        x = a_p.sqrt() * x0 + (1 - a_p).sqrt() * e_c
    return ((x[:, 0] + 1) / 2).cpu().numpy()


def load(path, device="cpu"):
    """EMA weights and the index tables saved with them."""
    st = torch.load(path, map_location=device, weights_only=False)
    model = PlanConditionedUNet1D(len(st["classes"]), len(st["domains"]), base_ch=st["base_ch"],
                                  ch_mults=tuple(st["ch_mults"])).to(device)
    model.load_state_dict(st["state_dict"])
    model.eval()
    return model, st


def event_mask(length, p0, p1):
    """Event mask of a canvas for an event between points p0 and p1 (may fall outside the canvas)."""
    g = np.arange(length)
    return ((g >= np.floor(p0)) & (g <= np.ceil(p1))).astype(np.float32)


__all__ = ["PlanConditionedUNet1D", "EMA", "CLASSES", "PARTS", "schedule", "masked_loss", "sample", "load",
           "event_mask"]
