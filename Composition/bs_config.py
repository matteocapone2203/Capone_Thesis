"""
Explicit evaluation configuration.

tc_eval.py and nasa_eval.py read their options from environment variables at
import (TC_SPLIT, NT_SPLIT, TC_KFRAC, TC_K, TC_NORM, TC_FEAT, TC_GS, NT_GS).
The scripts of the study keep working that way; new code builds a Config and
applies it with `applied(cfg)`, which sets the corresponding module globals
for the duration of the block and restores them afterwards, so several
configurations can be evaluated in one process without touching the
environment. Contexts (tc_eval.Ctx, nasa_eval.NCtx) depend on the feature set
and must be built inside the block.
"""
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace

import bs_common as B


@dataclass(frozen=True)
class Config:
    split: str = "window"   # "window": random reference windows; "channel": reference and bank on disjoint channels
    k_frac: float = 0.1     # share of the bank among which the paired window is drawn
    k_nn: int = 0           # fixed number of candidates (overrides k_frac when positive)
    norm: str = "range"     # ESA normalization of the composite (tc_eval.normalize)
    feat: str = "base"      # pairing descriptors: "base" (7) or "ext" (11)
    gs: str = ""            # guidance scale of the segment pools; empty for the official pools
    seeds: tuple = B.SEEDS

    @classmethod
    def from_env(cls):
        e = os.environ.get
        split = "channel" if "channel" in (e("TC_SPLIT", ""), e("NT_SPLIT", "")) else "window"
        return cls(split=split, k_frac=float(e("TC_KFRAC", "0.1")), k_nn=int(e("TC_K", "0")),
                   norm=e("TC_NORM", "range"), feat=e("TC_FEAT", "base"), gs=e("TC_GS", ""))

    def with_(self, **kw):
        return replace(self, **kw)

    @property
    def protocol(self):
        return "heldout" if self.split == "channel" else "default"

    def key(self):
        """Short identifier of the options that change the synthetic windows (used by the cache)."""
        d = Config()
        parts = [f"{k}={v}" for k, v in asdict(self).items() if k not in ("seeds",) and v != getattr(d, k)]
        return "_".join(parts) or "default"


def _targets():
    import nasa_eval as NE
    import tc_eval as E
    return E, NE


@contextmanager
def applied(cfg):
    E, NE = _targets()
    names_e = ("SPLIT", "K_FRAC", "K_NN", "NORM_MODE", "FEAT_SET", "FEAT_COLS", "GS")
    names_n = ("SPLIT", "K_FRAC", "GS", "SEEDS")
    old_e = {k: getattr(E, k) for k in names_e}
    old_n = {k: getattr(NE, k) for k in names_n}
    split = "channel" if cfg.split == "channel" else ""
    E.SPLIT, E.K_FRAC, E.K_NN, E.NORM_MODE, E.FEAT_SET, E.GS = split, cfg.k_frac, cfg.k_nn, cfg.norm, cfg.feat, cfg.gs
    E.FEAT_COLS = [f"f{c}" for c in range(7)] + ([f"g{c}" for c in range(4)] if cfg.feat == "ext" else [])
    NE.SPLIT, NE.K_FRAC, NE.GS, NE.SEEDS = split, cfg.k_frac, cfg.gs, list(cfg.seeds)
    try:
        yield cfg
    finally:
        for k, v in old_e.items():
            setattr(E, k, v)
        for k, v in old_n.items():
            setattr(NE, k, v)
