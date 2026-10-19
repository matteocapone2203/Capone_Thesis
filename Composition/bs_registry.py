"""
Single registry of the synthesis methods and of the evaluation split.

Each experiment script registers its variants in tc_eval.METHODS (ESA) or
nasa_eval.METHODS (NASA) under a short code when it is imported. The registry
maps a descriptive name to the module and code of every method that is still
compared, with its source and role, and imports the module only when the
method is used. `split(ctx, seed, cfg)` gives the reference windows and the
pairing bank of both protocols for both sources, as in tc_eval.run and
nasa_eval.split_sets.
"""
import importlib
from dataclasses import dataclass

import numpy as np

import bs_common as B


@dataclass(frozen=True)
class Method:
    name: str
    source: str     # "ESA" or "NASA"
    module: str     # module that registers the method when imported
    code: str       # key in tc_eval.METHODS or nasa_eval.METHODS
    role: str       # "adopted", "alternative" or "diagnostic"
    text: str

    def fn(self):
        importlib.import_module(self.module)
        mod = importlib.import_module("tc_eval" if self.source == "ESA" else "nasa_eval")
        return mod.METHODS[self.code]


REGISTRY = {m.name: m for m in [
    # ESA classes (Anomalies, Rare_Events, Comm_Gaps)
    Method("esa_chain_resampled", "ESA", "exp10_noise", "TCSn", "adopted",
           "satellite background, chain of the paired window, noise resampled from its calm residual"),
    Method("esa_chain_ar1", "ESA", "tc_sat", "TCS", "alternative",
           "satellite background, chain of the paired window with AR(1) noise"),
    Method("esa_chain_linear", "ESA", "tc_eval", "TC", "alternative",
           "linear side background, chain of the paired window with AR(1) noise"),
    Method("esa_chain_generated_params", "ESA", "exp12_params", "TCSg", "alternative",
           "chain parameters drawn from a smoothed bootstrap of the bank"),
    Method("esa_chain_generated_noise", "ESA", "exp17_chaingen", "PGrb", "alternative",
           "chain parameters and noise generated from the segment, without a paired window"),
    Method("esa_injection_telemetry", "ESA", "exp20_injection", "INJe", "alternative",
           "fault injected on the measured rate of the satellite model, telemetry only"),
    Method("esa_rebuild", "ESA", "tc_eval", "REC", "diagnostic",
           "every reference window rebuilt from its own segment and parameters"),
    Method("esa_real_segment", "ESA", "tc_eval", "TCs", "diagnostic",
           "segments of real bank windows in place of the generated ones"),
    # NASA classes (Bias, Drifting, Erratic_Behavior, Spikes)
    Method("nasa_paired_background", "NASA", "exp7_nasa_outside", "N3p", "adopted",
           "generated segment on the interval, background of the paired real window outside it"),
    Method("nasa_native_chain", "NASA", "exp7_nasa_outside", "N3", "alternative",
           "generated segment with the native-resolution chain of the paired window"),
    Method("nasa_native_model", "NASA", "nasa_eval", "NW", "alternative",
           "whole native windows of the dedicated native-resolution model"),
]}


def adopted(source):
    return [m for m in REGISTRY.values() if m.source == source and m.role == "adopted"]


def context(cname):
    if B.SOURCE[cname] == "ESA":
        import tc_eval as E
        return E.Ctx(cname)
    import nasa_eval as NE
    return NE.NCtx(cname)


def split(ctx, seed, cfg):
    """Reference windows and pairing-bank mask for one seed (tc_eval.run, nasa_eval.split_sets)."""
    N = len(ctx.real)
    if cfg.split == "channel":
        ch = np.unique(ctx.meta.channel.values)
        rs = np.random.default_rng(seed)
        half = set(rs.choice(ch, len(ch) // 2, replace=False))
        in_ref = np.array([c in half for c in ctx.meta.channel.values])
        pick = np.flatnonzero(in_ref)
        if len(pick) > B.N_MAX:
            pick = np.sort(rs.choice(pick, B.N_MAX, replace=False))
        return pick, ~in_ref
    n = min(N, B.N_MAX)
    pick = np.sort(np.random.default_rng(seed).choice(N, n, replace=False)) if N > n else np.arange(N)
    if B.SOURCE[ctx.cname] == "NASA":
        # Earlier NASA protocol: the bank is the whole class (most NASA classes have fewer than 400 windows).
        return pick, np.ones(N, dtype=bool)
    allowed = np.ones(N, dtype=bool)
    allowed[pick] = False
    return pick, allowed
