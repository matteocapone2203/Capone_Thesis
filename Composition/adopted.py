"""
Adopted configuration of the composition: one entry point for every class.

    Anomalies, Rare_Events   acquisition chain on the satellite dynamics with the
                             edge-preserving stretch and side anchoring at the
                             interval ends (signed steps of the paired real window)
    Comm_Gaps                acquisition chain on the satellite dynamics, unchanged
    Bias, Drifting, Spikes   NASA composition with paired outside parts, official segments
    Erratic_Behavior         NASA composition with paired outside parts, segments of the
                             fine-tuned model (window discriminator on the hard classes)

The segment pools of the configuration are copied into adopted/pools (official
pools for every class except Erratic_Behavior, whose pools come from the
fine-tuned model); the official pools are only read.

Satellite background of the ESA classes (ADOPTED_BG):
  stationary   1.5 orbits of one random axis of the long nominal run
               (longrun/day_seed1.mat, simulink/run_long_nominal.m) after its
               initial transient, without tiling (longrun/bg_stationary.py);
               results carry the suffix _st
  export       the first-orbit export tiled by tc_sat.sat_chunk, which starts
               with the attitude transient; results without suffix

Isolated impulses of the acquisition chain of the ESA classes (ADOPTED_IMP):
  interval     inside the fault interval of the paired window, where the fitted
               impulses lie in the real windows (interval_impulses); results
               carry the suffix _sti (_i with the export background)
  window       at uniform positions over the whole window (tc_core.impulses),
               which places part of them outside the interval

Toggles of the acquisition chain of the ESA classes (ADOPTED_TOG):
  interval     onset rate and run length fitted separately inside and outside
               the fault interval of the paired window and replayed on the
               matching samples (interval_toggle_fit, interval_toggles); results
               carry the suffix t after the others (_stit with the stationary
               background and the impulses inside the interval)
  window       one rate over the whole window (tc_core.toggles)
The NASA classes use none of these; their results keep the names without suffix.
Scripts that import this module and whose results predate these settings
reproduce them with ADOPTED_BG=export ADOPTED_IMP=window ADOPTED_TOG=window.

Usage: python adopted.py pools                   copy the pools of the configuration
       python adopted.py eval                    RF protocol (TC_SPLIT / NT_SPLIT select the split)
       python adopted.py cnn                     CNN discriminator, default split
       python adopted.py steps                   level steps at the interval ends (seed 0)
       python adopted.py simexport | simcompare <class>   Simulink check of the ESA composition
"""
import contextlib
import json
import os
import shutil
import sys

import numpy as np
from scipy.io import loadmat

import bs_common as B
import ConditionalDiffusionUNet_Unified as U
import exp10_noise as NZ
import exp13_finetune as F13
import exp22_edges as X22
import exp7_nasa_outside as N7
import nasa_eval as NE
import tc_core as T
import tc_eval as E
import tc_sat as S

HERE = os.path.join(B.HERE, "adopted")
POOLS = os.path.join(HERE, "pools")
FT_POOLS = os.path.join(B.HERE, "cache", "ft19pools", "winr")
RES = os.path.join(B.HERE, "results")

ESA = ("Anomalies", "Rare_Events", "Comm_Gaps")
NASA = ("Bias", "Drifting", "Erratic_Behavior", "Spikes")
# Composition and segment source of every class.
CONFIG = {"Anomalies": ("TCSna", "official"), "Rare_Events": ("TCSna", "official"), "Comm_Gaps": ("TCSn", "official"),
          "Bias": ("N3p", "official"), "Drifting": ("N3p", "official"),
          "Erratic_Behavior": ("N3p", "finetuned"), "Spikes": ("N3p", "official")}
BACKGROUND = os.environ.get("ADOPTED_BG", "stationary")
IMPULSES = os.environ.get("ADOPTED_IMP", "interval")
TOGGLES = os.environ.get("ADOPTED_TOG", "interval")
LONG_RUN = os.path.join(B.HERE, "longrun", "day_seed1.mat")
# The spread of every axis is back within 1.5 times its steady value after 2% of the first orbit.
SKIP_ORBITS = 0.05
# Toggle parameters inside and outside the fault interval, per side.
TOG_KEYS = tuple(f"{p}_{k}_{part}" for k in ("up", "dn") for part in ("in", "out") for p in ("rho", "lam"))
_long = {}
_toggle_bank = {}
_window_impulses = T.impulses
_window_texture = T.apply_texture


def tag():
    """Suffix of the result names of the ESA classes."""
    t = "" if BACKGROUND == "export" else "_st"
    if IMPULSES == "interval":
        t = (t or "_") + "i"
    if TOGGLES == "interval":
        t = (t or "_") + "t"
    return t


def long_run_chunk(rng, n=B.L):
    """tc_sat.CYCLES orbits of one random axis of the long run after the transient, from a random start, resampled to n samples."""
    if not _long:
        d = loadmat(LONG_RUN)
        per_orbit = float(d["T_orb"].item()) / float(d["t"][1, 0] - d["t"][0, 0])
        _long["w"], _long["per_orbit"] = d["w"][int(SKIP_ORBITS * per_orbit):].astype(np.float64), per_orbit
    w = _long["w"]
    sig = w[:, rng.integers(0, w.shape[1])]
    n_slice = int(round(S.CYCLES * _long["per_orbit"]))
    start = rng.integers(0, len(sig) - n_slice + 1)
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, n_slice), sig[start:start + n_slice])


@contextlib.contextmanager
def background():
    """Satellite chunks of the configured background while the ESA windows are composed."""
    old = S.sat_chunk
    if BACKGROUND == "stationary":
        S.sat_chunk = long_run_chunk
    try:
        yield
    finally:
        S.sat_chunk = old


def interval_impulses(n, imp, rng):
    """
    tc_core.impulses with the excursions inside the fault interval [imp_lo, imp_hi]:
    the same draws from the random generator, the start positions mapped onto the
    interval and the runs cut at its end. Identical to tc_core.impulses when the
    interval is the whole window or imp carries no interval.
    """
    if "imp_lo" not in imp:
        return _window_impulses(n, imp, rng)
    lo, hi = int(imp["imp_lo"]), min(int(imp["imp_hi"]), n - 1)
    y = np.zeros(n, dtype=np.float64)
    placed = []
    gap = T.cluster_gap(n)
    for key, sgn in (("up", 1.0), ("dn", -1.0)):
        k = int(round(imp.get(f"imp_n_{key}", 0.0)))
        if k <= 0:
            continue
        a_med, a_max = max(imp[f"imp_a_{key}"], 1e-12), max(imp[f"imp_amax_{key}"], 1e-12)
        amps = np.exp(rng.uniform(np.log(a_med), np.log(max(a_max, a_med)), k))
        amps[0] = a_max
        anchors = list(placed)
        for i, a in enumerate(amps):
            d = max(1, int(rng.geometric(1.0 / max(imp[f"imp_len_{key}"], 1.0))))
            last = max(lo, hi + 1 - d)
            if anchors:
                s = int(np.clip(anchors[i % len(anchors)] + rng.integers(-gap, gap + 1), lo, last))
            else:
                u = int(rng.integers(0, max(n - d, 1)))
                s = lo + u * (last - lo + 1) // max(n - d, 1)
            placed.append(s)
            y[s:min(s + d, hi + 1)] += sgn * a
    return y


def interval_toggle_fit(x, slow, lo, hi):
    """
    Toggle onset rate and mean run length inside [lo, hi] and on the two sides
    together, from the toggle masks of tc_core.fit_texture on the whole window
    (dict with TOG_KEYS), with the whole-window parameters. A side whose toggles
    the whole-window fit discards has zero rate in both parts.
    """
    tex, up, dn = T.fit_texture(x, slow, return_masks=True)
    out = {}
    for key, m in (("up", up), ("dn", dn)):
        for part, pieces in (("in", [m[lo:hi + 1]]), ("out", [m[:lo], m[hi + 1:]])):
            n = sum(len(p) for p in pieces)
            runs = [T._runs(p) for p in pieces if len(p)]
            k = sum(r[0] for r in runs)
            lam = sum(r[0] * r[1] for r in runs) / k if k else 1.0
            on = tex[f"rho_{key}"] > 0 and n > 0
            out[f"rho_{key}_{part}"] = k / n if on else 0.0
            out[f"lam_{key}_{part}"] = max(lam, 1.0) if on else 1.0
    return tex, out


def toggle_bank(cname):
    """Toggle parameters inside and outside the interval for every bank window of an ESA class (cached)."""
    if cname not in _toggle_bank:
        import pandas as pd
        path = os.path.join(B.HERE, "cache", f"toggles_interval_{cname}{T.BANK_TAG}.csv")
        if not os.path.exists(path):
            bank = pd.read_csv(os.path.join(B.HERE, "cache", f"bank_{cname}{T.BANK_TAG}.csv"))
            data, _ = B.pool()
            rows, worst = [], 0.0
            for j in range(len(bank)):
                b = bank.iloc[j]
                x = np.asarray(data[int(b.pool_index)], dtype=np.float64)
                lo, hi = int(b.lo), min(int(b.hi), len(x) - 1)
                tex, tog = interval_toggle_fit(x, T.slow_part(x), lo, hi)
                worst = max(worst, max(abs(tex[k] - float(b[k])) for k in ("rho_up", "rho_dn")))
                rows.append([tog[k] for k in TOG_KEYS])
            # The whole-window rates must equal those of the bank, otherwise the bank predates the current fit.
            if worst > 1e-9:
                raise RuntimeError(f"{cname}: whole-window toggle rates differ from the bank ({worst:.3g})")
            pd.DataFrame(rows, columns=list(TOG_KEYS)).to_csv(path, index=False)
        _toggle_bank[cname] = pd.read_csv(path)
    return _toggle_bank[cname]


def interval_toggles(n, lo, hi, rates, rng):
    """
    tc_core.toggles with piecewise rates: rates holds (rho, lam) for the samples
    before lo, inside [lo, hi] and after hi. The switch state carries over the
    part boundaries; a run that reaches one is redrawn with the rates of the new
    part (geometric durations are memoryless), so that every onset and release
    is decided with the rates of the sample where it occurs. With one part over
    the whole window the draws are those of tc_core.toggles.
    """
    out = np.zeros(n, dtype=np.float64)
    on, cross = False, False
    for (a, e), (rho, lam) in zip(((0, lo), (lo, hi + 1), (hi + 1, n)), rates):
        k = a
        p_off = min(max((1.0 - rho) / max(lam, 1.0), 1e-9), 1.0)
        while k < e and (on or rho > 0):
            d = int(rng.geometric(p_off if on else rho)) - (1 if cross or not on else 0)
            cross = False
            if on:
                out[k:min(k + d, e)] = 1.0
            if k + d >= e:
                cross = True
                break
            k += d
            on = not on
    return out


def interval_texture(slow, tex, rng):
    """
    tc_core.apply_texture with the toggles of interval_toggles (rates inside and
    outside the fault interval [imp_lo, imp_hi]); the same stages and draw order.
    Without the interval rates in tex it is tc_core.apply_texture.
    """
    if "rho_up_in" not in tex:
        return _window_texture(slow, tex, rng)
    n = len(slow)
    lo, hi = int(tex["imp_lo"]), min(int(tex["imp_hi"]), n - 1)
    y = np.asarray(slow, dtype=np.float64) + tex["sigma"] * T.ar1(n, tex["phi"], rng)
    if tex.get("per_a", 0.0) > 0 and tex.get("per_p", 0.0) > 0:
        y = y + tex["per_a"] * np.sin(2 * np.pi * np.arange(n) / tex["per_p"] + rng.uniform(0, 2 * np.pi))
    for key in ("up", "dn"):
        if tex[f"rho_{key}"] > 0 and tex[f"amp_{key}"] != 0:
            side = (tex[f"rho_{key}_out"], tex[f"lam_{key}_out"])
            t = interval_toggles(n, lo, hi, [side, (tex[f"rho_{key}_in"], tex[f"lam_{key}_in"]), side], rng)
            if tex.get(f"abs_{key}", 0.0) > 0:
                y = np.where(t > 0, tex[f"lvl_{key}"], y)
            else:
                y = y + tex[f"amp_{key}"] * t
    if "imp_n_up" in tex:
        y = y + T.impulses(n, tex, rng)
    q = tex["q"]
    if q > 0:
        off = rng.random() * q
        y = q * np.round((y - off) / q) + off
    return y


def _interval_parts(window_parts):
    """exp10_noise.window_parts with the fault interval of the paired window, and with TOGGLES == "interval" its toggle rates inside and outside it, among the texture parameters."""
    def run(ctx, *a, **k):
        """Evaluation loop with the configured background, toggles and impulses."""
        parts, rng = window_parts(ctx, *a, **k)
        tog = toggle_bank(ctx.cname) if TOGGLES == "interval" else None
        out = []
        for y, tex, noise, b in parts:
            extra = {"imp_lo": float(b.lo), "imp_hi": float(b.hi)}
            if tog is not None:
                extra.update({key: float(v) for key, v in tog.iloc[int(b.name)].items()})
            out.append((y, {**tex, **extra}, noise, b))
        return out, rng
    return run


@contextlib.contextmanager
def interval_placement():
    """
    Impulses (IMPULSES == "interval") and toggle rates (TOGGLES == "interval") of
    the acquisition chain tied to the fault interval while the ESA windows are composed.
    """
    old = NZ.window_parts, T.impulses, T.apply_texture
    if IMPULSES == "interval" or TOGGLES == "interval":
        NZ.window_parts = _interval_parts(NZ.window_parts)
    if IMPULSES == "interval":
        T.impulses = interval_impulses
    if TOGGLES == "interval":
        T.apply_texture = interval_texture
    try:
        yield
    finally:
        NZ.window_parts, T.impulses, T.apply_texture = old


impulse_placement = interval_placement


def pool_path(cname, seed):
    """Path of the frozen segment pool of one class and seed."""
    return os.path.join(POOLS, f"pool_{cname}_{seed}.npy")


def copy_pools():
    """Copy the segment pools of the configuration in use into the local pool folder."""
    os.makedirs(POOLS, exist_ok=True)
    for cname, (_, src) in CONFIG.items():
        for s in B.SEEDS:
            if not os.path.exists(pool_path(cname, s)):
                d = FT_POOLS if src == "finetuned" else F13.OFFICIAL_POOLS
                shutil.copyfile(os.path.join(d, f"pool_{cname}_{s}.npy"), pool_path(cname, s))
    json.dump(CONFIG, open(os.path.join(HERE, "config.json"), "w"), indent=1)
    print("pools in", POOLS, flush=True)


def use_adopted_pools():
    """Redirect the evaluation loops to the frozen pools of the configuration in use."""
    E.segments_for = lambda ctx, seed, n, rng: U.snap_constant_segments(
        U.match_constant_fraction(np.load(pool_path(ctx.cname, seed)), n, ctx.share, rng))
    NE.gen_pool = lambda cname, seed: np.load(pool_path(cname, seed))


def _nasa(ctx, s, n, allowed, return_iv=False):
    """NASA composition of the configuration in use: generated segment paired with a real window of the same channel."""
    return N7.method(ctx, s, n, allowed, "paired", return_iv=return_iv)


def generate(cname, ctx, seed, n, allowed, return_iv=False):
    """Synthetic windows of one class with the adopted configuration."""
    if cname in ESA:
        with background(), impulse_placement():
            return X22.METHODS[CONFIG[cname][0]](ctx, seed, n, allowed, return_iv=return_iv)
    return _nasa(ctx, seed, n, allowed, return_iv=return_iv)


# Registration under one name, so that the evaluation loops of tc_eval and nasa_eval can run it.
E.METHODS["ADOPTED"] = lambda ctx, s, n, a: generate(ctx.cname, ctx, s, n, a)
NE.METHODS["ADOPTED"] = lambda ctx, s, n, a: generate(ctx.cname, ctx, s, n, a)


def evaluate():
    """Run the discriminator evaluation of the configuration in use on ESA and NASA classes."""
    use_adopted_pools()
    suffix = "heldout" if (E.SPLIT == "channel" or NE.SPLIT == "channel") else "default"
    E.run(list(ESA), ["ADOPTED"], f"adopted{tag()}_{suffix}")
    if not tag():
        NE.run(list(NASA), ["ADOPTED"], f"adopted_{suffix}")


def cnn():
    """Run the CNN discriminator evaluation of the configuration in use and store the result."""
    import exp5_xai as X
    use_adopted_pools()
    path = os.path.join(RES, f"adopted{tag()}_cnn.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    X.OUT = os.path.join(HERE, "saliency")
    os.makedirs(X.OUT, exist_ok=True)
    for cname in CONFIG:
        if cname in res or (tag() and cname not in ESA):
            continue
        X.CUR = cname
        if cname in ESA:
            ctx = E.Ctx(cname)
            iv_real = np.column_stack([ctx.bank.lo.values, ctx.bank.hi.values]).astype(int)
            split = lambda s: NZ.default_split(ctx, s)
        else:
            ctx = NE.NCtx(cname)
            iv_real = N7.class_intervals(cname)
            split = lambda s: NE.split_sets(ctx, s)
        rows = []
        for s in X.CNN_SEEDS:
            pick, allowed = split(s)
            synth, iv_s = generate(cname, ctx, s, len(pick), allowed, return_iv=True)
            r = X.cnn_explain(ctx.real[pick], iv_real[pick], synth, iv_s, s)
            r["rf"] = X.rf_explain(ctx.real[pick], synth, s)
            rows.append(r)
        res[cname] = rows
        json.dump(res, open(path, "w"), indent=1)
        d = [r["disc"] for r in rows]
        print(f"[CNN] {cname:17s} {np.mean(d):.3f}+-{np.std(d):.3f}", flush=True)


def step_report():
    """Median level step at the interval ends (relative to the range), real and adopted, seed 0, default split."""
    use_adopted_pools()
    res = {}
    for cname in ESA:
        ctx = E.Ctx(cname)
        pick, allowed = NZ.default_split(ctx, 0)
        lohi = ctx.bank[["lo", "hi"]].values.astype(int)
        real = np.concatenate([X22.steps(ctx.real[p].astype(float), *lohi[p]) for p in pick])
        w, iv = generate(cname, ctx, 0, len(pick), allowed, return_iv=True)
        syn = np.concatenate([X22.steps(w[i].astype(float), *iv[i]) for i in range(len(w))])
        res[cname] = dict(real=float(np.median(real)), adopted=float(np.median(syn)))
        print(f"{cname:12s} step real {res[cname]['real']:.4f} adopted {res[cname]['adopted']:.4f}", flush=True)
    json.dump(res, open(os.path.join(RES, f"adopted{tag()}_steps.json"), "w"), indent=1)


# ----------------------------------------------------------------------------------------- Simulink check

def simexport(cname, n=60):
    """
    Inputs of run_tc_chain (seed 0, first n reference windows) with the adopted
    background, stretch and anchoring; the toggles of tc_chain.slx have one rate
    over the whole window (the toggles inside and outside the interval are checked
    by longrun/simcheck_toggles.py).
    """
    import scipy.io as sio
    use_adopted_pools()
    ctx = E.Ctx(cname)
    pick, allowed = NZ.default_split(ctx, 0)
    if CONFIG[cname][0] == "TCSna":
        T.segment_slow = X22.segment_slow_sp
        S.sat_slow = X22.anchored_sat_slow(X22.real_jumps(cname, ctx.real, ctx.bank))
    try:
        with background(), impulse_placement():
            parts, rng = NZ.window_parts(ctx, 0, len(pick), allowed, *NZ.MODES["TCSn"])
    finally:
        T.segment_slow, S.sat_slow = X22._orig, X22._sat_slow
    slow, imp, par, ptp, py, iv = [], [], [], [], [], []
    for i, (y, tex, noise, b) in enumerate(parts[:n]):
        im = (interval_impulses if IMPULSES == "interval" else _window_impulses)(B.L, tex, rng)
        sigma = tex["sigma"] if noise is None else 0.0
        drive = im + (noise if noise is not None else 0.0)
        phase, qoff = rng.uniform(0, 2 * np.pi), rng.random() * tex["q"]
        slow.append(y); imp.append(drive); ptp.append(b.ptp); iv.append([int(b.lo), int(b.hi)])
        par.append([sigma, tex["phi"], tex["per_a"], tex["per_p"], phase,
                    tex["rho_up"], tex["amp_up"], tex["lam_up"], tex["abs_up"], tex["lvl_up"],
                    tex["rho_dn"], tex["amp_dn"], tex["lam_dn"], tex["abs_dn"], tex["lvl_dn"],
                    tex["q"], qoff, 1000 + 10 * i])
        base = {**{k: tex[k] for k in T.TEX_KEYS}, "sigma": sigma}
        py.append(E.normalize(T.apply_texture(y + drive, base, rng), b))
    name = f"adopted{tag()}_{cname}"
    sim = os.path.join(B.HERE, "simulink")
    sio.savemat(os.path.join(sim, f"io_{name}.mat"),
                dict(slow=np.array(slow), imp=np.array(imp), par=np.array(par), ptp=np.array(ptp)[:, None]))
    np.save(os.path.join(sim, f"py_{name}.npy"), np.array(py, dtype=np.float32))
    np.save(os.path.join(sim, f"iv_{name}.npy"), np.array(iv))
    print("exported", name, len(slow), "windows", flush=True)


def simcompare(cname):
    """Agreement of the Python and Simulink chain outputs and their level steps at the interval ends."""
    import scipy.io as sio
    sim = os.path.join(B.HERE, "simulink")
    name = f"adopted{tag()}_{cname}"
    py = np.load(os.path.join(sim, f"py_{name}.npy")).astype(float)
    sl = sio.loadmat(os.path.join(sim, f"out_{name}.mat"))["out"].astype(float)
    iv = np.load(os.path.join(sim, f"iv_{name}.npy"))
    st = {k: np.concatenate([X22.steps(w[i], *iv[i]) for i in range(len(w))]) for k, w in (("python", py), ("simulink", sl))}
    fp, fs = B.cu.extract_features(py.astype(np.float32)), B.cu.extract_features(sl.astype(np.float32))
    res = dict(step_q50_python=float(np.median(st["python"])), step_q50_simulink=float(np.median(st["simulink"])),
               std_rel_diff=float(np.median(np.abs(fp[:, 1] - fs[:, 1]) / np.maximum(fp[:, 1], 1e-9))),
               lag1_abs_diff=float(np.median(np.abs(fp[:, 5] - fs[:, 5]))),
               corr=float(np.median([np.corrcoef(a, b)[0, 1] for a, b in zip(py, sl)])))
    print(name, {k: round(v, 4) for k, v in res.items()}, flush=True)
    json.dump(res, open(os.path.join(RES, f"adopted{tag()}_simulink_{cname}.json"), "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("simexport", "simcompare"):
        (simexport if cmd == "simexport" else simcompare)(sys.argv[2])
    else:
        {"pools": copy_pools, "eval": evaluate, "cnn": cnn, "steps": step_report}[cmd]()
