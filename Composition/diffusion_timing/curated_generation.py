"""Curated generation with the corrected timing diffusion model (step 1: selection only, no retraining).

Subcommand `pool` (GPU): for every system of the default set with test incidents, the averaged
weights of each seed generate OVERSAMPLE times the windows that the test-period generation needs
(ceil(2 * test incidents / 64)). Windows of different systems share the same batches. Every
generated incident is stored with its window number; onsets are not computed here.

Subcommand `select` (CPU): the filter uses only the real training period.
  Filter quantities, per window:
    1. mean number of level-1 groups per incident;
    2. median of log10(gap + 1 s), only for sources with usable gaps.
  Band: from the 5th to the 95th percentile of the same quantity over the real training windows of
  the system, widened by TOL_GROUPS and TOL_LOG_GAP. Systems with fewer than MIN_WINDOWS training
  windows use the band of their source.
  For every system, the needed windows are drawn at random among the windows inside the band; if too
  few pass, the remaining ones are the closest outside the band. The comparison draws the same number
  of windows at random from the same pool without any filter.
  Both sets are concatenated in drawing order, onsets are cumulative gaps, and the result is
  summarised against the real test period with summarize_training.py.

Judgement, fixed before the run: selection helps if, against the real test period, the median over
sources of the error is lower than for the random draw on most of the quantities that the filter
does not use (share with one group, share with no group, gap coefficient of variation, 90th percentile
of the gap, median duration, median level-1 delay, count ratio), and if diversity does not drop by
more than 10% (distinct level-1 group patterns per window, spread between windows of one system).

Usage:
    python curated_generation.py pool --tag full2 --seeds 1 2 3 --oversample 20
    python curated_generation.py select --tag full2 --seeds 1 2 3
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
CACHE = os.path.join(HERE, "cache")
DAY = 86400.0
TOL_GROUPS = 0.10
TOL_LOG_GAP = 0.10
MIN_WINDOWS = 10
FACTOR = 2.0


def pool_path(tag, seed):
    """Path of the generated pool of one run and seed."""
    return os.path.join(RESULTS, f"curated_pool_{tag}_seed{seed}.csv.gz")


# ---------------------------------------------------------------- pool (GPU)

def make_pool(args):
    """Generate a large pool of incident windows with the corrected model."""
    import torch
    import timing_diffusion as td
    import timing_diffusion_sc as sc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for seed in args.seeds:
        if os.path.exists(pool_path(args.tag, seed)):
            raise FileExistsError(pool_path(args.tag, seed))
    x, m, windows, meta, lay, inc = td.load_dataset()
    allowed = sc.system_allowed(x, inc, lay)
    vocab_sizes = td.vocabulary_sizes()
    ab = td.cosine_alpha_bar(td.T_STEPS).to(device)
    nm = meta["norm"]
    default = inc["Default training set"].values.astype(bool)
    test = (inc["Split"] == "test").values & default

    jobs = []
    for system, d in inc[test].groupby("System", sort=True):
        first = int(d["Row"].values[0])
        n_win = max(1, int(math.ceil(FACTOR * len(d) / td.WINDOW)))
        for w in range(n_win * args.oversample):
            jobs.append((system, d["Source"].values[0], first, w, n_win, len(d)))
    info = {"jobs per seed": len(jobs), "oversample": args.oversample, "seeds": {}}
    print(f"{len(jobs)} windows per seed", flush=True)

    for seed in args.seeds:
        torch.manual_seed(1000 + seed)
        ck = torch.load(os.path.join(CACHE, f"train_{args.tag}_seed{seed}.pt"), map_location=device)
        model = sc.DenoiserSC(lay.dim, lay.v1 + lay.v2, meta["n_sources"], meta["n_vocab"]).to(device)
        model.load_state_dict(ck["ema"])
        model.eval()
        t0 = time.time()
        names = ("Source", "System", "Window", "Windows needed", "Real test incidents", "Position",
                 "Gap (s)", "Duration (s)", "Groups level 1", "Groups level 2",
                 "Delays level 1 (s)", "Level-1 groups switched on outside the system set", "Finite")
        cols = {k: [] for k in names}
        first_block = True
        for c0 in range(0, len(jobs), args.batch):
            chunk = jobs[c0:c0 + args.batch]
            firsts = np.array([j[2] for j in chunk])
            src = torch.from_numpy(meta["source"][firsts]).to(device)
            voc = torch.from_numpy(meta["vocab"][firsts]).to(device)
            al = torch.from_numpy((allowed[firsts] * 2.0 - 1.0).astype(np.float32)).to(device)
            pad = torch.zeros((len(chunk), td.WINDOW), dtype=torch.bool, device=device)
            gen = sc.ddim_sample_sc(model, ab, src, voc, al, pad, lay.dim, steps=args.ddim_steps,
                                    device=device).cpu().numpy()
            gaps = np.maximum(10 ** (gen[..., 0] * nm["gap_sd"] + nm["gap_mu"]) - 1.0, 0.0)
            durs = np.maximum(10 ** (gen[..., 1] * nm["dur_sd"] + nm["dur_mu"]) - 1.0, 0.0)
            for i, (system, source, first, w, n_win, n_real) in enumerate(chunk):
                s1, s2 = vocab_sizes[int(meta["vocab"][first])]
                a1 = allowed[first][: lay.v1][:s1] > 0
                a2 = allowed[first][lay.v1:][:s2] > 0
                b1 = gen[i][:, lay.b1][:, :s1] > 0
                b2 = gen[i][:, lay.b2][:, :s2] > 0
                fin = np.isfinite(gen[i]).all(axis=1)
                for p in range(td.WINDOW):
                    g1 = np.where(b1[p] & a1)[0]
                    g2 = np.where(b2[p] & a2)[0]
                    dl1 = np.maximum(10 ** (gen[i][p, lay.d1][g1] * nm["delay_sd"] + nm["delay_mu"]) - 1.0, 0.0)
                    cols["Source"].append(source)
                    cols["System"].append(system)
                    cols["Window"].append(w)
                    cols["Windows needed"].append(n_win)
                    cols["Real test incidents"].append(n_real)
                    cols["Position"].append(p)
                    cols["Gap (s)"].append(float(gaps[i, p]))
                    cols["Duration (s)"].append(float(durs[i, p]))
                    cols["Groups level 1"].append(";".join(map(str, g1)))
                    cols["Groups level 2"].append(";".join(map(str, g2)))
                    cols["Delays level 1 (s)"].append(";".join(f"{q:.3f}" for q in dl1))
                    cols["Level-1 groups switched on outside the system set"].append(int((b1[p] & ~a1).sum()))
                    cols["Finite"].append(bool(fin[p]))
            if c0 == 0 or (c0 // args.batch) % 10 == 0:
                done = min(c0 + args.batch, len(jobs))
                el = time.time() - t0
                print(f"seed {seed}: {done}/{len(jobs)} windows, {el:.0f} s, "
                      f"estimated end of seed in {el / done * (len(jobs) - done):.0f} s", flush=True)
            if time.time() - t0 > args.max_minutes * 60:
                raise RuntimeError(f"seed {seed} exceeded {args.max_minutes} minutes")
            last = c0 + args.batch >= len(jobs)
            if last or len(cols["Source"]) >= 200000:
                # Blocks are appended as separate gzip members, which pandas reads as one file.
                pd.DataFrame(cols).to_csv(pool_path(args.tag, seed), index=False, header=first_block,
                                          mode="w" if first_block else "a", encoding="utf-8", lineterminator="\n",
                                          compression="gzip")
                first_block = False
                cols = {k: [] for k in names}
        info["seeds"][str(seed)] = {"seconds": round(time.time() - t0, 1),
                                    "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None}
        print(f"seed {seed} pool written in {time.time() - t0:.0f} s", flush=True)
    with open(os.path.join(RESULTS, f"curated_pool_{args.tag}_info.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=2)


# ---------------------------------------------------------------- select (CPU)

def n_groups(s):
    """Number of groups in each semicolon-separated group string."""
    s = s.fillna("").astype(str)
    return s.map(lambda v: 0 if v in ("", "nan") else len(v.split(";")))


def real_training_bands():
    """Per system: band of the two filter quantities over the real training windows."""
    import timing_diffusion as td
    inc = pd.read_csv(os.path.join(td.DATA, "incidents.csv"), low_memory=False)
    _, _, windows, _, _, _ = td.load_dataset()
    gap_ok = inc["Gaps usable"].values.astype(bool) & ~inc["First of system"].values.astype(bool)
    lg = np.log10(inc["Gap (s)"].fillna(0.0).values + 1.0)
    n1 = inc["Groups level 1"].values.astype(float)
    rows = []
    for w in windows["train"]:
        ok = gap_ok[w]
        rows.append({"Source": inc["Source"].values[w[0]], "System": inc["System"].values[w[0]],
                     "groups": n1[w].mean(), "log_gap": np.median(lg[w][ok]) if ok.sum() else np.nan,
                     "gaps usable": bool(inc["Gaps usable"].values[w[0]])})
    rw = pd.DataFrame(rows)

    def band(d):
        """Band of the window quantities used by the selection rule."""
        out = {"windows": len(d), "gaps usable": bool(d["gaps usable"].all())}
        for q in ("groups", "log_gap"):
            v = d[q].dropna().values
            out[q + " lo"] = np.percentile(v, 5) if len(v) else np.nan
            out[q + " hi"] = np.percentile(v, 95) if len(v) else np.nan
        return out

    src_band = {s: band(d) for s, d in rw.groupby("Source")}
    sys_band = {s: band(d) for s, d in rw.groupby("System")}
    return src_band, sys_band, rw


def window_stats(pool):
    """Window statistics of a generated pool used by the selection rule."""
    pool = pool.copy()
    pool["n1"] = n_groups(pool["Groups level 1"])
    pool["lg"] = np.log10(pool["Gap (s)"].values + 1.0)
    st = pool.groupby(["System", "Window"]).agg(Source=("Source", "first"), needed=("Windows needed", "first"),
                                                groups=("n1", "mean"), log_gap=("lg", "median")).reset_index()
    return pool, st


def outside(v, lo, hi, tol, width):
    """Distance of a value outside the tolerance band, zero inside."""
    if np.isnan(lo):
        return 0.0
    lo, hi = lo - tol, hi + tol
    d = max(lo - v, v - hi, 0.0)
    return d / max(width + 2 * tol, 1e-6)


def draw(st, src_band, sys_band, rng):
    """Selected and random windows per system, with the pass flags of the rule."""
    sel, rnd, passed = [], [], []
    for system, d in st.groupby("System"):
        source = d["Source"].values[0]
        b = sys_band.get(system)
        if b is None or b["windows"] < MIN_WINDOWS:
            b = src_band[source]
        dist = []
        for _, r in d.iterrows():
            e = outside(r["groups"], b["groups lo"], b["groups hi"], TOL_GROUPS, b["groups hi"] - b["groups lo"])
            if b["gaps usable"]:
                e += outside(r["log_gap"], b["log_gap lo"], b["log_gap hi"], TOL_LOG_GAP,
                             b["log_gap hi"] - b["log_gap lo"])
            dist.append(e)
        dist = np.array(dist)
        need = int(d["needed"].values[0])
        win = d["Window"].values
        inside = np.where(dist == 0)[0]
        passed.append({"Source": source, "System": system, "Pool windows": len(d), "Inside the band": len(inside),
                       "Needed": need})
        if len(inside) >= need:
            pick = rng.choice(inside, size=need, replace=False)
        else:
            rest = np.setdiff1d(np.arange(len(d)), inside)
            rest = rest[np.argsort(dist[rest], kind="stable")][: need - len(inside)]
            pick = np.concatenate([rng.permutation(inside), rest])
        sel += [(system, int(w)) for w in win[pick]]
        rnd += [(system, int(w)) for w in rng.choice(win, size=need, replace=False)]
    return sel, rnd, pd.DataFrame(passed)


def assemble(pool, chosen):
    """Assemble the chosen windows into incident sequences."""
    order = pd.DataFrame(chosen, columns=["System", "Window"])
    order["Rank"] = np.arange(len(order))
    g = pool.merge(order, on=["System", "Window"]).sort_values(["System", "Rank", "Position"])
    g["Onset (s)"] = g.groupby("System")["Gap (s)"].cumsum()
    g["Position"] = g.groupby("System").cumcount()
    return g


def extra_metrics(gen, real, real_delay):
    """Quantities not covered by summarize_training.py: gap tail, delays, groups outside the set, diversity."""
    rows = []
    gen = gen.copy()
    gen["n1"] = n_groups(gen["Groups level 1"])
    for source, rs in real.groupby("Source"):
        gs = gen[gen["Source"] == source]
        rec = {"Source": source,
               "Share with a group outside the system set": float((gs["Level-1 groups switched on outside the system set"] > 0).mean())}
        if bool(rs["Gaps usable"].astype(bool).all()):
            gr = []
            for _, d in rs.groupby("System"):
                on = np.sort(d["Onset (s)"].values.astype(float))
                if len(on) > 1:
                    gr.append(np.diff(on))
            gr = np.concatenate(gr) if gr else np.array([])
            if len(gr):
                rec["Gap 90th percentile real (days)"] = float(np.percentile(gr, 90) / DAY)
                rec["Gap 90th percentile generated (days)"] = float(np.percentile(gs["Gap (s)"].values, 90) / DAY)
        dr = real_delay.get(source)
        if dr is not None and len(dr):
            dg = gs["Delays level 1 (s)"].fillna("").astype(str)
            dg = np.array([float(q) for v in dg if v not in ("", "nan") for q in v.split(";")])
            rec["Median level-1 delay real (s)"] = float(np.median(dr))
            rec["Median level-1 delay generated (s)"] = float(np.median(dg)) if len(dg) else np.nan
        # Diversity: distinct level-1 group patterns per window and spread of window means within a system.
        pat = gs.groupby(["System", "Window"])["Groups level 1"].nunique()
        rec["Distinct level-1 patterns per window"] = float(pat.mean())
        wm = gs.assign(lg=np.log10(gs["Gap (s)"] + 1.0)).groupby(["System", "Window"])["lg"].mean()
        sd = wm.groupby(level=0).std().dropna()
        rec["Spread of window mean log gap within a system"] = float(sd.mean()) if len(sd) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def select(args):
    """Apply the selection rule and write the comparison with the random draw."""
    import summarize_training as stt
    import timing_diffusion as td
    out_sum = os.path.join(RESULTS, f"curated_{args.tag}_comparison.csv")
    if os.path.exists(out_sum):
        raise FileExistsError(out_sum)
    src_band, sys_band, rw = real_training_bands()
    real = stt.real_test()
    grp = pd.read_csv(os.path.join(td.DATA, "incident_groups.csv"), low_memory=False)
    test_rows = set(real["Row"].values)
    gk = grp[(grp["Level"] == 1) & grp["Delay known"].astype(bool) & grp["Row"].isin(test_rows)]
    # A single-group incident has delay 0 by construction; delays are compared over incidents with more groups.
    multi = grp[grp["Level"] == 1].groupby("Row").size()
    gk = gk[gk["Row"].map(multi).fillna(0).values > 1]
    real_delay = {s: d["Delay (s)"].values.astype(float) for s, d in gk.groupby("Source")}

    tables, passes = [], []
    for seed in args.seeds:
        rng = np.random.default_rng(500 + seed)
        pool = pd.read_csv(pool_path(args.tag, seed), low_memory=False)
        pool, st = window_stats(pool)
        sel, rnd, ps = draw(st, src_band, sys_band, rng)
        ps["Seed"] = seed
        passes.append(ps)
        for name, chosen in (("selected", sel), ("random", rnd)):
            g = assemble(pool, chosen)
            tag = f"{args.tag}{name[:3]}"
            path = os.path.join(RESULTS, f"generated_{tag}_seed{seed}.csv")
            if os.path.exists(path):
                raise FileExistsError(path)
            keep = ["Source", "System", "Window", "Position", "Real test incidents", "Gap (s)", "Onset (s)",
                    "Duration (s)", "Groups level 1", "Groups level 2", "Delays level 1 (s)",
                    "Level-1 groups switched on outside the system set", "Finite"]
            g[keep].to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
            ex = extra_metrics(g, real, real_delay)
            ex["Seed"], ex["Draw"] = seed, name
            tables.append(ex)
    for name in ("selected", "random"):
        tag = f"{args.tag}{name[:3]}"
        s = stt.summarize(tag, args.seeds)
        s["Draw"] = name
        tables.append(s)
    pass_tab = pd.concat(passes)
    pass_tab.to_csv(os.path.join(RESULTS, f"curated_{args.tag}_pass.csv"), index=False, encoding="utf-8",
                    lineterminator="\n")
    allt = pd.concat(tables, ignore_index=True)
    allt = allt.groupby(["Draw", "Source", "Seed"]).first().reset_index()
    allt.to_csv(out_sum, index=False, encoding="utf-8", lineterminator="\n")
    bands = pd.DataFrame([{"Level": "system", "Name": k, **v} for k, v in sys_band.items()] +
                         [{"Level": "source", "Name": k, **v} for k, v in src_band.items()])
    bands.to_csv(os.path.join(RESULTS, f"curated_{args.tag}_bands.csv"), index=False, encoding="utf-8",
                 lineterminator="\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pr = pass_tab.groupby("Source")[["Pool windows", "Inside the band", "Needed"]].sum()
    print(pr.assign(share=(pr["Inside the band"] / pr["Pool windows"]).round(3)).to_string())
    num = allt.select_dtypes("number").columns.drop("Seed")
    print(allt.groupby(["Source", "Draw"])[list(num)].mean().round(3).T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pool")
    p.add_argument("--tag", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--oversample", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--ddim_steps", type=int, default=50)
    p.add_argument("--max_minutes", type=float, default=18.0)
    s = sp.add_parser("select")
    s.add_argument("--tag", required=True)
    s.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    for q in (p, s):
        q.add_argument("--results", default=None, help="output folder, for short checks only")
    a = ap.parse_args()
    if a.results:
        RESULTS = a.results
        import summarize_training
        summarize_training.RESULTS = a.results
    make_pool(a) if a.cmd == "pool" else select(a)
