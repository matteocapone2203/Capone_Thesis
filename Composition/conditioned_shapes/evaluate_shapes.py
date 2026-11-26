"""
Evaluation of the shape generator conditioned on the time plan.

Generation (GPU): for every held-out canvas, GEN_PER_PLAN canvases are drawn with
its plan (event mask, class, domain, part, resolution), at most MAX_PER_GROUP per
(domain, class). Groups without held-out incidents are drawn with the plans of
their training canvases, for numbers without a verdict.

Comparison window: a canvas holds a different onset position every time, so the
comparison uses a crop of CROP points aligned on the event: from LEAD points
before the onset for the parts "whole" and "onset", ending LEAD points after the
end for the part "end". The onset lies between points 32 and 192 and the end
between 320 and 480, so the crop always fits the canvas. Crops are standardized
(shape only); crops with a standard deviation below FLAT_TOL are left out on
both sides and counted.

Copying measures, inside every (domain, class) and for every class pooled over
its domains (nearest neighbours always inside the same domain and class):
  A  authenticity (Alaa et al., 2022): a generated crop is flagged when it is at
     least as close to its nearest training crop j as the nearest other training
     crop of j. The reference is the held-out real crops of new incidents under the
     same test; the excess is the difference of the flagged shares.
  B  effect: Mann-Whitney comparison of the nearest similarity to the training set
     of the generated crops against that of the held-out real crops, U/(nm) - 0.5,
     negative when the generated crops are closer to the training set.
  C  share of generated crops whose nearest training similarity exceeds .99, next
     to the same share for the held-out real crops.
Bands: 95% bootstrap over the held-out incidents, each draw carrying the generated
crops drawn with that incident's plans, centered on the point value. Rule (the
rule of the earlier copying test, fixed before the run): A no_excess when the
upper end is at most MARGIN, excess when the lower end exceeds MARGIN; B
no_excess when the lower end is at least -MARGIN, excess when the upper end is
below -MARGIN; both excess: copying, both no_excess: no_evidence, otherwise
undecided. A verdict needs at least MIN_INCIDENTS held-out incidents.

Fidelity measures:
  two-sample classifier  gradient boosting on features of the crops, generated
                         against held-out real, grouped five-fold by incident,
                         area under the ROC curve; the reference is training
                         real against held-out real with the same classifier
  plan obedience         contrast of the event against the context before the
                         onset: median absolute deviation of the event points
                         from the context median, in units of the context
                         spread; generated against held-out real per class

Usage: python evaluate_shapes.py generate <model_tag>        (GPU)
       python evaluate_shapes.py measure <model_tag>         (CPU)
       python evaluate_shapes.py selfcheck                   (CPU, real data only)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MODELS = os.path.join(HERE, "models")
GEN = os.path.join(HERE, "generated")
RESULTS = os.path.join(HERE, "results")

CANVAS = 512
CROP = 256
LEAD = 32
FLAT_TOL = 1e-6
GEN_PER_PLAN = 2
MAX_PER_GROUP = 400
MIN_GROUP_GEN = 64
MARGIN = 0.05
DRAWS = 400
MIN_INCIDENTS = 5
SEED = 7
BATCH = 256


# ------------------------------------------------------------------------------------------------ data

def load_real():
    """Load the real training canvases, their metadata and the event masks."""
    meta = pd.read_csv(os.path.join(DATA, "canvases_meta.csv"))
    x = np.load(os.path.join(DATA, "canvases.npy"))
    ev = np.load(os.path.join(DATA, "event_mask.npy"))
    return meta, x, ev


def crops(x, ev, parts):
    """Crops aligned on the onset (whole, onset) or on the end (end) of the event mask."""
    out = np.empty((len(x), CROP), dtype=np.float64)
    for i in range(len(x)):
        pts = np.flatnonzero(ev[i])
        a = pts[-1] + LEAD + 1 - CROP if parts[i] == "end" else pts[0] - LEAD
        a = int(np.clip(a, 0, CANVAS - CROP))
        out[i] = x[i, a:a + CROP]
    return out


def standardize(c):
    """Standardize each canvas to zero mean and unit spread; flat canvases stay at zero."""
    sd = c.std(axis=1)
    ok = sd >= FLAT_TOL
    z = np.zeros_like(c, dtype=np.float32)
    z[ok] = ((c[ok] - c[ok].mean(axis=1, keepdims=True)) / sd[ok, None]).astype(np.float32)
    return z, ok


def nearest(a, b, chunk=2048, exclude_self=False):
    """Largest correlation of every row of a with the rows of b, and its index."""
    best = np.empty(len(a), dtype=np.float32)
    arg = np.empty(len(a), dtype=np.int64)
    for i in range(0, len(a), chunk):
        s = a[i:i + chunk] @ b.T / a.shape[1]
        if exclude_self:
            r = np.arange(i, min(i + chunk, len(a)))
            s[r - i, r] = -np.inf
        best[i:i + chunk], arg[i:i + chunk] = s.max(axis=1), s.argmax(axis=1)
    return best, arg


def plan_groups(meta):
    """Plans to draw from: held-out canvases, or training canvases where no incident is held out."""
    rng = np.random.default_rng(SEED)
    rows = []
    for (dom, cls), g in meta.groupby(["domain", "cls"]):
        held = g.index[g.split == "heldout"].to_numpy()
        source, mode = (held, "heldout") if len(held) else (g.index[g.split == "train"].to_numpy(), "train")
        per = max(GEN_PER_PLAN, int(np.ceil(MIN_GROUP_GEN / max(len(source), 1))))
        plans = np.repeat(source, per)
        if len(plans) > MAX_PER_GROUP:
            plans = np.sort(rng.choice(plans, MAX_PER_GROUP, replace=False))
        rows += [dict(row=int(p), domain=dom, cls=cls, mode=mode) for p in plans]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ generation

def generate(tag):
    """Generate the canvases of the evaluation plan with one checkpoint and cache them."""
    import torch
    from shape_model import CLASSES, PARTS, load, sample

    out = os.path.join(GEN, f"{tag}.npz")
    if os.path.exists(out):
        print("already generated", out, flush=True)
        return
    os.makedirs(GEN, exist_ok=True)
    device = torch.device("cpu" if os.environ.get("SHAPES_CPU", "") == "1" or not torch.cuda.is_available() else "cuda")
    model, st = load(os.path.join(MODELS, f"{tag}.pth"), device)
    meta, x, ev = load_real()
    plans = plan_groups(meta)
    m = meta.loc[plans.row]
    cls = torch.tensor([CLASSES.index(c) for c in m.cls])
    dom = torch.tensor([st["domains"].index(d) for d in m.domain])
    part = torch.tensor([PARTS.index(p) for p in m.part])
    lf = torch.tensor(np.round(np.log2(m.f.to_numpy())).astype(int))
    evt = torch.tensor(ev[plans.row.to_numpy()], dtype=torch.float32)
    g = torch.Generator(device=device)
    g.manual_seed(SEED)
    res, t0 = [], time.time()
    for i in range(0, len(plans), BATCH):
        sl = slice(i, i + BATCH)
        res.append(sample(model, evt[sl], cls[sl], dom[sl], part[sl], lf[sl], generator=g))
        print(f"generated {min(i + BATCH, len(plans))}/{len(plans)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    np.savez(out + ".tmp.npz", canvases=np.concatenate(res).astype(np.float32), row=plans.row.to_numpy(),
             mode=plans["mode"].to_numpy().astype(str))
    os.replace(out + ".tmp.npz", out)
    print("saved", out, flush=True)


# ------------------------------------------------------------------------------------------------ copying

def weighted_effect(real, gen, wr, wg):
    """U/(nm) - 0.5 with weights as multiplicities; U counts generated values below the real ones."""
    n, m = wr.sum(), wg.sum()
    if n == 0 or m == 0:
        return np.nan
    order = np.argsort(real, kind="stable")
    x = real[order]
    cum = np.r_[0.0, np.cumsum(wr[order])]
    left, right = np.searchsorted(x, gen, "left"), np.searchsorted(x, gen, "right")
    u = (wg * (cum[-1] - cum[right] + 0.5 * (cum[right] - cum[left]))).sum()
    return float(u / (n * m) - 0.5)


class GroupCopy:
    """Nearest-neighbour quantities of one (domain, class): training crops T, real reference R, generated G."""

    def __init__(self, zt, inc_t, zr, inc_r, zg, inc_g, leave_incident_out=False):
        """Nearest-neighbour distances among training, real held-out and generated canvases."""
        self.n_t = len(zt)
        best_tt, _ = nearest(zt, zt, exclude_self=True)
        self.near_g, j = nearest(zg, zt)
        self.flag_g = self.near_g >= best_tt[j]
        if leave_incident_out:
            # The real reference is every training crop against the training set without its incident.
            near_r = np.empty(len(zr), dtype=np.float32)
            flag_r = np.empty(len(zr), dtype=bool)
            for inc in np.unique(inc_r):
                a = np.flatnonzero(inc_r == inc)
                rest = np.flatnonzero(inc_t != inc)
                b, jj = nearest(zr[a], zt[rest])
                # The nearest other crop of j, also without the incident.
                sub = zt[rest]
                s = sub[jj] @ sub.T / sub.shape[1]
                s[np.arange(len(jj)), jj] = -np.inf
                near_r[a], flag_r[a] = b, b >= s.max(axis=1)
            self.near_r, self.flag_r = near_r, flag_r
        else:
            self.near_r, jr = nearest(zr, zt)
            self.flag_r = self.near_r >= best_tt[jr]
        self.inc_r, self.inc_g = inc_r, inc_g

    def stats(self, w_inc=None):
        """Measures with optional incident weights (a dict incident -> multiplicity)."""
        if w_inc is None:
            wr, wg = np.ones(len(self.near_r)), np.ones(len(self.near_g))
        else:
            wr = np.array([w_inc.get(i, 0) for i in self.inc_r], dtype=np.float64)
            wg = np.array([w_inc.get(i, 0) for i in self.inc_g], dtype=np.float64)
        if wr.sum() == 0 or wg.sum() == 0:
            return dict(excess=np.nan, effect=np.nan)
        fg, fr = np.average(self.flag_g, weights=wg), np.average(self.flag_r, weights=wr)
        return dict(flagged_generated=float(fg), flagged_real=float(fr), excess=float(fg - fr),
                    effect=weighted_effect(self.near_r.astype(np.float64), self.near_g.astype(np.float64), wr, wg),
                    above_099_generated=float(np.average(self.near_g > 0.99, weights=wg)),
                    above_099_real=float(np.average(self.near_r > 0.99, weights=wr)),
                    median_generated=float(np.median(np.repeat(self.near_g, wg.astype(int)))) if w_inc is not None else float(np.median(self.near_g)),
                    median_real=float(np.median(np.repeat(self.near_r, wr.astype(int)))) if w_inc is not None else float(np.median(self.near_r)))


def pooled(groups, w_inc=None):
    """Measures of several groups taken together (each crop keeps the neighbours of its own group)."""
    near_r, near_g, flag_r, flag_g, wr, wg = [], [], [], [], [], []
    for g in groups:
        near_r.append(g.near_r), near_g.append(g.near_g), flag_r.append(g.flag_r), flag_g.append(g.flag_g)
        if w_inc is None:
            wr.append(np.ones(len(g.near_r))), wg.append(np.ones(len(g.near_g)))
        else:
            wr.append(np.array([w_inc.get(i, 0) for i in g.inc_r], float))
            wg.append(np.array([w_inc.get(i, 0) for i in g.inc_g], float))
    near_r, near_g = np.concatenate(near_r).astype(float), np.concatenate(near_g).astype(float)
    flag_r, flag_g, wr, wg = map(np.concatenate, (flag_r, flag_g, wr, wg))
    if wr.sum() == 0 or wg.sum() == 0:
        return dict(excess=np.nan, effect=np.nan)
    fg, fr = np.average(flag_g, weights=wg), np.average(flag_r, weights=wr)
    return dict(flagged_generated=float(fg), flagged_real=float(fr), excess=float(fg - fr),
                effect=weighted_effect(near_r, near_g, wr, wg),
                above_099_generated=float(np.average(near_g > 0.99, weights=wg)),
                above_099_real=float(np.average(near_r > 0.99, weights=wr)))


def band(point, draws):
    """Percentile band of the bootstrap draws, or None when too few draws are finite."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if not np.isfinite(point) or len(d) < 0.8 * DRAWS:
        return None
    lo, hi = point + np.percentile(d - d.mean(), [2.5, 97.5])
    return [float(lo), float(hi)]


def verdict(b_excess, b_effect, n_inc):
    """Verdict on copying and effect size from the bootstrap bands and the number of incidents."""
    if n_inc < MIN_INCIDENTS:
        return "too_few_incidents", None, None
    a = "undecided" if b_excess is None else (
        "no_excess" if b_excess[1] <= MARGIN else ("excess" if b_excess[0] > MARGIN else "undecided"))
    b = "undecided" if b_effect is None else (
        "no_excess" if b_effect[0] >= -MARGIN else ("excess" if b_effect[1] < -MARGIN else "undecided"))
    v = "copying" if a == b == "excess" else ("no_evidence" if a == b == "no_excess" else "undecided")
    return v, a, b


def bootstrap(groups_fn, incidents, rng):
    """Draws of the incident weights (multinomial over the held-out incidents)."""
    out = []
    for _ in range(DRAWS):
        cnt = rng.multinomial(len(incidents), np.full(len(incidents), 1.0 / len(incidents)))
        out.append(groups_fn({i: c for i, c in zip(incidents, cnt) if c}))
    return out


def copy_tables(meta, x, ev, gen_x, gen_rows, gen_mode):
    """Group and class tables of the copying measures."""
    real_c = crops(x, ev, meta.part.to_numpy())
    zr_all, ok_r = standardize(real_c)
    gm = meta.loc[gen_rows].reset_index(drop=True)
    gen_c = crops(gen_x, ev[gen_rows], gm.part.to_numpy())
    zg_all, ok_g = standardize(gen_c)
    rng = np.random.default_rng(SEED)
    groups, rows = {}, []
    for (dom, cls), g in meta.groupby(["domain", "cls"]):
        sel_g = np.flatnonzero((gm.domain == dom).to_numpy() & (gm.cls == cls).to_numpy() & ok_g)
        tr = g.index[(g.split == "train").to_numpy() & ok_r[g.index]].to_numpy()
        ho = g.index[(g.split == "heldout").to_numpy() & ok_r[g.index]].to_numpy()
        mode = gen_mode[sel_g[0]] if len(sel_g) else "none"
        if len(sel_g) == 0 or len(tr) < 2:
            continue
        loo = mode == "train"
        ref = tr if loo else ho
        gc = GroupCopy(zr_all[tr], meta.incident.to_numpy()[tr], zr_all[ref], meta.incident.to_numpy()[ref],
                       zg_all[sel_g], gm.incident.to_numpy()[sel_g], leave_incident_out=loo)
        groups[dom, cls] = gc
        point = gc.stats()
        incs = np.unique(gc.inc_r)
        draws = bootstrap(gc.stats, incs, rng) if not loo and len(incs) >= 2 else []
        be = band(point["excess"], [d["excess"] for d in draws]) if draws else None
        bf = band(point["effect"], [d["effect"] for d in draws]) if draws else None
        v, va, vb = verdict(be, bf, len(incs) if not loo else 0)
        if loo:
            v = "numbers_only_no_heldout"
        rows.append(dict(domain=dom, cls=cls, reference="held-out incidents" if not loo else "training, incident left out",
                         train_crops=len(tr), reference_crops=len(ref), reference_incidents=len(incs),
                         generated_crops=len(sel_g), flat_generated=int((~ok_g[(gm.domain == dom).to_numpy() & (gm.cls == cls).to_numpy()]).sum()),
                         **point, band_excess=be, band_effect=bf, verdict_authenticity=va, verdict_effect=vb, verdict=v))
        print(f"{dom:22s} {cls:17s} excess {point['excess']:+.3f} effect {point['effect']:+.3f} "
              f"above .99 {point['above_099_generated']:.3f}/{point['above_099_real']:.3f} {v}", flush=True)
    group_tab = pd.DataFrame(rows)
    # Classes pooled over the domains with held-out incidents.
    crow = []
    for cls in sorted(set(meta.cls)):
        gs = [gc for (d, c), gc in groups.items() if c == cls and not (gen_mode[np.flatnonzero(
            (gm.domain == d).to_numpy() & (gm.cls == c).to_numpy())[0]] == "train")]
        if not gs:
            continue
        incs = np.unique(np.concatenate([g.inc_r for g in gs]))
        point = pooled(gs)
        draws = bootstrap(lambda w: pooled(gs, w), incs, rng)
        be, bf = band(point["excess"], [d["excess"] for d in draws]), band(point["effect"], [d["effect"] for d in draws])
        v, va, vb = verdict(be, bf, len(incs))
        crow.append(dict(cls=cls, domains=len(gs), reference_incidents=len(incs), **point, band_excess=be,
                         band_effect=bf, verdict_authenticity=va, verdict_effect=vb, verdict=v))
        print(f"class {cls:17s} excess {point['excess']:+.3f} {be} effect {point['effect']:+.3f} {bf} {v}", flush=True)
    return group_tab, pd.DataFrame(crow)


# ------------------------------------------------------------------------------------------------ fidelity

def features(c):
    """Features of crops (values in [0, 1] from the canvas normalization)."""
    d = np.diff(c, axis=1)
    cz = c - c.mean(axis=1, keepdims=True)
    sd = c.std(axis=1) + 1e-9
    ac1 = (cz[:, 1:] * cz[:, :-1]).mean(axis=1) / sd ** 2
    ac8 = (cz[:, 8:] * cz[:, :-8]).mean(axis=1) / sd ** 2
    kurt = (cz ** 4).mean(axis=1) / sd ** 4
    pre, post = c[:, :LEAD], c[:, LEAD:]
    coarse = c.reshape(len(c), 32, CROP // 32).mean(axis=2)
    return np.column_stack([c.mean(1), sd, d.std(1), np.abs(d).max(1), ac1, ac8, kurt,
                            post.mean(1) - pre.mean(1), post.std(1) / (pre.std(1) + 1e-3), coarse])


def classifier_auc(fa, fb, ga, gb, rng):
    """Grouped five-fold AUC of a gradient boosting classifier between two sets of feature rows."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    n = min(len(fa), len(fb))
    ia, ib = rng.choice(len(fa), n, replace=False), rng.choice(len(fb), n, replace=False)
    X = np.vstack([fa[ia], fb[ib]])
    y = np.r_[np.zeros(n), np.ones(n)]
    grp = np.r_[ga[ia], gb[ib]]
    k = min(5, len(np.unique(ga[ia])), len(np.unique(gb[ib])))
    if k < 2:
        return np.nan, n
    p = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=0).split(X, y, grp):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p)), n


def contrast(c, ev_first):
    """Median absolute deviation of the event from the context median, in units of the context spread."""
    out = np.full(len(c), np.nan)
    for i in range(len(c)):
        a = ev_first[i]
        if a < 16:
            continue
        ctx, evp = c[i, :a], c[i, a:]
        med = np.median(ctx)
        spread = np.median(np.abs(ctx - med)) + 1e-3
        out[i] = np.median(np.abs(evp - med)) / spread
    return out


def fidelity_tables(meta, x, ev, gen_x, gen_rows, gen_mode):
    """Shape fidelity tables of the generated crops against the real ones per class and part."""
    rng = np.random.default_rng(SEED)
    real_c = crops(x, ev, meta.part.to_numpy())
    gm = meta.loc[gen_rows].reset_index(drop=True)
    gen_c = crops(gen_x, ev[gen_rows], gm.part.to_numpy())
    fr, fg = features(real_c), features(gen_c)
    first_r = np.array([np.flatnonzero(e)[0] for e in ev])
    first_g = first_r[gen_rows]
    con_r, con_g = contrast(x, first_r), contrast(gen_x, first_g)
    rows = []
    held = (meta.split == "heldout").to_numpy()
    for cls in sorted(set(meta.cls)):
        h = np.flatnonzero(held & (meta.cls == cls).to_numpy())
        t = np.flatnonzero(~held & (meta.cls == cls).to_numpy())
        g = np.flatnonzero((gm.cls == cls).to_numpy() & (gen_mode == "heldout"))
        if len(h) < 20 or len(g) < 20:
            continue
        inc = meta.incident.to_numpy()
        auc_g, n_g = classifier_auc(fg[g], fr[h], np.array(["gen:" + s for s in gm.incident.to_numpy()[g]]), inc[h], rng)
        auc_t, n_t = classifier_auc(fr[t], fr[h], inc[t], inc[h], rng)
        cr = con_r[h][np.isfinite(con_r[h])]
        cg = con_g[g][np.isfinite(con_g[g])]
        rows.append(dict(cls=cls, heldout_crops=len(h), generated_crops=len(g), auc_generated_vs_heldout=auc_g,
                         auc_train_vs_heldout=auc_t, pairs_generated=n_g, pairs_train=n_t,
                         contrast_heldout_median=float(np.median(cr)) if len(cr) else np.nan,
                         contrast_generated_median=float(np.median(cg)) if len(cg) else np.nan))
        print(f"class {cls:17s} AUC generated vs held-out {auc_g:.3f}, training vs held-out {auc_t:.3f}; "
              f"contrast {rows[-1]['contrast_heldout_median']:.2f} real, {rows[-1]['contrast_generated_median']:.2f} generated",
              flush=True)
    return pd.DataFrame(rows)


def measure(tag):
    """Compute every evaluation table of one generated set and write them."""
    os.makedirs(RESULTS, exist_ok=True)
    meta, x, ev = load_real()
    z = np.load(os.path.join(GEN, f"{tag}.npz"))
    gen_x, gen_rows, gen_mode = z["canvases"].astype(np.float64), z["row"], z["mode"]
    group_tab, class_tab = copy_tables(meta, x, ev, gen_x, gen_rows, gen_mode)
    group_tab.to_csv(os.path.join(RESULTS, f"copying_groups_{tag}.csv"), index=False, lineterminator="\n")
    class_tab.to_csv(os.path.join(RESULTS, f"copying_classes_{tag}.csv"), index=False, lineterminator="\n")
    fid = fidelity_tables(meta, x, ev, gen_x, gen_rows, gen_mode)
    fid.to_csv(os.path.join(RESULTS, f"fidelity_classes_{tag}.csv"), index=False, lineterminator="\n")
    json.dump(dict(margin=MARGIN, draws=DRAWS, min_incidents=MIN_INCIDENTS, crop=CROP, lead=LEAD,
                   generated=int(len(gen_x))), open(os.path.join(RESULTS, f"settings_{tag}.json"), "w",
                                                     encoding="utf-8", newline="\n"), indent=1)


# ------------------------------------------------------------------------------------------------ selfcheck

def selfcheck():
    """
    Real data only, on the held-out split. Fresh draw: half of the held-out incidents play the generator, the other
    half the reference; the verdict must not be copying. Copies: noisy copies of training crops (correlation about
    .95) play the generator; the verdict must be copying.
    """
    meta, x, ev = load_real()
    rng = np.random.default_rng(0)
    real_c = crops(x, ev, meta.part.to_numpy())
    z, ok = standardize(real_c)
    inc = meta.incident.to_numpy()
    out = []
    for dom, cls in [("ESA mission 2", "Rare_Events"), ("ESA mission 1", "Anomalies"), ("Tennessee Eastman", "Erratic_Behavior"),
                     ("RflyMAD", "Drifting"), ("CATS", "Erratic_Behavior")]:
        g = meta[(meta.domain == dom) & (meta.cls == cls)]
        tr = g.index[(g.split == "train").to_numpy() & ok[g.index]].to_numpy()
        ho = g.index[(g.split == "heldout").to_numpy() & ok[g.index]].to_numpy()
        incs = rng.permutation(np.unique(inc[ho]))
        half = set(incs[:len(incs) // 2])
        a = ho[np.isin(inc[ho], list(half))]
        b = ho[~np.isin(inc[ho], list(half))]
        cases = [("fresh", GroupCopy(z[tr], inc[tr], z[b], inc[b], z[a], inc[a]))]
        src = rng.choice(tr, max(len(a), 50))
        for corr in (1.0, 0.99, 0.95):
            sigma = np.sqrt(1.0 / corr ** 2 - 1.0)
            noisy = real_c[src] + sigma * real_c[src].std(axis=1, keepdims=True) * rng.standard_normal((len(src), CROP))
            zc, _ = standardize(noisy)
            cases.append((f"copies_{corr:.2f}", GroupCopy(z[tr], inc[tr], z[b], inc[b], zc, inc[src])))
        for name, gc in cases:
            p = gc.stats()
            # Bootstrap over the reference incidents; generated crops of copies carry training incidents, so
            # their weight is one in every draw.
            rincs = np.unique(gc.inc_r)

            def fn(w, gc=gc, name=name):
                """Window weights of one evaluation variant."""
                if name.startswith("copies"):
                    w = dict(w, **{i: 1 for i in np.unique(gc.inc_g)})
                    return gc.stats(w)
                return gc.stats(w)

            draws = []
            for _ in range(200):
                cnt = rng.multinomial(len(rincs), np.full(len(rincs), 1.0 / len(rincs)))
                w = {i: c for i, c in zip(rincs, cnt) if c}
                if name == "fresh":
                    # The generated side is a real draw of incidents too.
                    gi = np.unique(gc.inc_g)
                    cg = rng.multinomial(len(gi), np.full(len(gi), 1.0 / len(gi)))
                    w.update({i: c for i, c in zip(gi, cg) if c})
                draws.append(fn(w))
            be = band(p["excess"], [d["excess"] for d in draws] * 2)
            bf = band(p["effect"], [d["effect"] for d in draws] * 2)
            v = verdict(be, bf, len(rincs))[0]
            out.append(dict(domain=dom, cls=cls, case=name, excess=p["excess"], effect=p["effect"],
                            above_099=p["above_099_generated"], median_nearest=p["median_generated"],
                            median_nearest_reference=p["median_real"], band_excess=be, band_effect=bf, verdict=v))
            print(f"{dom:20s} {cls:17s} {name:12s} median nearest {p['median_generated']:.3f} (reference "
                  f"{p['median_real']:.3f}) excess {p['excess']:+.3f} {be} effect {p['effect']:+.3f} {bf} -> {v}",
                  flush=True)
    t = pd.DataFrame(out)
    os.makedirs(RESULTS, exist_ok=True)
    t.to_csv(os.path.join(RESULTS, "selfcheck_copying.csv"), index=False, lineterminator="\n")
    # Fresh draws must never read as copying; exact copies must, wherever a verdict is possible. The noisy copies
    # show the smallest copy each group can detect and do not enter the pass condition.
    decidable = t.verdict != "too_few_incidents"
    bad = t[((t.case == "fresh") & (t.verdict == "copying")) | ((t.case == "copies_1.00") & decidable & (t.verdict != "copying"))]
    print("selfcheck passed" if bad.empty else f"selfcheck: {len(bad)} unexpected verdicts", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "measure", "selfcheck"])
    ap.add_argument("tag", nargs="?")
    a = ap.parse_args()
    if a.cmd == "generate":
        generate(a.tag)
    elif a.cmd == "measure":
        measure(a.tag)
    else:
        selfcheck()
