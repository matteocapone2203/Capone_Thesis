"""
Event layer of the long synthetic streams, fitted and checked on ESA Mission 1.

The labeled intervals of each Mission 1 channel (real_events.py, coordinate u
in window samples) form a marked point process: onsets, a category and a
duration. Three generators of this process are fitted on half of the channels
and used to draw, for every channel of the other half, a synthetic sequence
of intervals as long as that channel:

  pooled Poisson    one rate for all channels; category and duration drawn
                    from the pooled intervals of the fitting half
  channel Poisson   a channel of the fitting half is drawn; its rate, and its
                    own intervals for category and duration
  channel renewal   a channel of the fitting half is drawn; inter-arrival
                    times, categories and durations resampled from its own
                    sequence
  block renewal     as the channel renewal, with inter-arrival times and the
                    category and duration of the following interval resampled
                    together in circular blocks of BLOCK_EVENTS consecutive
                    intervals, which keeps the short bursts of the sequence

A fifth draw is a control rather than a generator: the real sequence of a
channel of the fitting half, circularly shifted by a random offset and tiled
to the required length (channel copy). Its distance from the held-out half is
the floor that any generator drawing one fitting channel per synthetic
channel can reach.

Real and synthetic sequences are cut with the dataset rule (windows of 10000
samples, stride 8000, on the window grid of the real channel) and labeled with
the original rule: any overlapping interval, priority Anomaly > Rare_Event >
Comm_Gap. The statistics of the resulting window sequences are compared with
those of the real held-out channels. The distance of each generator is divided
by the distance between the two real halves (fitting half against held-out
half), so that a ratio close to 1 means a difference within the variability
between real channels. Channel halves follow the split of tc_eval.py, six
seeds; the distances of each generator are averaged over N_DRAWS draws of
the held-out half.

Outputs (longrun/results):
  event_process_table.csv   statistic, generator, distances and ratio
  event_process_acf.npz     mean autocorrelation of the labeled-window
                            indicator, per seed, for the real halves and
                            each generator

Usage: python event_process.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "results")
META = os.path.join(os.path.dirname(HERE), "relabel", "Dataset_AI_relabel_M1", "metadata.csv")
WINDOW, STRIDE = 10000, 8000
CATS = ["Anomaly", "Rare_Event", "Comm_Gap"]
NOMINAL = len(CATS)
SEEDS = range(6)
N_DRAWS = 10
MAX_LAG = 50
BLOCK = 100
BLOCK_EVENTS = 5
MODELS = ["pooled Poisson", "channel Poisson", "channel renewal", "block renewal", "channel copy"]


def load():
    """Windows, events and channels of the real Mission 1 cache."""
    w = pd.read_csv(os.path.join(CACHE, "real_M1_windows.csv"))
    ev = pd.read_csv(os.path.join(CACHE, "real_M1_events.csv"))
    ch = pd.read_csv(os.path.join(CACHE, "real_M1_channels.csv")).set_index("channel")
    starts = {c: np.sort(d.start.values.astype(float)) for c, d in w.groupby("channel")}
    events = {}
    for c in ch.index:
        d = ev[ev.channel == c].sort_values("u0")
        events[c] = (d.cat.map(CATS.index).values.astype(int), d.u0.values, d.u1.values)
    return ch, starts, events


def merge(lo, hi):
    """Union of closed intervals, as sorted disjoint intervals."""
    if len(lo) == 0:
        return lo, hi
    o = np.argsort(lo)
    lo, hi = lo[o], hi[o]
    a, b = [lo[0]], [hi[0]]
    for x, y in zip(lo[1:], hi[1:]):
        if x <= b[-1]:
            b[-1] = max(b[-1], y)
        else:
            a.append(x)
            b.append(y)
    return np.array(a), np.array(b)


def window_view(starts, cat, u0, u1):
    """Label, coverage of the label category and number of intervals of each window."""
    ends = starts + WINDOW - 1
    hit = np.zeros((len(starts), len(CATS)), bool)
    cover = np.zeros((len(starts), len(CATS)))
    count = np.zeros(len(starts), int)
    for lo, hi in zip(u0, u1):
        count[np.searchsorted(ends, lo, "left"):np.searchsorted(starts, hi, "right")] += 1
    for k in range(len(CATS)):
        a, b = merge(u0[cat == k], u1[cat == k])
        for lo, hi in zip(a, b):
            i0, i1 = np.searchsorted(ends, lo, "left"), np.searchsorted(starts, hi, "right")
            hit[i0:i1, k] = True
            ov = np.minimum(hi, ends[i0:i1]) - np.maximum(lo, starts[i0:i1])
            cover[i0:i1, k] += np.clip(ov, 0, None) / (WINDOW - 1)
    label = np.where(hit.any(1), hit.argmax(1), NOMINAL)
    lab_cover = np.where(label < NOMINAL, cover[np.arange(len(starts)), np.minimum(label, NOMINAL - 1)], np.nan)
    return label, lab_cover, count


def runs_and_gaps(starts, lab):
    """Lengths of the runs of consecutive labeled windows and of the nominal stretches between them."""
    runs, gaps = [], []
    seg = np.split(np.arange(len(starts)), np.flatnonzero(np.diff(starts) != STRIDE) + 1)
    for s in seg:
        x = lab[s].astype(int)
        edges = np.flatnonzero(np.diff(np.r_[0, x, 0]))
        on, off = edges[::2], edges[1::2]
        runs += list(off - on)
        gaps += list(on[1:] - off[:-1])
    return runs, gaps


def acf(x, max_lag=MAX_LAG):
    """Autocorrelation of a count sequence up to the maximum lag."""
    x = x - x.mean()
    v = (x * x).sum()
    if v == 0 or len(x) <= max_lag:
        return None
    return np.array([(x[:-k] * x[k:]).sum() / v for k in range(1, max_lag + 1)])


def statistics(channels, starts, events):
    """Window-level and interval-level statistics of a set of channels."""
    st = {k: [] for k in ["labeled share", "coverage", "run length", "nominal gap",
                          "intervals per labeled window", "labeled per block", "inter-arrival"]}
    mix = np.zeros(len(CATS))
    curves = []
    for c in channels:
        cat, u0, u1 = events[c]
        label, cov, count = window_view(starts[c], cat, u0, u1)
        lab = label < NOMINAL
        st["labeled share"].append(lab.mean())
        st["coverage"] += list(cov[lab])
        r, g = runs_and_gaps(starts[c], lab)
        st["run length"] += r
        st["nominal gap"] += g
        st["intervals per labeled window"] += list(count[lab])
        nb = len(lab) // BLOCK
        st["labeled per block"] += list(lab[:nb * BLOCK].reshape(nb, BLOCK).sum(1))
        st["inter-arrival"] += list(np.log10(1 + np.diff(np.sort(u0))))
        mix += np.bincount(label[lab], minlength=len(CATS))
        a = acf(lab.astype(float))
        if a is not None:
            curves.append(a)
    st = {k: np.asarray(v, float) for k, v in st.items()}
    return st, mix / max(mix.sum(), 1), np.mean(curves, 0)


class Generators:
    """The three generators, fitted on the channels of the fitting half."""

    def __init__(self, train, ch, events):
        """Store the training channels, their events and lengths for the event models."""
        self.train = list(train)
        self.events = events
        self.length = {c: float(ch.loc[c, "n_samples"]) for c in ch.index}
        n = sum(len(events[c][0]) for c in self.train)
        self.rate = n / sum(self.length[c] for c in self.train)
        self.marks = self._marks(self.train)

    def _marks(self, chans):
        """Categories and durations of the events of the given channels."""
        cat = np.concatenate([self.events[c][0] for c in chans])
        dur = np.concatenate([self.events[c][2] - self.events[c][1] for c in chans])
        return cat, dur

    @staticmethod
    def _place(rng, onsets, marks, length):
        """Place marks on the given onsets inside the channel length."""
        cat, dur = marks
        if len(onsets) == 0 or len(cat) == 0:
            return np.zeros(0, int), np.zeros(0), np.zeros(0)
        j = rng.integers(len(cat), size=len(onsets))
        return cat[j], onsets, np.minimum(onsets + dur[j], length - 1)

    def draw(self, model, rng, length):
        """Draw the events of one channel with the selected event model."""
        if model == "pooled Poisson":
            on = np.sort(rng.uniform(0, length, rng.poisson(self.rate * length)))
            return self._place(rng, on, self.marks, length)
        c = self.train[rng.integers(len(self.train))]
        cat, u0, u1 = self.events[c]
        marks = (cat, u1 - u0)
        if model == "channel copy":
            period = self.length[c]
            on0 = (u0 + rng.uniform(0, period)) % period
            k = np.arange(int(np.ceil(length / period)))
            on = (on0[None, :] + period * k[:, None]).ravel()
            j = np.tile(np.arange(len(cat)), len(k))
            o = np.argsort(on[on < length], kind="stable")
            on, j = on[on < length][o], j[on < length][o]
            return cat[j], on, np.minimum(on + (u1 - u0)[j], length - 1)
        gaps = np.diff(np.sort(u0))
        if model == "channel Poisson" or len(gaps) < 2:
            rate = len(cat) / self.length[c]
            on = np.sort(rng.uniform(0, length, rng.poisson(rate * length)))
            return self._place(rng, on, marks, length)
        if model == "block renewal":
            o = np.argsort(u0, kind="stable")
            g, mc, md = gaps, cat[o][1:], (u1 - u0)[o][1:]
            j0 = o[rng.integers(len(cat))]
            on, jj = [rng.uniform() * g[rng.integers(len(g))]], []
            while on[-1] < length:
                for i in (rng.integers(len(g)) + np.arange(BLOCK_EVENTS)) % len(g):
                    on.append(on[-1] + g[i])
                    jj.append(i)
            jj = np.array(jj, int)
            on = np.array(on)
            ci = np.r_[cat[j0], mc[jj]]
            di = np.r_[(u1 - u0)[j0], md[jj]]
            keep = on < length
            on, ci, di = on[keep], ci[keep], di[keep]
            return ci, on, np.minimum(on + di, length - 1)
        on = [rng.uniform() * gaps[rng.integers(len(gaps))]]
        while on[-1] < length:
            on.append(on[-1] + gaps[rng.integers(len(gaps))])
        return self._place(rng, np.array(on[:-1]), marks, length)


def distances(a, b, which):
    """Distances between two sets of statistics: Wasserstein-1 and Kolmogorov-Smirnov."""
    sa, ma, ca = a
    sb, mb, cb = b
    out = {}
    for k in sa:
        x, y = sa[k], sb[k]
        if which == "W1":
            out[k] = wasserstein_distance(x, y) if len(x) and len(y) else np.nan
        else:
            out[k] = ks_2samp(x, y).statistic if len(x) and len(y) else np.nan
    out["category mix"] = 0.5 * np.abs(ma - mb).sum()
    out["autocorrelation"] = np.abs(ca - cb).mean()
    return out


def check_labels(starts, events):
    """Agreement of the recomputed original labels with the relabeled metadata."""
    m = pd.read_csv(META, usecols=["Channel", "StartSample", "LabelOriginal"])
    names = {"Anomaly": 0, "Rare_Event": 1, "Rare Event": 1, "Comm_Gap": 2,
             "Communication Gap": 2, "Communication_Gap": 2, "Nominal": NOMINAL}
    agree = total = 0
    for c, d in m.groupby("Channel"):
        d = d.sort_values("StartSample")
        label, _, _ = window_view(starts[c], *events[c])
        ref = d.LabelOriginal.map(names).values
        agree += int((label == ref).sum())
        total += len(ref)
    return agree, total


def main():
    """Fit and check the event models on Mission 1 and write the tables."""
    os.makedirs(OUT, exist_ok=True)
    ch, starts, events = load()
    agree, total = check_labels(starts, events)
    print(f"recomputed original labels: {agree}/{total} windows agree with the metadata", flush=True)
    names = np.unique(ch.index.values)
    rows, acf_store = [], {"lag": np.arange(1, MAX_LAG + 1)}
    for s in SEEDS:
        rs = np.random.default_rng(s)
        half = set(rs.choice(names, len(names) // 2, replace=False))
        ref = [c for c in names if c in half]
        fit = [c for c in names if c not in half]
        real_ref = statistics(ref, starts, events)
        real_fit = statistics(fit, starts, events)
        acf_store[f"real_ref_{s}"] = real_ref[2]
        acf_store[f"real_fit_{s}"] = real_fit[2]
        gen = Generators(fit, ch, events)
        base = {w: distances(real_fit, real_ref, w) for w in ("W1", "KS")}
        for k in base["W1"]:
            rows.append(dict(seed=s, generator="real (other half)", statistic=k,
                             W1=base["W1"][k], KS=base["KS"].get(k, np.nan)))
        for mi, model in enumerate(MODELS):
            rng = np.random.default_rng(1000 * s + mi)
            d, curves = [], []
            for _ in range(N_DRAWS):
                syn = {c: gen.draw(model, rng, starts[c][-1] + WINDOW) for c in ref}
                syn_stats = statistics(ref, starts, syn)
                curves.append(syn_stats[2])
                d.append({w: distances(syn_stats, real_ref, w) for w in ("W1", "KS")})
            acf_store[f"{model}_{s}"] = np.mean(curves, 0)
            for k in d[0]["W1"]:
                rows.append(dict(seed=s, generator=model, statistic=k,
                                 W1=np.mean([x["W1"][k] for x in d]), KS=np.mean([x["KS"][k] for x in d])))
        print(f"seed {s} done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "event_process_seeds.csv"), index=False)
    m = r.groupby(["statistic", "generator"])[["W1", "KS"]].mean().reset_index()
    b = m[m.generator == "real (other half)"].set_index("statistic")
    m["ratio W1"] = m.W1 / m.statistic.map(b.W1)
    m["ratio KS"] = m.KS / m.statistic.map(b.KS)
    m.to_csv(os.path.join(OUT, "event_process_table.csv"), index=False)
    np.savez(os.path.join(OUT, "event_process_acf.npz"), **acf_store)
    pd.set_option("display.width", 200)
    print(m.pivot(index="statistic", columns="generator", values="ratio W1").round(2), flush=True)
    print(m.pivot(index="statistic", columns="generator", values="ratio KS").round(2), flush=True)


if __name__ == "__main__":
    main()
