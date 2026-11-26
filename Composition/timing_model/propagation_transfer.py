"""Transfer of multichannel propagation order to channels never seen in training.

Question: can the order in which the channels of one incident start ("who follows whom") and the
relative position of each channel within the incident ("after how long", as a share of the incident
spread) be predicted for channels of a system that is absent from training, using only properties
of the channels computed on their fault-free data?

1. Channel descriptors from nominal data, per dataset:
   - ESA missions 1 to 3: the first NOM_DAYS days of each channel, labeled intervals of the mission
     (any channel, one hour margin) removed, native sampling;
   - CATS: the first CATS_NOMINAL samples, before the first event;
   - ALFA: flights without failure, and the part before the onset of the failure flights;
   - RflyMAD: the fault-free flights on the 10 Hz grid.
   Per channel: lag-1 autocorrelation of the values and of the increments, roughness, share of
   zero increments, discreteness, kurtosis of the increments, skewness, share of jumps, share of
   slow variance, sampling step. Descriptors are standardized within each dataset, so that only the
   position of a channel relative to the other channels of the same system is used.
   Per channel pair: lead-lag of the increments on a common grid (positive when the increments of
   the first channel anticipate those of the second) and the peak absolute cross-correlation.
2. Pairwise ranking model: P(i starts before j) = sigmoid(s(f_i) - s(f_j) + w * leadlag_ij
   + v * leadlag_ij * |r_ij|), with s linear (logistic) or a small network; antisymmetric by
   construction. Incidents and datasets carry equal weight in training.
3. Tests:
   - leave one dataset out (ESA mission 1, 2, 3, CATS, ALFA, RflyMAD): train on the others, test on
     every incident of the held-out dataset; for CATS, ALFA and RflyMAD also on the fault-free control
     intervals, where the same onset detector produces only false onsets: an order that is predicted
     equally well on control intervals comes from the detector, not from the fault;
   - within each dataset, last 30% of the incidents (time order for ESA and CATS, fixed random split
     for ALFA and RflyMAD): the same held-out model, a model trained on the first 70% of the same
     dataset, and the per-pair order frequency of the first 70% (channels seen in training).
   Metrics, each incident with equal weight: pairwise order accuracy on pairs with distinct onsets
   (chance 0.5), first channel found (score maximum among the earliest channels, against the share
   expected by chance), Kendall tau between score and onset, and mean absolute error of the relative
   position (lag / incident spread) from a ridge regression on the centered descriptors, against a
   constant equal to the training mean.

Usage: python -I propagation_transfer.py   (ALFA and RflyMAD are read from Datasets_Esterni)
Outputs: propagation_transfer/ (channel_features.csv, pair_features.csv, transfer_results.csv,
         within_dataset_results.csv, run_log.txt) and figures/fig_propagation_transfer.png
"""
import glob
import io
import os
import sys
import time
import warnings
import zipfile
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.normpath(os.path.join(HERE, "..", "new_datasets_analysis"))
for p in (HERE, NEW):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.io as sio  # noqa: E402
from scipy import stats  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = os.path.join(HERE, "propagation_transfer")
FIG = os.path.join(HERE, "figures")
TABLE = os.path.join(HERE, "propagation_v2", "propagation_channels.csv")
DATASETS = os.environ.get("TESI_DATASET_ROOT", r"C:\Users\USER\Documents\MATLAB\THESIS\Datasets")
NOM_DAYS = 60
ESA_GRID_S = 60
ESA_HOLD_BINS = 1440
ESA_MAX_LAG = 30
CSV_ROWS = 800_000
CATS_NOMINAL = 1_000_000
CATS_MAX_LAG = 300
ALFA_MAX_LAG = 100
RFLY_MAX_LAG = 50
EXCL_MARGIN_S = 3600
WORKERS = 2
SEEDS = (0, 1, 2)
EPOCHS = 400
HIDDEN = 16
WD = 1e-3
TRAIN_SHARE = 0.7
ORDER = ["ESA mission 1", "ESA mission 2", "ESA mission 3", "CATS", "ALFA", "RflyMAD"]
FEATS = ["acf1 values", "acf1 increments", "roughness", "zero increments", "discreteness",
         "kurtosis increments", "abs skewness", "jump share", "slow share", "log step"]
LOG = []


def log(*a):
    """Print a line and keep it for the log file."""
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ---------------------------------------------------------------- descriptors
def descriptors(x, piece, step):
    """Per-channel descriptors of one nominal series; piece labels contiguous stretches."""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    x, piece = x[ok], np.asarray(piece)[ok]
    out = dict.fromkeys(FEATS, np.nan)
    out["log step"] = np.log10(step)
    if len(x) < 50 or np.std(x) == 0:
        out["zero increments"] = 1.0
        out["discreteness"] = 0.0
        return out
    same = piece[1:] == piece[:-1]
    d = np.diff(x)[same]
    a, b = x[:-1][same], x[1:][same]
    sx, sd = np.std(x), np.std(d)
    out["acf1 values"] = np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan
    if len(d) > 3 and sd > 0:
        dd = np.diff(np.diff(x))
        same2 = same[1:] & same[:-1]
        u, v = np.diff(x)[:-1][same2], np.diff(x)[1:][same2]
        out["acf1 increments"] = np.corrcoef(u, v)[0, 1] if np.std(u) > 0 and np.std(v) > 0 else np.nan
        del dd
        mad = 1.4826 * np.median(np.abs(d - np.median(d)))
        out["jump share"] = float(np.mean(np.abs(d - np.median(d)) > 5 * mad)) if mad > 0 else float(np.mean(d != 0))
        out["kurtosis increments"] = np.log1p(max(float(stats.kurtosis(d)), 0.0))
    out["roughness"] = np.log10(sd / sx + 1e-9)
    out["zero increments"] = float(np.mean(d == 0)) if len(d) else 1.0
    out["discreteness"] = np.log10(len(np.unique(x))) / np.log10(len(x))
    out["abs skewness"] = abs(float(stats.skew(x)))
    k = 10
    m = len(x) // k
    if m > 5:
        bm = x[:m * k].reshape(m, k).mean(axis=1)
        out["slow share"] = np.log10(np.var(bm) / np.var(x) + 1e-9)
    return out


def lead_lag(G, max_lag):
    """Lead-lag and peak |cross-correlation| of the increments of every channel pair of a grid
    (channels x samples, NaN allowed). Positive lead-lag: channel i anticipates channel j."""
    D = np.diff(G, axis=1)
    D = np.where(np.isfinite(D), D, 0.0)
    sd = D.std(axis=1)
    D = (D - D.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1.0)[:, None]
    n = D.shape[1]
    nf = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(D, n=nf, axis=1)
    k = D.shape[0]
    LL = np.zeros((k, k))
    R = np.zeros((k, k))
    for i in range(k):
        if sd[i] == 0:
            continue
        C = np.fft.irfft(np.conj(F[i])[None, :] * F, n=nf, axis=1) / n
        pos = C[:, 1:max_lag + 1]
        neg = C[:, nf - max_lag:]
        zero = C[:, :1]
        p2, n2 = (pos ** 2).sum(axis=1), (neg ** 2).sum(axis=1)
        LL[i] = (p2 - n2) / (p2 + n2 + 1e-12)
        R[i] = np.max(np.abs(np.concatenate([neg, zero, pos], axis=1)), axis=1)
    LL[sd == 0] = 0.0
    LL[:, sd == 0] = 0.0
    R[:, sd == 0] = 0.0
    np.fill_diagonal(LL, 0.0)
    return LL, R


# ---------------------------------------------------------------- ESA
def esa_excluded(m):
    """Excluded intervals of one ESA mission in seconds."""
    lab = pd.read_csv(os.path.join(DATASETS, f"ESA-Mission{m}", "labels.csv"))
    s = to_seconds(pd.to_datetime(lab["StartTime"], utc=True, format="ISO8601"))
    e = to_seconds(pd.to_datetime(lab["EndTime"], utc=True, format="ISO8601"))
    o = np.argsort(s)
    return s[o] - EXCL_MARGIN_S, e[o] + EXCL_MARGIN_S


def to_seconds(idx):
    """Seconds from the epoch (UTC) of a datetime index or series, timezone-aware or naive."""
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.as_unit("ns").asi8 / 1e9


def as_numbers(s):
    """Numeric values of a channel; categorical codes such as 'value_3' become their integer code."""
    x = pd.to_numeric(s, errors="coerce")
    if s.dtype == object and x.notna().mean() < 0.5:
        x = s.astype(str).str.extract(r"(-?\d+(?:\.\d+)?)$")[0].astype(float)
    return x.to_numpy(dtype=float)


def esa_read(job):
    """Nominal stretch of one ESA channel: times (s), values, descriptors and the held grid."""
    m, ch, t_lo, ex_s, ex_e = job
    base = os.path.join(DATASETS, f"ESA-Mission{m}", "channels")
    if m == 1:
        df = pd.read_csv(os.path.join(base, ch + ".csv"), nrows=CSV_ROWS)
        t = to_seconds(pd.to_datetime(df.iloc[:, 0], format="ISO8601"))
        x = as_numbers(df.iloc[:, 1])
    else:
        with zipfile.ZipFile(os.path.join(base, ch + ".zip")) as z:
            with z.open(z.namelist()[0]) as f:
                df = pd.read_pickle(io.BytesIO(f.read()))
        t = to_seconds(df.index)
        keep = t < t_lo + NOM_DAYS * 86400
        x = as_numbers(df.iloc[np.flatnonzero(keep), -1])
        t = t[keep]
    del df
    keep = (t >= t_lo) & (t < t_lo + NOM_DAYS * 86400) & np.isfinite(x)
    # Samples inside a labeled interval of the mission are removed.
    j = np.searchsorted(ex_s, t, side="right") - 1
    inside = (j >= 0) & (t <= np.maximum.accumulate(ex_e)[np.maximum(j, 0)])
    keep &= ~inside
    t, x = t[keep], x[keep]
    if len(t) < 50:
        return ch, descriptors(np.array([]), np.array([]), 1.0), None
    dt = np.diff(t)
    step = float(np.median(dt)) if len(dt) else 1.0
    piece = np.concatenate([[0], np.cumsum(dt > 20 * step)])
    f = descriptors(x, piece, step)
    nb = int(NOM_DAYS * 86400 // ESA_GRID_S)
    b = ((t - t_lo) // ESA_GRID_S).astype(int)
    s = pd.Series(x).groupby(b).mean()
    g = np.full(nb, np.nan)
    g[s.index.to_numpy()] = s.to_numpy()
    g = pd.Series(g).ffill(limit=ESA_HOLD_BINS).to_numpy()
    return ch, f, g.astype(np.float32)


def esa(U, m):
    """Channel descriptors of one ESA mission."""
    chans = sorted(U.loc[U["Dataset"] == f"ESA mission {m}", "Channel"].unique(), key=lambda c: int(c.split("_")[1]))
    ex_s, ex_e = esa_excluded(m)
    # Start of the nominal stretch: mission start (first sample of the first channel file).
    base = os.path.join(DATASETS, f"ESA-Mission{m}", "channels")
    if m == 1:
        t0 = to_seconds(pd.to_datetime(pd.read_csv(os.path.join(base, chans[0] + ".csv"), nrows=1).iloc[:, 0],
                                       format="ISO8601"))[0]
    else:
        with zipfile.ZipFile(os.path.join(base, chans[0] + ".zip")) as z:
            with z.open(z.namelist()[0]) as f:
                t0 = to_seconds(pd.read_pickle(io.BytesIO(f.read())).index[:1])[0]
    jobs = [(m, c, t0, ex_s, ex_e) for c in chans]
    with Pool(WORKERS) as pool:
        res = pool.map(esa_read, jobs, chunksize=1)
    feats = {c: f for c, f, _ in res}
    G = np.vstack([g if g is not None else np.full(int(NOM_DAYS * 86400 // ESA_GRID_S), np.nan, dtype=np.float32)
                   for _, _, g in res])
    LL, R = lead_lag(G.astype(float), ESA_MAX_LAG)
    return chans, feats, LL, R


# ---------------------------------------------------------------- CATS, ALFA, RflyMAD
def grid_descriptors(X, chans, step):
    """Descriptors of every channel of a grid."""
    return {c: descriptors(X[i], np.zeros(X.shape[1], dtype=int), step) for i, c in enumerate(chans)}


def cats():
    """Channel descriptors and incidents of CATS."""
    import cross_channel_new as cc
    m = sio.loadmat(os.path.join(cc.CACHE, "cats_data.mat"))
    names = [str(n[0]) if not isinstance(n, str) else n for n in m["numeric_names"].ravel()]
    X = pd.DataFrame(m["X"], columns=names)[cc.TELEMETRY].to_numpy(dtype=float).T
    del m
    first = int(pd.read_csv(os.path.join(cc.CACHE, "cats_events.csv"))["Start"].min())
    X = X[:, :min(CATS_NOMINAL, first)]
    f = grid_descriptors(X, cc.TELEMETRY, 1.0)
    LL, R = lead_lag(X, CATS_MAX_LAG)
    return list(cc.TELEMETRY), f, LL, R


def merge_flights(parts, chans):
    """Median descriptors over flights and length-weighted pair measures."""
    feats = {}
    for c in chans:
        rows = [p[0][c] for p in parts if c in p[0]]
        feats[c] = {k: float(np.nanmedian([r[k] for r in rows])) if rows else np.nan for k in FEATS}
    k = len(chans)
    LL, R, W = np.zeros((k, k)), np.zeros((k, k)), np.zeros((k, k))
    for f, ll, r, w, idx in parts:
        ix = np.ix_(idx, idx)
        LL[ix] += w * ll
        R[ix] += w * r
        W[ix] += w
    return feats, LL / np.maximum(W, 1e-12), R / np.maximum(W, 1e-12)


def alfa():
    """Channel descriptors and incidents of ALFA."""
    from alfa_classify import CHANNELS, ROOT
    import cross_channel_new as cc
    from new_common import contiguous
    fl = pd.read_csv(os.path.join(cc.TABLES, "alfa_flights.csv"))
    labels = [c[2] for c in CHANNELS]
    parts = []
    for _, f in fl.iterrows():
        if f["Failure"] == "no ground truth":
            continue
        topics = {}
        for name, col, label in CHANNELS:
            g = glob.glob(os.path.join(ROOT, f["Flight"], f"*mavros-{name}.csv"))[0]
            topics.setdefault(name, pd.read_csv(g))
        t = topics["nav_info-roll"]["%time"].to_numpy(dtype=float)
        X = []
        for name, col, label in CHANNELS:
            d = topics[name]
            tt = d["%time"].to_numpy(dtype=float)
            idx = np.clip(np.searchsorted(tt, t, side="right") - 1, 0, len(d) - 1)
            X.append(contiguous(d[col].to_numpy())[0][idx])
        X = np.vstack(X)
        n = X.shape[1] if np.isnan(f["Onset_s"]) else int(np.searchsorted(t, t[0] + f["Onset_s"] * 1e9))
        if n < 4 * ALFA_MAX_LAG:
            continue
        X = X[:, :n]
        step = float(np.median(np.diff(t))) / 1e9
        ll, r = lead_lag(X, ALFA_MAX_LAG)
        parts.append((grid_descriptors(X, labels, step), ll, r, float(n), np.arange(len(labels))))
    feats, LL, R = merge_flights(parts, labels)
    log(f"  ALFA nominal flights or flight parts: {len(parts)}")
    return labels, feats, LL, R


def rfly_flight(job):
    """Channel signals of one RflyMAD flight on a common grid."""
    from rfly_classify import CHANNELS, ROOT, read_topic
    zname, prefix, t_start, t_end = job
    step_us = 100_000
    with zipfile.ZipFile(os.path.join(ROOT, zname)) as z:
        topics = {}
        for topic, col, _, _ in CHANNELS:
            topics.setdefault(topic, []).append(col)
        data = {tp: read_topic(z, prefix, tp, cols) for tp, cols in topics.items()}
    n = int((t_end - t_start) // step_us) + 1
    X = np.full((len(CHANNELS), n), np.nan)
    for i, (topic, col, _, _) in enumerate(CHANNELS):
        d = data[topic]
        if d is None:
            continue
        b = ((d["timestamp"].to_numpy(dtype=float) - t_start) // step_us).astype(int)
        v = d[col].to_numpy(dtype=float)
        ok = (b >= 0) & (b < n) & np.isfinite(v)
        if ok.sum() < 2:
            continue
        s = pd.Series(v[ok]).groupby(b[ok]).mean()
        X[i, s.index.to_numpy()] = s.to_numpy()
        X[i] = pd.Series(X[i]).ffill().bfill().to_numpy()
    keep = ~np.isnan(X).all(axis=1)
    names = [c[2] for c in CHANNELS]
    idx = np.flatnonzero(keep)
    Xk = X[keep]
    if Xk.shape[1] < 4 * RFLY_MAX_LAG or len(idx) < 2:
        return None
    ll, r = lead_lag(Xk, RFLY_MAX_LAG)
    return grid_descriptors(Xk, [names[i] for i in idx], 0.1), ll, r, float(Xk.shape[1]), idx


def rfly():
    """Channel descriptors and incidents of RflyMAD."""
    from rfly_classify import CHANNELS
    import cross_channel_new as cc
    idx = pd.read_csv(os.path.join(cc.CACHE, "rfly_index.csv"), dtype={"InjectIDs": str})
    free = idx[idx["Group"] == "no fault"]
    jobs = [(r.Zip, r.LogPrefix, r.LogStart_us, r.LogEnd_us) for r in free.itertuples()]
    with Pool(WORKERS) as pool:
        parts = [p for p in pool.map(rfly_flight, jobs, chunksize=2) if p is not None]
    names = [c[2] for c in CHANNELS]
    feats, LL, R = merge_flights(parts, names)
    log(f"  RflyMAD fault-free flights used: {len(parts)} of {len(jobs)}")
    return names, feats, LL, R


# ---------------------------------------------------------------- incidents and pairs
def incidents(U, feats, pairs):
    """Per dataset and kind, list of incidents (channel indices, lags, tolerance)."""
    out = {}
    for (ds, kind), g in U.groupby(["Dataset", "Kind"]):
        if ds not in feats:
            continue
        cidx = {c: i for i, c in enumerate(feats[ds][0])}
        items = []
        for inc, h in g.groupby("Incident"):
            h = h.dropna(subset=["Lag from first channel (s)"])
            h = h[h["Channel"].isin(cidx)]
            h = h.sort_values("Lag from first channel (s)").drop_duplicates("Channel")
            if len(h) < 2:
                continue
            lag = h["Lag from first channel (s)"].to_numpy(dtype=float)
            lag = lag - lag.min()
            tol = float(h["Tolerance (s)"].iloc[0])
            if lag.max() <= tol:
                continue
            on = pd.to_numeric(h["Onset (s)"], errors="coerce").min()
            items.append({"id": str(inc), "ch": np.array([cidx[c] for c in h["Channel"]]), "lag": lag,
                          "tol": tol, "onset": float(on) if np.isfinite(on) else np.nan})
        out[(ds, kind)] = items
    return out


def pair_arrays(items, F, LL, R):
    """Strict pairs (i starts before j) of every incident, oriented both ways, with incident weights."""
    Fi, Fj, ll, lr, y, w, inc = [], [], [], [], [], [], []
    for k, it in enumerate(items):
        c, lag, tol = it["ch"], it["lag"], it["tol"]
        a, b = np.triu_indices(len(c), 1)
        d = lag[a] - lag[b]
        s = np.abs(d) > tol
        a, b, d = a[s], b[s], d[s]
        if len(a) == 0:
            continue
        first = np.where(d < 0, a, b)
        second = np.where(d < 0, b, a)
        for p, q, lab in ((first, second, 1.0), (second, first, 0.0)):
            Fi.append(F[c[p]]); Fj.append(F[c[q]])
            ll.append(LL[c[p], c[q]]); lr.append(LL[c[p], c[q]] * R[c[p], c[q]])
            y.append(np.full(len(p), lab)); w.append(np.full(len(p), 0.5 / len(p))); inc.append(np.full(len(p), k))
    if not y:
        return None
    return dict(Fi=np.vstack(Fi), Fj=np.vstack(Fj), ll=np.concatenate(ll), lr=np.concatenate(lr),
                y=np.concatenate(y), w=np.concatenate(w), inc=np.concatenate(inc))


# ---------------------------------------------------------------- model
def fit(train_sets, hidden, seed):
    """Train the order model on the given training sets."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    P = {k: np.concatenate([s[k] for s in train_sets]) for k in ("Fi", "Fj", "ll", "lr", "y")}
    # Each dataset contributes total weight 1.
    P["w"] = np.concatenate([s["w"] / s["w"].sum() for s in train_sets])
    T = {k: torch.tensor(v, dtype=torch.float32) for k, v in P.items()}
    nf = T["Fi"].shape[1]
    if hidden:
        net = torch.nn.Sequential(torch.nn.Linear(nf, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1))
    else:
        net = torch.nn.Linear(nf, 1, bias=False)
    wpair = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.Adam(list(net.parameters()) + [wpair], lr=1e-2, weight_decay=WD)
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(EPOCHS):
        opt.zero_grad()
        z = net(T["Fi"])[:, 0] - net(T["Fj"])[:, 0] + wpair[0] * T["ll"] + wpair[1] * T["lr"]
        loss = (lossf(z, T["y"]) * T["w"]).sum() / T["w"].sum()
        loss.backward()
        opt.step()
    net.eval()

    def score(F):
        """Network output for a feature matrix."""
        with torch.no_grad():
            return net(torch.tensor(F, dtype=torch.float32))[:, 0].numpy().astype(float)
    return score, wpair.detach().numpy().astype(float)


def pair_logit_matrix(score_vals, wp, LL, R, c):
    """Pairwise order logits between the channels of one incident."""
    s = score_vals[c]
    return s[:, None] - s[None, :] + wp[0] * LL[np.ix_(c, c)] + wp[1] * LL[np.ix_(c, c)] * R[np.ix_(c, c)]


def evaluate(items, logit_fn):
    """Metrics with every incident of equal weight. logit_fn(item) -> matrix of logit P(i before j)."""
    acc, hit, chance, tau = [], [], [], []
    for it in items:
        c, lag, tol = it["ch"], it["lag"], it["tol"]
        Z = logit_fn(it)
        a, b = np.triu_indices(len(c), 1)
        d = lag[a] - lag[b]
        s = np.abs(d) > tol
        if not s.any():
            continue
        za = Z[a[s], b[s]]
        before = d[s] < 0
        correct = np.where(za == 0, 0.5, ((za > 0) == before).astype(float))
        acc.append(float(correct.mean()))
        borda = np.where(np.eye(len(c), dtype=bool), 0.0, Z).sum(axis=1)
        earliest = lag <= lag.min() + tol
        top = np.flatnonzero(borda == borda.max())
        hit.append(float(np.mean(earliest[top])))
        chance.append(float(earliest.mean()))
        if len(c) >= 3 and np.ptp(borda) > 0:
            tau.append(float(stats.kendalltau(-borda, lag).statistic))
    return {"incidents": len(acc), "pair accuracy": np.mean(acc) if acc else np.nan,
            "first channel found": np.mean(hit) if hit else np.nan,
            "first channel by chance": np.mean(chance) if chance else np.nan,
            "Kendall tau": np.nanmean(tau) if tau else np.nan}


def position_rows(items, F):
    """Feature rows and delays of the touched channels for the position model."""
    X, y = [], []
    for it in items:
        c, lag = it["ch"], it["lag"]
        f = F[c]
        X.append(f - f.mean(axis=0, keepdims=True))
        y.append(lag / lag.max())
    return X, y


def position_mae(train_items_list, test_items, Ftrain_list, Ftest):
    """Ridge regression of the relative position on centered descriptors; incident-weighted MAE."""
    from sklearn.linear_model import Ridge
    Xs, ys, ws = [], [], []
    for items, F in zip(train_items_list, Ftrain_list):
        X, y = position_rows(items, F)
        if not X:
            continue
        n = sum(len(v) for v in y)
        for a, b in zip(X, y):
            Xs.append(a); ys.append(b); ws.append(np.full(len(b), 1.0 / (len(b) * len(X))))
    Xs, ys, ws = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
    model = Ridge(alpha=1.0).fit(Xs, ys, sample_weight=ws)
    const = float(np.average(ys, weights=ws))
    Xt, yt = position_rows(test_items, Ftest)
    m_mod = np.mean([np.mean(np.abs(np.clip(model.predict(a), 0, 1) - b)) for a, b in zip(Xt, yt)])
    m_con = np.mean([np.mean(np.abs(const - b)) for b in yt])
    return float(m_mod), float(m_con)


def freq_logits(train_items, n_ch):
    """Per-pair order frequency of the training incidents (channels seen), Laplace smoothed."""
    B = np.zeros((n_ch, n_ch))
    for it in train_items:
        c, lag, tol = it["ch"], it["lag"], it["tol"]
        d = lag[:, None] - lag[None, :]
        B[np.ix_(c, c)] += (d < -tol)
    return np.log((B + 1.0) / (B.T + 1.0))


def split(items, ds):
    """First 70% / last 30% in time (ESA, CATS) or by a fixed random order (ALFA, RflyMAD)."""
    if ds.startswith("ESA") or ds == "CATS":
        key = np.array([it["onset"] if ds.startswith("ESA") else float(it["id"]) for it in items])
        o = np.argsort(key, kind="stable")
    else:
        o = np.random.default_rng(20261110).permutation(len(items))
    n = int(round(TRAIN_SHARE * len(items)))
    return [items[i] for i in o[:n]], [items[i] for i in o[n:]]


# ---------------------------------------------------------------- main
def standardize(feats, chans):
    """Standardized channel descriptors."""
    F = pd.DataFrame([feats[c] for c in chans], index=chans)[FEATS].astype(float)
    mu, sd = F.mean(), F.std(ddof=0).replace(0, 1.0).fillna(1.0)
    Z = ((F - mu) / sd).fillna(0.0)
    return Z.to_numpy(), F


def main():
    """Train on the seen channels and test the order on channels never seen."""
    os.makedirs(OUT, exist_ok=True)
    t_start = time.time()
    U = pd.read_csv(TABLE)
    U["Incident"] = U["Incident"].astype(str)
    raw = {}
    for m in (1, 2, 3):
        raw[f"ESA mission {m}"] = esa(U, m)
        log(f"ESA mission {m}: {len(raw[f'ESA mission {m}'][0])} channels ({time.time() - t_start:.0f} s)")
    raw["CATS"] = cats()
    log(f"CATS done ({time.time() - t_start:.0f} s)")
    raw["ALFA"] = alfa()
    log(f"ALFA done ({time.time() - t_start:.0f} s)")
    raw["RflyMAD"] = rfly()
    log(f"RflyMAD done ({time.time() - t_start:.0f} s)")

    feats, frows, prows = {}, [], []
    for ds in ORDER:
        chans, f, LL, R = raw[ds]
        Z, Fraw = standardize(f, chans)
        feats[ds] = (chans, Z, LL, R)
        frows.append(Fraw.assign(Dataset=ds).reset_index(names="Channel"))
        a, b = np.triu_indices(len(chans), 1)
        prows.append(pd.DataFrame({"Dataset": ds, "Channel A": np.array(chans)[a], "Channel B": np.array(chans)[b],
                                   "Lead-lag (A before B > 0)": LL[a, b], "Peak abs cross-correlation": R[a, b]}))
    pd.concat(frows).to_csv(os.path.join(OUT, "channel_features.csv"), index=False, lineterminator="\n")
    pd.concat(prows).to_csv(os.path.join(OUT, "pair_features.csv"), index=False, lineterminator="\n")

    INC = incidents(U, feats, None)
    for k, v in INC.items():
        log(f"  {k[0]}, {k[1]}: {len(v)} incidents with distinct onsets")
    PA = {k: pair_arrays(v, feats[k[0]][1], feats[k[0]][2], feats[k[0]][3]) for k, v in INC.items()}

    rows, wrows = [], []
    for held in ORDER:
        train = [PA[(d, "event")] for d in ORDER if d != held and PA.get((d, "event")) is not None]
        chans, F, LL, R = feats[held]
        for name, hidden in (("Linear", 0), ("Network", HIDDEN)):
            fits = [fit(train, hidden, s) for s in SEEDS]

            def lf(it, fits=fits, F=F, LL=LL, R=R):
                """Mean pairwise order logits over the fitted ensemble."""
                return np.mean([pair_logit_matrix(sc(F), wp, LL, R, it["ch"]) for sc, wp in fits], axis=0)
            for kind in ("event", "control"):
                items = INC.get((held, kind), [])
                if not items:
                    continue
                r = evaluate(items, lf)
                rows.append({"Held-out dataset": held, "Intervals": kind, "Model": name, **r,
                             "lead-lag weight": float(np.mean([wp[0] for _, wp in fits])),
                             "lead-lag x |r| weight": float(np.mean([wp[1] for _, wp in fits]))})
                log(f"  held out {held}, {kind}, {name}: pairs {r['pair accuracy']:.3f}, first {r['first channel found']:.3f}"
                    f" (chance {r['first channel by chance']:.3f}), tau {r['Kendall tau']:.3f}")
            # Within-dataset comparison on the last 30% of the incidents.
            tr, te = split(INC[(held, "event")], held)
            if not te:
                continue
            res = {"Held-out model": evaluate(te, lf)}
            ptr = pair_arrays(tr, F, LL, R)
            if ptr is not None:
                own = [fit([ptr], hidden, s) for s in SEEDS]
                res["Same dataset, first 70%"] = evaluate(
                    te, lambda it: np.mean([pair_logit_matrix(sc(F), wp, LL, R, it["ch"]) for sc, wp in own], axis=0))
            if name == "Linear":
                FQ = freq_logits(tr, len(chans))
                res["Pair frequency, first 70% (channels seen)"] = evaluate(te, lambda it: FQ[np.ix_(it["ch"], it["ch"])])
                others = [d for d in ORDER if d != held]
                mm, mc = position_mae([INC[(d, "event")] for d in others], te, [feats[d][1] for d in others], F)
                ms, _ = position_mae([tr], te, [F], F)
                res_pos = {"position MAE, held-out model": mm, "position MAE, same dataset 70%": ms,
                           "position MAE, constant": mc}
            else:
                res_pos = {}
            for k, r in res.items():
                wrows.append({"Dataset": held, "Model": name if k != "Pair frequency, first 70% (channels seen)" else "",
                              "Trained on": k, **r, **(res_pos if k == "Held-out model" else {})})
        log(f"held out {held} done ({time.time() - t_start:.0f} s)")
    T = pd.DataFrame(rows)
    W = pd.DataFrame(wrows)
    T.to_csv(os.path.join(OUT, "transfer_results.csv"), index=False, lineterminator="\n")
    W.to_csv(os.path.join(OUT, "within_dataset_results.csv"), index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    log(T.to_string())
    log(W.to_string())
    figure(T, W)
    log(f"done in {time.time() - t_start:.0f} s")
    with open(os.path.join(OUT, "run_log.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LOG) + "\n")


def figure(T, W):
    """Figure of the order transfer results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(ORDER))
    t = T[T["Model"] == "Network"]
    ev = t[t["Intervals"] == "event"].set_index("Held-out dataset").reindex(ORDER)
    ct = t[t["Intervals"] == "control"].set_index("Held-out dataset").reindex(ORDER)
    axs[0].bar(x - 0.2, ev["pair accuracy"], 0.38, color="#2a6fdb", label="fault incidents")
    axs[0].bar(x + 0.2, ct["pair accuracy"], 0.38, color="#9aa5b1", label="fault-free control intervals")
    axs[0].axhline(0.5, color="k", lw=0.8, ls="--")
    axs[0].set_title("Order of channel onsets, dataset held out of training", fontsize=10)
    axs[0].set_ylabel("pairwise order accuracy")
    w = W[W["Model"].isin(["Network", ""])]
    keys = ["Held-out model", "Same dataset, first 70%", "Pair frequency, first 70% (channels seen)"]
    cols = ["#2a6fdb", "#3a9d5d", "#e08a1e"]
    labs = ["other datasets only", "same dataset, first 70%", "same channels, order frequency"]
    for i, (k, c, lab) in enumerate(zip(keys, cols, labs)):
        v = w[w["Trained on"] == k].set_index("Dataset").reindex(ORDER)["pair accuracy"]
        axs[1].bar(x + (i - 1) * 0.27, v, 0.26, color=c, label=lab)
    axs[1].axhline(0.5, color="k", lw=0.8, ls="--")
    axs[1].set_title("Last 30% of the incidents of each dataset", fontsize=10)
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels([o.replace("ESA mission ", "ESA ") for o in ORDER], fontsize=8)
        ax.set_ylim(0.3, 1.0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "fig_propagation_transfer.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
