"""
Injection of scheduled faults of a frozen stream into the Simulink attitude model.

The frozen generator writes, for every split and plan draw, the list of planned
faults (schedule.csv: channel, category, first and last sample). This script takes
faults of that list, rebuilds the fault exactly as the stream composition writes it,
and prepares one closed-loop simulation of sat_model/provapertesi_injm.slx per fault,
so that the same scheduled events can be injected in the physical model (fault
detection, isolation and recovery tests) rather than only appended to telemetry.

Fault of one interval
  The stream composition (stream_compose.place) replaces the background on the
  interval [a, b] with piece + off, where piece is the interval shape
  (build_shapes, chained pool segments) times the raw scale of the source interval,
  and off is the linear offset that meets the local levels outside the interval
  with the signed steps jl and jr of the source interval. The fault is taken as the
  deviation from the level before the interval:
      f(t) = piece(t) + off(t) - median(y[a - STEP_W : a])
  with the medians read from the written stream (day 1 of split 0, draw 0).
  The Simulink injection block holds 250 points per fault; f is resampled to 250
  points, divided by its largest absolute value (sign and onset step kept), and the
  error of that resampling is reported.
  Since the composition replaces the background on the interval, the Simulink block
  runs in replacement mode: on the interval the measured rate becomes the nominal
  level just before the interval plus the scaled fault (the gyroscope noise is
  removed there, as the slow background is in the stream).

Magnitude
  kmag = max|f| / r, where r is the 0.5-99.5 percentile range of the written stream
  on the 10000-sample window around the fault outside the interval. In Simulink the
  amplitude is kmag times the same range of the nominal measured rate on the chosen
  axis, so the fault keeps its size relative to the nominal signal.

Selection
  Two faults per category (Anomaly, Rare_Event, Comm_Gap), on distinct channels,
  with length between MIN_LEN and MAX_LEN samples, no other fault in the
  10000-sample window and kmag at most MAX_KMAG (a nearly flat stream window gives a
  ratio without physical meaning for the attitude model); fixed random generator.
  The fault starts PRE samples into the Simulink window; axes cycle over 1, 2, 3.

Modes
  export   writes results/schedule_injection/io_schedule.mat and selection.csv
  open     writes io_schedule_open.mat, the same faults with loop = 0 (the attitude
           control reads the nominal rate, the fault stays on the telemetry), for
           the faults that stop the closed-loop simulation
  compare  reads out_schedule.mat (simulink/run_schedule_injection.m) and writes
           summary.csv and fig_schedule_injection.png; with "open" it reads
           out_schedule_open.mat and writes summary_open.csv and
           fig_schedule_injection_open.png

Usage: python schedule_injection.py export
       python schedule_injection.py open
       python schedule_injection.py compare [open]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "generated_stream"))

OUT = os.path.join(HERE, "results", "schedule_injection")
DEMO = os.path.join(HERE, "output", "demo_split0_draws2_day1", "split0", "draw0")
PER_CAT = 2
MIN_LEN, MAX_LEN = 300, 8000
MAX_KMAG = 10.0
REPLACE = 1.0
PRE = 1000
N_SHAPE = 250
SEED = 20261112


def resample(x, n):
    """Linear resampling of a sequence to n samples."""
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(x)), x)


def fault_of(t, e, a, b, w0, marks, SC, EP):
    """Unit fault (deviation from the level before the interval), kmag and stream range of one interval."""
    _, sc, jl, jr = marks[t["source"]]
    i = int(t["src"][e])
    y = np.load(os.path.join(DEMO, "day1", f"{t['channel']}.npy"), mmap_mode="r")
    win = np.asarray(y[w0:w0 + EP.WINDOW], dtype=np.float64)
    piece = t["shapes"][e] * sc[i]
    n = len(piece)
    assert n == b - a + 1
    w = min(SC.STEP_W, n)
    pl, pr = np.median(piece[:w]), np.median(piece[-w:])
    left = float(np.median(y[a - SC.STEP_W:a]))
    right = float(np.median(y[b + 1:b + 1 + SC.STEP_W]))
    tt = np.arange(n) / max(n - 1, 1)
    off = (left + jl[i] - pl) * (1.0 - tt) + (right + jr[i] - pr) * tt
    f = piece + off - left
    outside = np.ones(EP.WINDOW, bool)
    outside[a - w0:a - w0 + n] = False
    r = float(np.percentile(win[outside], 99.5) - np.percentile(win[outside], 0.5))
    peak = float(np.max(np.abs(f)))
    unit = f / peak if peak > 0 else np.zeros_like(f)
    return unit, (peak / r if r > 0 else np.inf), r


def export():
    """Export the scheduled faults of a frozen stream for the injection into the Simulink model."""
    import scipy.io as sio
    import adopted_timing as AT
    import shape_check as SH
    import generate_frozen as G
    SC, HS, EP = G.SC, G.HS, G.EP
    if not AT.verify():
        raise SystemExit("frozen timing files changed")
    tasks = SH.frozen_tasks(0, 0)
    SC.build_shapes(tasks, 0, G.shapes_rng(0, 0))
    marks = HS.positional_marks()
    sched = pd.read_csv(os.path.join(DEMO, "schedule.csv"))
    ref = G.schedule_table(tasks)
    assert len(ref) == len(sched) and (ref.first_sample.values == sched.first_sample.values).all()
    rng = np.random.default_rng(SEED)
    rows, shapes = [], []
    for cat in EP.CATS:
        cand = []
        for t in tasks:
            length = int(t["starts"][-1]) + EP.WINDOW
            spans = np.array([SC.span(u0, u1, length) for u0, u1 in zip(t["u0"], t["u1"])], dtype=int)
            for e in np.flatnonzero(t["cat"] == EP.CATS.index(cat)):
                a, b = spans[e]
                d = b - a + 1
                w0 = a - PRE
                if not (MIN_LEN <= d <= MAX_LEN) or w0 < SC.STEP_W or w0 + EP.WINDOW > length:
                    continue
                others = np.delete(np.arange(len(spans)), e)
                if np.any((spans[others, 0] <= w0 + EP.WINDOW - 1) & (spans[others, 1] >= w0)):
                    continue
                cand.append((t["channel"], e, a, b, w0))
        order = rng.permutation(len(cand))
        picked, used = [], set()
        for i in order:
            ch, e, a, b, w0 = cand[i]
            if ch in used:
                continue
            t = next(q for q in tasks if q["channel"] == ch)
            if fault_of(t, e, a, b, w0, marks, SC, EP)[1] > MAX_KMAG:
                continue
            picked.append(cand[i])
            used.add(ch)
            if len(picked) == PER_CAT:
                break
        for ch, e, a, b, w0 in picked:
            t = next(q for q in tasks if q["channel"] == ch)
            i = int(t["src"][e])
            n = b - a + 1
            unit, kmag, r = fault_of(t, e, a, b, w0, marks, SC, EP)
            u250 = resample(unit, N_SHAPE)
            back = resample(u250, n)
            k = len(rows)
            rows.append(dict(category=cat, channel=ch, source_channel=t["source"], source_interval=i,
                             first_sample=a, last_sample=b, length=n, window_start=w0, lo=PRE, hi=PRE + n - 1,
                             axis=1 + k % 3, kmag=kmag, stream_range=r,
                             onset_step=float(unit[0]), constant_shape=bool(np.ptp(t["shapes"][e]) == 0),
                             resample_error=float(np.max(np.abs(back - unit)))))
            shapes.append(u250)
    sel = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    sel.to_csv(os.path.join(OUT, "selection.csv"), index=False, lineterminator="\n")
    sio.savemat(os.path.join(OUT, "io_schedule.mat"),
                dict(shape=np.array(shapes), lo=sel.lo.values.astype(float), hi=sel.hi.values.astype(float),
                     kmag=sel.kmag.values, axis=sel.axis.values.astype(float), loop=1.0, rep=REPLACE))
    print(sel.to_string(index=False), flush=True)


def open_loop():
    """Same faults with the attitude control reading the nominal rate (telemetry fault only)."""
    import scipy.io as sio
    io = sio.loadmat(os.path.join(OUT, "io_schedule.mat"))
    io = {k: v for k, v in io.items() if not k.startswith("__")}
    io["loop"] = 0.0
    sio.savemat(os.path.join(OUT, "io_schedule_open.mat"), io)
    print("written io_schedule_open.mat with", io["shape"].shape[0], "faults", flush=True)


def compare(suffix=""):
    """Compare the injected Simulink output with the Python stream and draw the figures."""
    import scipy.io as sio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = pd.read_csv(os.path.join(OUT, "selection.csv"))
    o = sio.loadmat(os.path.join(OUT, f"out_schedule{suffix}.mat"), squeeze_me=True)
    keys = ["f_check", "f_rel", "A_visible", "dw_true", "diverged", "t_sim", "amp", "r_nom"]
    for k in keys:
        sel[k] = np.atleast_1d(o[k])
    sel.to_csv(os.path.join(OUT, f"summary{suffix}.csv"), index=False, lineterminator="\n")
    print(sel[["category", "channel", "length", "axis", "kmag"] + keys].to_string(index=False), flush=True)
    m = len(sel)
    tw = float(o["Tw"])
    fig, ax = plt.subplots(m, 1, figsize=(10, 2.0 * m), squeeze=False)
    for i, r in sel.iterrows():
        t = np.arange(o["wm"].shape[0]) * tw
        a = ax[i, 0]
        a.plot(t, o["wm_nom"][:, i], color="0.6", lw=0.8, label="nominal")
        if not bool(r.diverged):
            a.plot(t, o["wm"][:, i], color="#b8382b", lw=0.8, label="with the scheduled fault")
        a.axvspan(r.lo * tw, r.hi * tw, color="#f39c12", alpha=0.2, lw=0)
        note = ", simulation stopped (non-finite state)" if bool(r.diverged) else ""
        a.set_title(f"{r.category}, {r.length} samples, axis {r.axis}, magnitude {r.kmag:.2f} x nominal range{note}",
                    fontsize=9)
        a.set_ylabel("rad/s", fontsize=8)
        a.tick_params(labelsize=7)
    ax[0, 0].legend(fontsize=7, loc="upper right")
    ax[-1, 0].set_xlabel("time [s]", fontsize=8)
    mode = "telemetry only" if suffix else "closed loop"
    fig.suptitle(f"Measured angular rate in the attitude model ({mode}) with scheduled faults of a frozen stream",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig_schedule_injection{suffix}.png"), dpi=110)


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare("_open" if len(sys.argv) > 2 and sys.argv[2] == "open" else "")
    else:
        {"export": export, "open": open_loop}[sys.argv[1]]()
