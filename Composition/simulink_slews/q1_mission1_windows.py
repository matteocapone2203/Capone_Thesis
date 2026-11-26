"""
Mission 1, fitting half: slowness of the real nominal windows against the
distance to the nearest fault interval and to the nearest telecommand.

Windows: the nominal windows of the fitting channels (split of
improve_data/fitting_downstream.fitting_channels), with the window labels of
longrun/event_process.window_view (labels.csv intervals of the channel) as in
improve_data/diag_labwin_distance.py. Two window sets:
  diag set      the real nominal windows of diag_labwin_windows_day1.csv
                (window_eval.real_windows(fit, "fitting"), 1246 windows)
  all nominal   every nominal window of the fitting channels
Normalization: min-max with floor 0.02 and float16 storage, as
window_eval.real_windows.

Distances, in windows (10000 samples on the u axis of longrun/real_events.py):
  fault         nearest labeled interval of the same channel (any category),
                as diag_labwin_distance.py; also Anomaly only and Rare_Event only
  telecommand   nearest execution of each telecommand set of
                slews_common.telecommand_sets, mapped to u with the window
                knots of the channel; executions outside the channel span are
                dropped; 0 when an execution falls inside the window
Also the number of executions of all telecommands inside the window per day.

Outputs (simulink_slews/results):
  q1_m1_windows.csv     every window with measures and distances
Usage: python q1_mission1_windows.py
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "improve_data"))
import slews_common as S  # noqa: E402

WORKERS = 4


def work(args):
    """Slowness measures of one window file."""
    path, = args
    return S.measures(S.load_window(path))


def main():
    """Measure every nominal window of the mission 1 fitting half and write the table."""
    import fitting_downstream as FD
    EP = FD.EP
    t0 = time.time()
    ch, starts, events = EP.load()
    fit = FD.fitting_channels()
    meta = pd.read_csv(os.path.join(S.RELABEL, "Dataset_AI_relabel_M1", "metadata.csv"),
                       usecols=["Filename", "Channel", "Window", "StartSample", "EndSample", "StartTime", "EndTime"])
    files = {(r.Channel, int(r.StartSample) - 1): r.Filename for r in meta.itertuples()}
    dur = {(r.Channel, int(r.StartSample) - 1): r.dur for r in
           meta.assign(dur=S.seconds(meta.EndTime) - S.seconds(meta.StartTime)).itertuples()}
    K = S.knots_of(meta)
    diag = pd.read_csv(os.path.join(FD.OUT, "diag_labwin_windows_day1.csv"))
    diag = diag[(diag.source == "real") & (diag.labeled == 0)]
    in_diag = set(zip(diag.channel, diag.window))

    tcs, prio = S.load_telecommands(1)
    allt = np.concatenate(list(tcs.values()))
    sets = S.telecommand_sets(tcs, prio, (allt.max() - allt.min()) / 86400)
    print(f"telecommands loaded ({time.time() - t0:.0f} s)", flush=True)

    rows = []
    for c in fit:
        st = starts[c]
        cat, u0, u1 = events[c]
        lab = EP.window_view(st, cat, u0, u1)[0]
        tc_u = {}
        for name, t in sets.items():
            u = S.to_u(K, c, t)
            tc_u[name] = np.sort(u[np.isfinite(u)])
        for k in np.flatnonzero(lab == EP.NOMINAL):
            s = float(st[k])
            e = s + EP.WINDOW - 1
            r = dict(channel=c, window=int(k), file=files[(c, int(s))], diag=int((c, int(k)) in in_diag),
                     hours=dur[(c, int(s))] / 3600)
            for key, sel in (("fault", np.ones(len(cat), bool)), ("anomaly", cat == EP.CATS.index("Anomaly")),
                             ("rare", cat == EP.CATS.index("Rare_Event"))):
                if sel.any():
                    gap = np.maximum(np.maximum(u0[sel] - e, s - u1[sel]), 0)
                    r[f"d_{key}"] = float(gap.min()) / EP.WINDOW
                else:
                    r[f"d_{key}"] = np.inf
            for name, u in tc_u.items():
                d, n = S.gap_windows(s, e, u)
                r[f"d_tc_{name}"] = d
                r[f"n_tc_{name}"] = n
            r["tc_all_per_day"] = r["n_tc_all"] / max(r["hours"] / 24, 1e-9)
            rows.append(r)
    d = pd.DataFrame(rows)
    print(f"{len(d)} nominal windows of {len(fit)} fitting channels, diag set {int(d['diag'].sum())} "
          f"({time.time() - t0:.0f} s)", flush=True)
    with Pool(WORKERS) as p:
        m = p.map(work, [(f,) for f in d.file], chunksize=64)
    d = pd.concat([d, pd.DataFrame(m)], axis=1)
    S.write_csv(d, "q1_m1_windows.csv")
    print(f"done ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
