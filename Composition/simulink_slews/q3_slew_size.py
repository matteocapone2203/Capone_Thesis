"""
Missions 1 and 2, fitting half: candidate telecommand types for commanded
slews, their frequency, and the size and duration of what the real telemetry
shows after them.

Candidate types: types of q1_onsets_types.csv (window "1 h" before the onset)
with p_binom below P_MAX and ratio at least RATIO_MIN.

Tables (simulink_slews/results):
  q3_candidates.csv   per mission: candidate types, executions, executions per
                      day, bursts (executions closer than BURST_GAP merged) per
                      day and per year, bursts followed within 1 h by the onset
                      of a labeled event on a fitting channel
  q3_event_size.csv   per labeled interval (fitting channel) whose event starts
                      within 1 h after a candidate burst: duration in hours, in
                      window samples and as a share of the window; size in the
                      normalized window: shift = median inside minus median of
                      the unlabeled samples of the window, peak = largest
                      absolute deviation inside, both also in units of the
                      standard deviation of the unlabeled samples
  q3_level_change.csv mission 1: candidate bursts with no labeled interval of
                      the channel within QUIET hours, inside nominal windows of
                      fitting channels: absolute change of the mean across the
                      burst over k samples (10 min and 1 h of the window),
                      in units of the window standard deviation, against
                      CTRL random positions of the same window
  q3_summary.json     quartiles of the tables above
Usage: python q3_slew_size.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "improve_data"))
sys.path.insert(0, os.path.join(BS, "longrun"))
import slews_common as S  # noqa: E402

P_MAX, RATIO_MIN = 1e-6, 5.0
BURST_GAP = 3600.0
QUIET = 6.0
CTRL = 20


def fitting(m, meta):
    """Fitting-half channels of one mission."""
    if m == 1:
        import fitting_downstream as FD
        return list(FD.fitting_channels())
    return S.channel_split(meta.Channel.unique())


def bursts(t):
    """First time of each burst of telecommands."""
    t = np.sort(t)
    start = np.r_[True, np.diff(t) > BURST_GAP]
    return t[start]


def quartiles(x):
    """Quartiles of the finite values."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0)
    q = np.percentile(x, [25, 50, 75])
    return dict(n=int(len(x)), q25=float(q[0]), median=float(q[1]), q75=float(q[2]))


def main():
    """Rank the telecommand types as candidates for commanded slews and write the tables."""
    import real_events as RE
    types = pd.read_csv(os.path.join(S.OUT, "q1_onsets_types.csv"))
    rng = np.random.default_rng(0)
    cand_rows, size_rows, lev_rows = [], [], []
    for m in (1, 2):
        meta = pd.read_csv(os.path.join(S.RELABEL, f"Dataset_AI_relabel_M{m}", "metadata.csv"),
                           usecols=["Filename", "Channel", "Window", "StartSample", "EndSample", "StartTime",
                                    "EndTime", "Label"])
        fit = fitting(m, meta)
        meta = meta[meta.Channel.isin(fit)]
        K = S.knots_of(meta)
        lab = RE.labels(m)
        a, b = S.seconds(lab.StartTime), S.seconds(lab.EndTime)
        lab = lab.assign(t0=np.minimum(a, b), t1=np.maximum(a, b))
        lab = lab[lab.Channel.isin(fit)]
        onset = lab.groupby("ID").t0.min()
        tcs, prio = S.load_telecommands(m)
        allt = np.concatenate(list(tcs.values()))
        span_days = (allt.max() - allt.min()) / 86400
        sel = types[(types.mission == m) & (types.window == "1 h") & (types.p_binom < P_MAX)
                    & (types.ratio >= RATIO_MIN)]
        names = list(sel.telecommand)
        ex = np.sort(np.concatenate([tcs[n] for n in names]))
        bt = bursts(ex)
        on = np.sort(onset.values)
        nxt = np.searchsorted(on, bt, "left")
        followed = np.array([i < len(on) and on[i] - t <= 3600 for i, t in zip(nxt, bt)])
        cand_rows.append(dict(mission=m, types=len(names), names=" ".join(names), executions=len(ex),
                              executions_per_day=len(ex) / span_days, bursts=len(bt),
                              bursts_per_day=len(bt) / span_days, bursts_per_year=len(bt) / span_days * 365.25,
                              bursts_followed_1h=int(followed.sum()), span_days=span_days))
        # Events that start within 1 h after a candidate burst.
        prev = np.searchsorted(bt, onset.values, "right") - 1
        ok = (prev >= 0) & (onset.values - bt[np.maximum(prev, 0)] <= 3600)
        ev_ids = set(onset.index[ok])
        files = {c: g.sort_values("Window") for c, g in meta.groupby("Channel")}
        for _, r in lab[lab.ID.isin(ev_ids)].iterrows():
            c = r.Channel
            u = S.to_u(K, c, np.array([r.t0, r.t1]))
            if not np.all(np.isfinite(u)):
                continue
            u0, u1 = u
            w = files[c]
            s = (w.StartSample - 1).values
            e = (w.EndSample - 1).values
            inside = np.where((s <= u0) & (u1 <= e))[0]
            if len(inside) == 0:
                inside = np.where((s <= u0) & (u0 <= e))[0]
            if len(inside) == 0:
                continue
            centre = (u0 + u1) / 2
            j = inside[np.argmin(np.abs((s[inside] + e[inside]) / 2 - centre))]
            x = S.load_window(w.Filename.values[j])
            if len(x) != S.WINDOW:
                continue
            pos = np.arange(S.WINDOW) + s[j]
            lc = lab[lab.Channel == c]
            uu0 = S.to_u(K, c, lc.t0.values)
            uu1 = S.to_u(K, c, lc.t1.values)
            busy = np.zeros(S.WINDOW, bool)
            for p0, p1 in zip(uu0, uu1):
                if np.isfinite(p0) and np.isfinite(p1):
                    busy |= (pos >= p0) & (pos <= p1)
            ins = (pos >= u0) & (pos <= u1)
            out = ~busy
            if ins.sum() < 1 or out.sum() < 100:
                continue
            base = np.median(x[out])
            sd = x[out].std()
            hours = (S.seconds(pd.Series([w.EndTime.values[j]]))[0] - S.seconds(pd.Series([w.StartTime.values[j]]))[0]) / 3600
            shift = float(np.median(x[ins]) - base)
            peak = float(np.max(np.abs(x[ins] - base)))
            size_rows.append(dict(mission=m, ID=r.ID, channel=c, category=r["cat"],duration_h=(r.t1 - r.t0) / 3600,
                                  duration_samples=u1 - u0, duration_share=(u1 - u0) / S.WINDOW,
                                  window_hours=hours, shift=shift, peak=peak, abs_shift_sd=abs(shift) / max(sd, 1e-9),
                                  peak_sd=peak / max(sd, 1e-9), unlabeled_sd=sd))
        print(f"mission {m}: {len(names)} candidate types, {len(bt)} bursts, {int(followed.sum())} followed, "
              f"{len(ev_ids)} events, {sum(1 for x in size_rows if x['mission'] == m)} intervals measured", flush=True)
        if m != 1:
            continue
        # Background level change at quiet candidate bursts inside nominal windows.
        nom = meta[meta.Label == "Nominal"]
        for c, w in nom.groupby("Channel"):
            u = S.to_u(K, c, bt)
            lc = lab[lab.Channel == c]
            for t, ub in zip(bt, u):
                if not np.isfinite(ub):
                    continue
                if len(lc) and np.any((lc.t1.values >= t - QUIET * 3600) & (lc.t0.values <= t + QUIET * 3600)):
                    continue
                s = (w.StartSample - 1).values
                hit = np.where((s <= ub) & (ub <= s + S.WINDOW - 1))[0]
                if len(hit) == 0:
                    continue
                j = hit[np.argmin(np.abs(s[hit] + S.WINDOW / 2 - ub))]
                x = S.load_window(w.Filename.values[j])
                if len(x) != S.WINDOW or x.std() < 1e-9:
                    continue
                hours = (S.seconds(pd.Series([w.EndTime.values[j]]))[0]
                         - S.seconds(pd.Series([w.StartTime.values[j]]))[0]) / 3600
                step_s = hours * 3600 / S.WINDOW
                p = int(round(ub - s[j]))
                for kname, ksec in (("10 min", 600.0), ("1 h", 3600.0)):
                    k = int(round(ksec / step_s))
                    if k < 3 or p - k < 0 or p + k > S.WINDOW:
                        continue
                    sd = x.std()
                    obs = abs(x[p:p + k].mean() - x[p - k:p].mean()) / sd
                    q = rng.integers(k, S.WINDOW - k, CTRL)
                    ctrl = np.array([abs(x[i:i + k].mean() - x[i - k:i].mean()) / sd for i in q])
                    lev_rows.append(dict(channel=c, burst=t, k_window=kname, k=k, window_hours=hours,
                                         change_sd=obs, control_median_sd=float(np.median(ctrl)),
                                         control_share_above=float((ctrl >= obs).mean())))
    cand = pd.DataFrame(cand_rows)
    size = pd.DataFrame(size_rows)
    lev = pd.DataFrame(lev_rows)
    S.write_csv(cand, "q3_candidates.csv")
    S.write_csv(size, "q3_event_size.csv")
    S.write_csv(lev, "q3_level_change.csv")
    summ = {"candidates": cand.drop(columns="names").to_dict("records")}
    for m, g in size.groupby("mission"):
        summ[f"mission {m} events after candidate bursts"] = {
            "events": int(g.ID.nunique()), "intervals": int(len(g)), "channels": int(g.channel.nunique()),
            "categories": g.category.value_counts().to_dict(),
            **{k: quartiles(g[k]) for k in ("duration_h", "duration_samples", "duration_share", "abs_shift_sd",
                                             "peak_sd", "shift", "peak")}}
    for kname, g in lev.groupby("k_window"):
        summ[f"mission 1 quiet bursts, change over {kname}"] = {
            "cases": int(len(g)), "bursts": int(g.burst.nunique()), "channels": int(g.channel.nunique()),
            "change_sd": quartiles(g.change_sd), "control_median_sd": quartiles(g.control_median_sd),
            "share_above_control_median": float((g.change_sd > g.control_median_sd).mean()),
            "share_change_above_1sd": float((g.change_sd > 1).mean()),
            "median_control_share_at_or_above": float(g.control_share_above.median())}
    with open(os.path.join(S.OUT, "q3_summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summ, f, indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
