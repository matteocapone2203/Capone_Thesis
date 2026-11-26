"""ESA-ADB missions 1-3: when events occur.

Per mission and category the script measures the inter-arrival times of the event onsets
(coefficient of variation, Kolmogorov-Smirnov distance from an exponential law with a
bootstrap p-value), the homogeneity of the rate over the mission, the dispersion of the
counts in bins of 1 to 90 observed days (Fano factor), the autocorrelation of the daily and
weekly counts, the laws that best describe the event durations (AIC), and the relation
between the duration of an event and the quiet time that follows it. The same inter-arrival
measures are computed per channel.

Time runs on the dataset clock; days on which fewer than half of the channels have data are
removed from the observed-day clock used for the binned counts (mission 3 only). Label sets:
original labels, and the corrected view of the relabel study (fault events with at least one
visible event-anchored window).
"""
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import FIGURES, NS, write_table  # noqa: E402
from esa_common import DAY_NS, FAULTS, load_mission, observed_clock, to_observed_days  # noqa: E402
from stats_tools import acf, fano, fit_durations, interarrival_stats  # noqa: E402

BINS_DAYS = (1, 7, 30, 90)
MIN_EVENTS = 10
COLORS = {"Anomaly": "#d62728", "Rare Event": "#1f77b4", "Communication Gap": "#7f7f7f",
          "Invalid Segment": "#bcbd22", "Anomaly + Rare Event": "#2ca02c"}


def groups(ev, label_set):
    """Event subsets analysed for one label set: name -> events."""
    out = {}
    fault = ev[ev["Category"].isin(FAULTS)]
    if label_set != "original":
        fault = fault[fault["Visible"]]
    for cat in FAULTS:
        out[cat] = fault[fault["Category"] == cat]
    out["Anomaly + Rare Event"] = fault
    if label_set == "original":
        for cat in ("Communication Gap", "Invalid Segment"):
            out[cat] = ev[ev["Category"] == cat]
    return {k: v for k, v in out.items() if len(v) >= MIN_EVENTS}


def episodes(s, e):
    """Onsets of the episodes obtained by merging overlapping event spans."""
    order = np.argsort(s)
    s, e = s[order], e[order]
    on, cur = [s[0]], e[0]
    for a, b in zip(s[1:], e[1:]):
        if a > cur:
            on.append(a)
            cur = b
        else:
            cur = max(cur, b)
    return np.array(on)


def analyse(m, label_set, name, g, obs, cum):
    """All temporal measures of one group of events."""
    s = np.sort(g["onset_ns"].to_numpy())
    e = g["end_ns"].to_numpy()
    n_days = int(obs.sum())
    gaps = np.diff(s) / NS
    ia = interarrival_stats(gaps)
    ep = episodes(g["onset_ns"].to_numpy(), e)
    ia_ep = interarrival_stats(np.diff(ep) / NS)
    x = to_observed_days(s, obs, cum)
    ks_u = stats.kstest(x / n_days, "uniform")
    row = {"Mission": m, "Label set": label_set, "Events": name, "n": len(s),
           "Events per 365 observed days": len(s) / n_days * 365,
           "Median inter-arrival (h)": ia["median"] / 3600, "Mean inter-arrival (h)": ia["mean"] / 3600,
           "CV of inter-arrivals": ia["cv"], "Burstiness": ia["burstiness"],
           "Share of zero inter-arrivals": ia["share_zero"],
           "KS distance from exponential": ia["ks_stat"], "KS p-value (bootstrap)": ia["ks_p_boot"],
           "Episodes (overlaps merged)": len(ep), "CV of episode inter-arrivals": ia_ep["cv"],
           "KS p-value, episodes": ia_ep["ks_p_boot"],
           "KS p-value, uniform onset times (constant rate)": float(ks_u.pvalue)}
    disp = []
    for k in BINS_DAYS:
        nb = n_days // k
        if nb < 10:
            continue
        counts = np.histogram(x, bins=np.arange(nb + 1) * k)[0]
        f, p = fano(counts)
        disp.append({"Mission": m, "Label set": label_set, "Events": name, "Bin (observed days)": k,
                     "Bins": nb, "Mean count": counts.mean(), "Variance": counts.var(ddof=1),
                     "Fano factor": f, "p-value (Poisson dispersion test)": p,
                     "Share of empty bins": float(np.mean(counts == 0)),
                     "Expected empty share if Poisson": float(np.exp(-counts.mean()))})
    daily = np.histogram(x, bins=np.arange(n_days + 1))[0]
    weekly = np.histogram(x, bins=np.arange(n_days // 7 + 1) * 7)[0]
    ac = []
    for unit, series in (("day", daily), ("week", weekly)):
        max_lag = min(60, len(series) // 4)
        r = acf(series, max_lag)
        band = 1.96 / np.sqrt(len(series))
        lags = np.arange(2, max_lag + 1)
        peak = lags[np.argmax(r[2:])] if max_lag >= 2 else np.nan
        ac.append({"Mission": m, "Label set": label_set, "Events": name, "Unit": unit, "Series length": len(series),
                   "ACF lag 1": r[1], "95% band": band, "Lags tested": max_lag,
                   "Lags above band": int(np.sum(r[1:] > band)),
                   "Highest ACF at lag >= 2": float(np.max(r[2:])) if max_lag >= 2 else np.nan,
                   "At lag": peak})
    order = np.argsort(g["onset_ns"].to_numpy())
    gs, ge = g["onset_ns"].to_numpy()[order], g["end_ns"].to_numpy()[order]
    dur = (ge - gs) / NS
    quiet = (gs[1:] - ge[:-1]) / NS
    rho = stats.spearmanr(dur[:-1], quiet) if len(quiet) > 5 else None
    rho_next = stats.spearmanr(dur[:-1], np.diff(gs) / NS) if len(quiet) > 5 else None
    dvn = {"Mission": m, "Label set": label_set, "Events": name, "Pairs": len(quiet),
           "Share of negative quiet times (overlap)": float(np.mean(quiet < 0)),
           "Spearman rho, duration vs quiet time after": rho.statistic if rho else np.nan,
           "p-value": rho.pvalue if rho else np.nan,
           "Spearman rho, duration vs next inter-arrival": rho_next.statistic if rho_next else np.nan,
           "p-value (next inter-arrival)": rho_next.pvalue if rho_next else np.nan}
    fit = {"Mission": m, "Label set": label_set, "Events": name, **fit_durations(dur)}
    return row, disp, ac, dvn, fit, gaps


def per_channel(m, rows):
    """Inter-arrival statistics of the fault onsets of each channel (original labels)."""
    r = rows[rows["Category"].isin(FAULTS) & rows["Channel"].notna()]
    first = r.groupby(["ID", "Channel"])["s_ns"].min().reset_index()
    out = []
    for ch, g in first.groupby("Channel"):
        s = np.sort(g["s_ns"].to_numpy())
        if len(s) < MIN_EVENTS:
            continue
        ia = interarrival_stats(np.diff(s) / NS, n_boot=1000)
        out.append({"Mission": m, "Channel": ch, "Onsets": len(s), "CV": ia["cv"],
                    "Share of zero inter-arrivals": ia["share_zero"], "KS p-value (bootstrap)": ia["ks_p_boot"]})
    return out


def raster_figure(m, rows, ev, chans, t_last):
    """Onset of every labeled event on every channel (original labels)."""
    pos = dict(zip(chans["Channel"], chans["pos"]))
    r = rows[rows["Channel"].notna()]
    first = r.groupby(["ID", "Channel", "Category"])["s_ns"].min().reset_index()
    fig, ax = plt.subplots(figsize=(11, 0.09 * len(chans) + 2.2))
    if rows["s_ns"].max() > t_last:
        ax.axvline(np.datetime64(int(t_last), "ns"), color="k", ls="--", lw=1, label="Last telemetry sample")
    if m == 3:
        inv = ev[ev["Category"] == "Invalid Segment"]
        for s0, e0 in zip(inv["onset_ns"], inv["end_ns"]):
            ax.axvspan(np.datetime64(int(s0), "ns"), np.datetime64(int(e0), "ns"), color="#bcbd22", alpha=0.25, lw=0)
    for cat in ("Communication Gap", "Rare Event", "Anomaly"):
        g = first[first["Category"] == cat]
        if not len(g):
            continue
        ax.scatter(g["s_ns"].to_numpy().astype("datetime64[ns]"), g["Channel"].map(pos), s=4, marker="|",
                   color=COLORS[cat], label=f"{cat} ({ev['Category'].eq(cat).sum()} events)", linewidths=0.8)
    sub = chans["Subsystem"].to_numpy()
    for y in np.flatnonzero(sub[1:] != sub[:-1]) + 0.5:
        ax.axhline(y, color="k", lw=0.4)
    starts = np.concatenate([[0], np.flatnonzero(sub[1:] != sub[:-1]) + 1])
    ends = np.concatenate([starts[1:], [len(sub)]])
    ax.set_yticks((starts + ends - 1) / 2)
    ax.set_yticklabels([s.replace("subsystem_", "Subsystem ") for s in sub[starts]], fontsize=7)
    ax.set_ylim(len(chans) - 0.5, -0.5)
    ax.set_xlabel("Date (as given in the dataset)")
    ax.set_ylabel("Channels, grouped by subsystem")
    title = f"Mission {m}: onset of each labeled event on each channel (original labels)"
    if m == 3:
        title += "; shaded: Invalid Segments"
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7, markerscale=3, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, f"esa_onset_raster_mission{m}.png"), dpi=150)
    plt.close(fig)


def cumulative_figure(data):
    """Cumulative number of event onsets over each mission, against a constant rate."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (m, ev, first, last) in zip(axes, data):
        for cat in ("Anomaly", "Rare Event"):
            s = np.sort(ev.loc[ev["Category"] == cat, "onset_ns"].to_numpy())
            if not len(s):
                continue
            t = s.astype("datetime64[ns]")
            ax.step(t, np.arange(1, len(s) + 1), where="post", color=COLORS[cat], label=f"{cat} ({len(s)})")
            ax.plot([np.datetime64(int(first), "ns"), np.datetime64(int(last), "ns")], [0, len(s)],
                    color=COLORS[cat], ls=":", lw=1)
        ax.set_title(f"Mission {m}")
        ax.set_xlabel("Date (as given in the dataset)")
        ax.set_ylabel("Cumulative number of events")
        ax.legend(fontsize=7, loc="upper left")
        for lab in ax.get_xticklabels():
            lab.set_rotation(30)
            lab.set_fontsize(7)
    fig.suptitle("ESA-ADB: cumulative event onsets (dotted: constant rate over the mission), original labels",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "esa_cumulative_onsets.png"), dpi=150)
    plt.close(fig)


def survival_figure(gap_sets):
    """Survival function of the inter-arrival times against an exponential law with the same mean."""
    fig, axes = plt.subplots(1, len(gap_sets), figsize=(4 * len(gap_sets), 3.6))
    for ax, (title, gaps) in zip(np.atleast_1d(axes), gap_sets):
        g = np.sort(gaps[gaps > 0]) / 3600
        surv = 1 - np.arange(len(g)) / len(gaps)
        ax.loglog(g, surv, ".", ms=3, color="#2ca02c", label="Observed")
        xx = np.logspace(np.log10(max(g.min(), 1e-3)), np.log10(g.max()), 200)
        ax.loglog(xx, np.exp(-xx / (gaps.mean() / 3600)), "k--", lw=1, label="Exponential, same mean")
        ax.set_ylim(1 / len(gaps) / 2, 1.1)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Time to the next onset (h)")
        ax.set_ylabel("Share of inter-arrivals longer than x")
        ax.legend(fontsize=7)
    fig.suptitle("ESA-ADB: inter-arrival times of fault events (Anomaly + Rare Event, original labels)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "esa_interarrival_survival.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    main, disp, acs, dvn, fits, chan, cum_data, gap_sets = [], [], [], [], [], [], [], []
    for m in (1, 2, 3):
        rows, ev, chans, _ = load_mission(m)
        first, last, obs, cum, _ = observed_clock(m, chans["Channel"].tolist())
        inside = (ev["onset_ns"] >= first) & (ev["onset_ns"] <= last)
        for label_set in ("original", "corrected (visible events)"):
            all_groups = groups(ev, label_set)
            for name, g in groups(ev[inside], label_set).items():
                r, d, a, v, f, gaps = analyse(m, label_set, name, g, obs, cum)
                r["Excluded: onset outside the telemetry span"] = len(all_groups[name]) - len(g)
                main.append(r)
                disp += d
                acs += a
                dvn.append(v)
                fits.append(f)
                if label_set == "original" and name == "Anomaly + Rare Event":
                    gap_sets.append((f"Mission {m} ({len(g)} events)", gaps))
        chan += per_channel(m, rows)
        raster_figure(m, rows, ev, chans, last)
        cum_data.append((m, ev, first, last))
        print(f"mission {m} done", flush=True)
    note = ("Label sets: 'original' = all events of labels.csv; 'corrected (visible events)' = fault events with "
            "at least one visible event-anchored window in the relabel study. Event onset = first labeled start "
            "over all channels of the event. Events whose onset lies after the last telemetry sample are left out "
            "(37 Communication Gaps of mission 3).")
    write_table(pd.DataFrame(main), "esa_interarrival",
                "ESA-ADB: inter-arrival times of event onsets per mission and category",
                note + " CV = standard deviation / mean (1 for a Poisson process, above 1 for clustered onsets). "
                "Burstiness = (CV - 1) / (CV + 1). KS distance from an exponential law with the sample mean; p-value "
                "by parametric bootstrap (2000 samples). Episodes merge events whose spans overlap. Constant rate: "
                "KS test of the onset times, on the observed-day clock, against a uniform law.")
    write_table(pd.DataFrame(disp), "esa_dispersion",
                "ESA-ADB: dispersion of event counts in bins of observed days",
                note + " Fano factor = variance / mean of the counts (1 for a Poisson process). p-value of the "
                "chi-square dispersion test against Poisson.")
    write_table(pd.DataFrame(acs), "esa_count_autocorrelation",
                "ESA-ADB: autocorrelation of daily and weekly event counts",
                note + " Band = 1.96 / sqrt(length): values above it are unlikely for uncorrelated counts.")
    write_table(pd.DataFrame(dvn), "esa_duration_vs_next",
                "ESA-ADB: does a long event precede a long quiet time?",
                note + " Duration = first start to last end of the event. Quiet time = next onset - end of the "
                "event (negative when the next event starts before this one ends).")
    write_table(pd.DataFrame(fits), "esa_duration_fits",
                "ESA-ADB: event duration laws compared by AIC (durations in seconds)",
                note + " Lower AIC is better; zero durations are excluded from the fits.")
    ct = pd.DataFrame(chan)
    write_table(ct, "esa_channel_interarrival",
                "ESA-ADB: inter-arrival times of fault onsets on each channel (channels with 10 or more onsets)",
                "Label set: original labels. Channel onset = first labeled start of an event on that channel.")
    cs = ct.groupby("Mission").agg(Channels=("Channel", "size"), Median_onsets=("Onsets", "median"),
                                   Median_CV=("CV", "median"), Share_CV_above_1=("CV", lambda x: float(np.mean(x > 1))),
                                   Share_KS_p_below_005=("KS p-value (bootstrap)",
                                                         lambda x: float(np.mean(x < 0.05)))).reset_index()
    cs.columns = ["Mission", "Channels with 10+ onsets", "Median onsets per channel", "Median CV",
                  "Share of channels with CV > 1", "Share of channels with KS p < 0.05"]
    write_table(cs, "esa_channel_interarrival_summary",
                "ESA-ADB: per-channel inter-arrival summary (original labels)",
                "Channels with at least 10 fault onsets (Anomaly or Rare Event).")
    cumulative_figure(cum_data)
    survival_figure(gap_sets)
    print(pd.DataFrame(main).to_string())
    print(pd.DataFrame(disp).to_string())
    print(pd.DataFrame(acs).to_string())
    print(pd.DataFrame(dvn).to_string())
    print(pd.DataFrame(fits)[["Mission", "Label set", "Events", "n_positive", "best_by_aic", "delta_aic_second",
                              "lognorm_median", "lognorm_sigma", "weibull_shape"]].to_string())
    print(cs.to_string())
