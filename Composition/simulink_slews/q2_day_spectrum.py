"""
Origin of the energy near 60 cycles per window in the Simulink background.

Data: longrun/day_seed1.mat (read-only), 15 orbits at 0.1 s, true body rate w
and estimated rate w_est (3 axes), first 0.05 orbit skipped as in
longrun/stream_compose.stationary_run.

Window of the chain: stream_compose.satellite resamples the run with
CYCLES = 1.5 orbits per 10000-sample window, so one window spans
1.5 * T_orb seconds and f cycles per window correspond to a period of
1.5 * T_orb / f seconds.

Three views:
  run       Welch spectrum of each logged signal on the 0.1 s grid, with
            segments of one window (linear detrend), expressed in cycles per
            window and in seconds
  chain     windows built as stream_compose.satellite builds them (linear
            interpolation at the chain step, random start) and passed through
            stream_compose.unit; mean share of the spectral energy per cycle bin
  real      the same share for the real nominal windows of the fitting half
            used by improve_data/diag_labwin_distance.py (normalized as
            hybrid/window_eval.real_windows)
Model modes: rigid-body closed loop per axis, I s^2 + Kd s + Kp, with the
inertia and the rate and attitude gains of
simulink/sat_model/functionsTesi/DataModel.m (control.K, first three columns
on the rate states that receive the torque divided by the inertia in
control.B_hat, last three on the attitude states), observer poles
(control.A_hat) and actuator poles (act.A_hat).

Outputs (simulink_slews/results):
  q2_run_peaks.csv        per signal: band shares and the largest peaks
  q2_band_shares.csv      shares of the energy per band, run / chain / real
  q2_spectra_logbins.csv  mean shares per logarithmic cycle bin, chain and real
  q2_model_modes.csv      closed-loop, observer and actuator modes
  fig_q2_spectrum.png     chain and real spectra with the model modes
Usage: python q2_day_spectrum.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import welch, find_peaks

HERE = os.path.dirname(os.path.abspath(__file__))
BS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BS, "improve_data"))
import slews_common as S  # noqa: E402

RUN = os.path.join(BS, "longrun", "day_seed1.mat")
CYCLES = 1.5
SKIP_ORBITS = 0.05
N_CHAIN = 300
BANDS = [(1, 14), (14, 30), (30, 45), (45, 80), (80, 150), (150, 500), (500, 5000)]

# Values of simulink/sat_model/functionsTesi/DataModel.m.
INERTIA = np.array([0.05875745, 0.30797179, 0.31588100])
K = np.array([[0.0128768701500845, 3.63776721960005e-08, 8.65763152104331e-18,
               0.000572945176632527, -1.87490169515756e-06, 1.55272934014915e-19],
              [6.94043845853560e-09, 0.0212279961211426, 4.07629136814325e-17,
               1.87489729056237e-06, 0.000571714092311625, 1.30998559145592e-18],
              [5.21949480302827e-19, -2.92514006407046e-18, 0.0214449813893329,
               5.05284885569737e-20, -1.58509503307577e-19, 0.000572055673320777]])
OBS_A = np.array([[-0.172322782981470, 0.129674757390199, 0, 0, 0, 0],
                  [-0.129674757390199, -0.172322782981470, 0, 0, 0, 0],
                  [0, 0, -0.169723577781925, 0.128607851374862, 0, 0],
                  [0, 0, -0.128607851374862, -0.169723577781925, 0, 0],
                  [0, 0, 0, 0, -0.785351131793015, 0],
                  [0, 0, 0, 0, 0, -0.310410085196875]])
ACT_POLES = np.array([-0.7855, -0.3105, -0.1725])


def band_shares(freq_cpw, power):
    """Share of the power in each frequency band, in cycles per window."""
    tot = power[(freq_cpw >= 1)].sum()
    return {f"share_{a}_{b}": float(power[(freq_cpw >= a) & (freq_cpw < b)].sum() / tot) for a, b in BANDS}


def unit(x):
    """stream_compose.unit: linear fit removed, unit spread."""
    t = np.arange(len(x))
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    s = x.std()
    return x / s if s > 1e-12 else np.zeros_like(x)


def window_share(x):
    """Normalized power spectrum of a window without its mean."""
    p = np.abs(np.fft.rfft(x - x.mean())) ** 2
    p[0] = 0.0
    return p / p.sum()


def model_modes(win_s):
    """Natural frequencies and damping of the attitude control loop of each axis."""
    rows = []
    for i, ax in enumerate("xyz"):
        kd, kp = K[i, i], K[i, i + 3]
        wn = np.sqrt(kp / INERTIA[i])
        zeta = kd / (2 * np.sqrt(kp * INERTIA[i]))
        # Rate response to a disturbance torque, s / (I s^2 + kd s + kp): band-pass centred on wn;
        # half-power edges give the band where torque noise is turned into rate.
        om = np.logspace(-4, 1, 200000)
        s = 1j * om
        h = np.abs(s / (INERTIA[i] * s ** 2 + kd * s + kp)) ** 2
        band = om[h >= h.max() / 2]
        rows.append(dict(mode=f"closed loop axis {ax}", omega_rad_s=wn, damping=zeta, period_s=2 * np.pi / wn,
                         cycles_per_window=win_s * wn / (2 * np.pi),
                         halfpower_cpw_lo=win_s * band.min() / (2 * np.pi),
                         halfpower_cpw_hi=win_s * band.max() / (2 * np.pi)))
    for lam in np.linalg.eigvals(OBS_A):
        if lam.imag < 0:
            continue
        om = abs(lam)
        rows.append(dict(mode="observer", omega_rad_s=om, damping=-lam.real / om, period_s=2 * np.pi / om,
                         cycles_per_window=win_s * om / (2 * np.pi), time_constant_s=-1 / lam.real))
    for lam in ACT_POLES:
        rows.append(dict(mode="actuator", omega_rad_s=-lam, damping=1.0, period_s=2 * np.pi / -lam,
                         cycles_per_window=win_s * -lam / (2 * np.pi), time_constant_s=-1 / lam))
    return pd.DataFrame(rows)


def real_shares():
    """Band shares of the real nominal windows."""
    import fitting_downstream as FD
    d = pd.read_csv(os.path.join(FD.OUT, "diag_labwin_windows_day1.csv"))
    d = d[(d.source == "real") & (d.labeled == 0)]
    meta = pd.read_csv(os.path.join(S.RELABEL, "Dataset_AI_relabel_M1", "metadata.csv"),
                       usecols=["Filename", "Channel", "StartSample"])
    files = {(r.Channel, int(r.StartSample) - 1): r.Filename for r in meta.itertuples()}
    starts = FD.EP.load()[1]
    acc, n = np.zeros(S.WINDOW // 2 + 1), 0
    for c, k in zip(d.channel, d.window):
        x = S.load_window(files[(c, int(starts[c][int(k)]))])
        if x.std() < 1e-9 or len(x) != S.WINDOW:
            continue
        acc += window_share(x)
        n += 1
    return acc / n, n


def main():
    """Compare the spectrum of the Simulink day run with the model modes and the real windows."""
    os.makedirs(S.OUT, exist_ok=True)
    d = loadmat(RUN)
    T_orb = float(d["T_orb"].item())
    dt = float(d["t"][1, 0] - d["t"][0, 0])
    per_orbit = T_orb / dt
    skip = int(SKIP_ORBITS * per_orbit)
    win_s = CYCLES * T_orb
    win_n = int(round(win_s / dt))
    print(f"T_orb {T_orb:.1f} s, window {win_s:.1f} s = {win_n} run samples, "
          f"60 cycles per window = {win_s / 60:.1f} s", flush=True)

    # Run view.
    peaks, band_rows = [], []
    for var in ("w", "w_est"):
        x = d[var][skip:].astype(np.float64)
        for i, ax in enumerate("xyz"):
            f, p = welch(x[:, i], fs=1 / dt, nperseg=win_n, noverlap=win_n // 2, detrend="linear")
            cpw = f * win_s
            sh = band_shares(cpw, p)
            band_rows.append(dict(view="run", signal=f"{var}_{ax}", **sh))
            sel = (cpw >= 1) & (cpw <= 5000)
            lp = np.log10(p[sel] + 1e-300)
            idx, prop = find_peaks(lp, prominence=0.3)
            top = idx[np.argsort(p[sel][idx])[::-1][:5]]
            r = dict(signal=f"{var}_{ax}", std=float(x[:, i].std()), **sh)
            for j, q in enumerate(top):
                r[f"peak{j + 1}_cpw"] = float(cpw[sel][q])
                r[f"peak{j + 1}_period_s"] = float(win_s / cpw[sel][q])
            # Frequency of maximum of f * P(f): where the energy per logarithmic band sits.
            fp = cpw[sel] * p[sel]
            r["max_fP_cpw"] = float(cpw[sel][np.argmax(fp)])
            r["max_fP_period_s"] = float(win_s / cpw[sel][np.argmax(fp)])
            peaks.append(r)
    S.write_csv(pd.DataFrame(peaks), "q2_run_peaks.csv")

    # Chain view: windows as stream_compose.satellite builds them.
    w = d["w"][skip:].astype(np.float64)
    step = CYCLES * per_orbit / S.WINDOW
    grid = np.arange(len(w))
    n_run = int((len(w) - 1) / step)
    rng = np.random.default_rng(0)
    cpw = np.arange(S.WINDOW // 2 + 1, dtype=float)
    chain = {}
    for i, ax in enumerate("xyz"):
        acc = np.zeros(len(cpw))
        for _ in range(N_CHAIN):
            s0 = rng.integers(0, n_run - S.WINDOW + 1)
            blk = np.interp((s0 + np.arange(S.WINDOW)) * step, grid, w[:, i])
            acc += window_share(unit(blk))
        chain[ax] = acc / N_CHAIN
        band_rows.append(dict(view="chain", signal=f"w_{ax}", **band_shares(cpw, chain[ax])))
    chain_all = np.mean([chain[a] for a in "xyz"], axis=0)
    band_rows.append(dict(view="chain", signal="w mean of axes", **band_shares(cpw, chain_all)))

    real, n_real = real_shares()
    band_rows.append(dict(view="real", signal=f"nominal windows fitting half (n={n_real})",
                          **band_shares(cpw, real)))
    S.write_csv(pd.DataFrame(band_rows), "q2_band_shares.csv")

    edges = np.unique(np.round(np.logspace(0, np.log10(5001), 60)).astype(int))
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (cpw >= a) & (cpw < b)
        r = dict(cpw_from=int(a), cpw_to=int(b), period_s_from=win_s / a, period_s_to=win_s / b,
                 real=float(real[sel].sum()), chain_mean=float(chain_all[sel].sum()))
        for ax in "xyz":
            r[f"chain_{ax}"] = float(chain[ax][sel].sum())
        rows.append(r)
    S.write_csv(pd.DataFrame(rows), "q2_spectra_logbins.csv")

    modes = model_modes(win_s)
    S.write_csv(modes, "q2_model_modes.csv")

    # Peak of the chain spectrum per axis (smoothed over 5 bins).
    ker = np.ones(5) / 5
    chain_pk = {}
    for ax in "xyz":
        sm = np.convolve(chain[ax], ker, mode="same")
        sel = cpw >= 5
        q = np.flatnonzero(sel)[np.argmax(sm[sel])]
        chain_pk[ax] = dict(cycles_per_window=float(cpw[q]), period_s=float(win_s / cpw[q]))
    summary = dict(T_orb_s=T_orb, dt_s=dt, window_s=win_s, window_run_samples=win_n,
                   chain_step_s=step * dt, seconds_per_cycle_at_60=win_s / 60,
                   orbit_cycles_per_window=CYCLES, chain_peak_by_axis=chain_pk, real_windows=n_real)
    with open(os.path.join(S.OUT, "q2_summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    mid = np.sqrt(edges[:-1] * edges[1:])
    width = np.log(edges[1:] / edges[:-1])
    ax.plot(mid, np.array([r["real"] for r in rows]) / width, color="#333333", lw=2,
            label=f"Real nominal windows, mission 1 ({n_real})")
    for a_, c_ in zip("xyz", ("#1f77b4", "#ff7f0e", "#2ca02c")):
        ax.plot(mid, np.array([r[f"chain_{a_}"] for r in rows]) / width, color=c_, lw=1.3,
                label=f"Simulink body rate, axis {a_}")
    for _, m in modes[modes["mode"].str.startswith("closed")].iterrows():
        ax.axvline(m.cycles_per_window, color="#888888", ls="--", lw=0.8)
    ax.axvspan(1, 14, color="#dddddd", alpha=0.5, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Cycles per window (window = 1.5 orbits)")
    ax.set_ylabel("Energy share per log-frequency unit")
    ax.set_title("Spectrum of the background source: dashed = attitude loop modes")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(S.OUT, "fig_q2_spectrum.png"), dpi=150)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(band_rows).round(3).to_string())
    print(pd.DataFrame(peaks).round(2).to_string())
    print(modes.round(3).to_string())
    print(json.dumps(chain_pk, indent=1))


if __name__ == "__main__":
    main()
