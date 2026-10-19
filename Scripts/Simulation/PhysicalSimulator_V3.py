"""
Python-native nominal-telemetry generator for a satellite in nadir-pointing
(LVLH-tracking) attitude control.

The script produces synthetic fault-free ("nominal") angular-velocity
telemetry windows using a physically-motivated, simplified closed-loop
model rather than a full numerical integration of the satellite's equations
of motion:

  - The orbital rate n = sqrt(mu / a^3) is computed from the orbit's
    semi-major axis (Earth radius plus altitude) and Earth's gravitational
    parameter, giving an orbital period of roughly 5717 s. This is the
    periodicity a nadir-pointing spacecraft's angular velocity tracks, since
    holding nadir pointing requires continuously rotating at approximately
    the orbital rate.
  - Per-axis angular velocity is modeled as a damped approach to a
    steady-state periodic tracking signal at rate n (a second-order-like
    response with a fixed time constant derived from representative
    attitude-control gains): it starts away from the reference and settles
    into periodic tracking.
  - Representative sensor bias and sensor noise are added on top, since the
    closest analogue to the real telemetry windows is an estimated/measured
    signal rather than the noiseless dynamical truth.

Time-axis calibration: the telemetry fault windows this module's output is
compared against are short excerpts of real spacecraft telemetry, sampled at
an unknown cadence, so there is no single ground-truth "seconds per sample"
to reproduce. The `cycles_per_window` parameter makes that scale an explicit,
tunable value instead of a hidden assumption: its default (1.5) is chosen so
that a 250-sample window shows a partial-to-one nominal oscillation, matching
the visual character of a short telemetry excerpt rather than a multi-orbit
plot.

Running this file directly generates a few sample windows, plots them, and
saves the figure alongside the script.
"""
import math
import numpy as np


# Physical and control parameters representative of the satellite model
# (inertia tensor, circular orbit altitude, gyroscope bias and noise).
SAT_I = np.array([0.05875745, 0.30797179, 0.31588100])  # kg*m^2, principal inertias

EARTH_MU = 3.98600433e5   # km^3/s^2  (astroConstants(13))
EARTH_R = 6371.01         # km        (astroConstants(23))
ORBIT_ALT = 540.0         # km
ORBIT_A = EARTH_R + ORBIT_ALT
ORBIT_N = math.sqrt(EARTH_MU / ORBIT_A ** 3)   # rad/s, orbital (nadir-tracking) rate
ORBIT_T = 2 * math.pi / ORBIT_N                # s, orbital period (~5717 s)

GYRO_BIAS = np.array([1e-5, -1e-5, 0.5e-5])       # rad/s, per-axis gyroscope bias
GYRO_NOISE_STD = np.array([1e-9, 1e-9, 1e-9]) ** 0.5  # rad/s, per-axis gyroscope noise std dev

# Approximate control-loop settling time constant (about 5.8 s), used only to
# shape the transient-to-periodic envelope below, not as a literal
# state-space simulation.
CONTROL_TAU = 1.0 / 0.172322782981470  # s


def nominal_window(seq_length: int, n_windows: int, cycles_per_window: float = 1.5,
                    axis: int = 0, seed: int = 42, value_range=(0.0, 1.0)) -> np.ndarray:
    """
    Generate `n_windows` nominal (fault-free) telemetry windows of length
    `seq_length`, one satellite angular-velocity axis at a time, normalized
    to `value_range` (min-max scaling, matching how the real dataset windows
    are prepared) so real and synthetic-nominal windows are directly
    comparable and overlayable.

    Returns an (n_windows, seq_length) float32 array.
    """
    rng = np.random.default_rng(seed)
    # Time axis spanning `cycles_per_window` orbital periods, and the
    # corresponding angular frequency of the tracking oscillation.
    t = np.linspace(0.0, cycles_per_window * ORBIT_T, seq_length)
    omega = 2 * math.pi * cycles_per_window / (cycles_per_window * ORBIT_T)

    out = np.empty((n_windows, seq_length), dtype=np.float32)
    for i in range(n_windows):
        # Randomize the oscillation phase and the initial transient amplitude
        # per window so that generated windows are not identical.
        phase = rng.uniform(0, 2 * math.pi)
        transient_amp = rng.uniform(0.3, 1.0)  # how far from steady-state it starts
        envelope = 1.0 - transient_amp * np.exp(-t / CONTROL_TAU)

        steady_amp = ORBIT_N  # rad/s, nominal tracking-rate amplitude
        signal = steady_amp * envelope * np.sin(omega * t + phase)

        # Add representative sensor bias and noise for this axis.
        bias = GYRO_BIAS[axis % 3]
        noise = rng.normal(0.0, GYRO_NOISE_STD[axis % 3], seq_length)
        signal = signal + bias + noise

        out[i] = signal.astype(np.float32)

    # Min-max normalize each window independently to value_range, matching
    # how the real dataset's windows are already scaled.
    lo, hi = value_range
    w_min = out.min(axis=1, keepdims=True)
    w_max = out.max(axis=1, keepdims=True)
    span = np.clip(w_max - w_min, 1e-8, None)
    out = (out - w_min) / span * (hi - lo) + lo
    return out.astype(np.float32)


if __name__ == "__main__":
    # Quick standalone preview: generate a handful of nominal windows and
    # plot them to visually check the shape of the signal.
    import matplotlib.pyplot as plt
    windows = nominal_window(seq_length=250, n_windows=4, seed=0)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for i, ax in enumerate(axes.flat):
        ax.plot(windows[i])
        ax.set_title(f"Nominal baseline sample {i}")
        ax.grid(True)
    plt.tight_layout()
    out_path = "PhysicalSimulator_V3_Preview.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved preview to {out_path}")
    print(f"Orbital rate n = {ORBIT_N:.6e} rad/s | Orbital period T = {ORBIT_T:.1f} s")
