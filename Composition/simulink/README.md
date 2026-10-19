# Simulink models of the composition

This folder holds the Simulink model of the telemetry acquisition chain (`tc_chain.slx`), the model of the fault injection in the satellite (`sat_model/provapertesi_injm.slx`) and the MATLAB scripts that build and run them. The satellite model `sat_model/provapertesi.slx` is a copy of `Simulink_Model/provapertesi.slx` and is not modified by any script.

## Files

| File | Role |
|---|---|
| `build_tc_chain.m` | Builds `tc_chain.slx` from standard Simulink blocks. |
| `tc_prepare.m` | Inputs of the chain from generated segments and from the parameter bank of the class (MATLAB only). |
| `tc_prepare_sat.m` | As `tc_prepare.m`, with the satellite dynamics of `../../MatlabBaseline_Pointing_V3.mat` as background outside the interval. |
| `run_tc_chain.m` | Simulates `tc_chain` once per window and applies the dataset normalization. |
| `run_set.m` | Runs `run_tc_chain` on every input file of `set/` (inputs written by `../exp15_simulink_set.py`). |
| `demo_one_window.m` | Simulates one prepared window and plots it before and after the chain. |
| `build_sat_injection_meas.m` | Builds `sat_model/provapertesi_injm.slx`: the satellite model with a fault injected on the measured angular rate. |
| `sat_injection_init.m` | Initialization of the satellite model for the injection runs. |
| `run_sat_injection_meas.m` | Injects one generated fault, in physical units, with the control reading either the faulted or the fault-free rate. |
| `closed_loop_batch.m` | Closed-loop runs over the fault magnitudes of the real windows. |
| `../cache/bank_<class>_v5.csv` | Parameter bank of the real windows of a class (written by `../tc_bank.py`, not included). |

## Acquisition chain

The chain takes the slow composite of a window (the generated segment stretched on the anomalous interval, with the background outside it) and adds what the acquisition adds to a real telemetry channel: correlated noise, a periodic component, two-sided toggles, isolated impulses and quantization, all with the parameters fitted on the paired real window. The output is then normalized as the dataset windows.

Usage, from this folder:

```matlab
build_tc_chain();                       % once, creates tc_chain.slx
% seg_Anomalies.mat holds the generated segments, variable segs (P x 250)
tc_prepare('../cache/bank_Anomalies_v5.csv', 'seg_Anomalies.mat', 'mio_Anomalies.mat', 400, 0);
run_tc_chain('mio_Anomalies.mat', 'mout_Anomalies.mat');   % variable out (400 x 10000)
```

The sixth argument of `tc_prepare` is optional: a list of bank rows (0-based) excluded from the pairing, for instance the reference windows of the evaluation.

## Fault injection in the satellite model

`build_sat_injection_meas()` copies the satellite model and inserts, between the gyroscope output and the measured rate read by the rest of the model, a subsystem that adds the generated fault shape on one axis inside a time interval. With `inj_loop = 1` the attitude control reads the faulted rate (closed loop); with `inj_loop = 0` the fault stays on the telemetry only. The inputs come from `tc_prepare_sat.m` (`msio_<class>.mat`):

```matlab
build_sat_injection_meas();             % once, creates sat_model/provapertesi_injm.slx
R = run_sat_injection_meas('Anomalies', 1, 2, 'add', 2.19);
```

## Checks (seed 0, 400 windows per class)

Fréchet / ACF MAD / discriminative score / TSTR MAE against the same subset of real windows.

| Class | Python chain | Simulink, same inputs as Python | MATLAB-only path (`tc_prepare` + Simulink) |
|---|---|---|---|
| Anomalies | 0.0079 / 0.018 / 0.204 / 0.0050 | 0.0081 / 0.018 / 0.183 / 0.0051 | 0.0094 / 0.036 / 0.150 / 0.0023 |
| Rare_Events | 0.0306 / 0.081 / 0.092 / 0.0017 | 0.0308 / 0.082 / 0.083 / 0.0017 | 0.0297 / 0.048 / 0.142 / 0.0020 |
| Comm_Gaps | 0.0033 / 0.006 / 0.067 / 0.0045 | 0.0034 / 0.006 / 0.067 / 0.0046 | 0.0027 / 0.009 / 0.054 / 0.0014 |

- Second column: inputs written by `sim_validate.py <class> export` (`io_<class>.mat`), compared with `sim_validate.py <class> compare`.
- Third column: segments exported by `sim_matlab_check.py <class> export` (`seg_<class>.mat`, with the reference windows to exclude), compared with `sim_matlab_check.py <class> compare`.
- The differences are within the variability between seeds, since MATLAB and numpy draw different random streams. The six-seed means of the Python chain are 0.174 (Anomalies), 0.147 (Rare_Events) and 0.071 (Comm_Gaps) for the discriminative score.
