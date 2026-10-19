% sat_injection_init.m
%
% Initialization of the satellite model for the fault-injection runs
% (run_sat_injection_meas.m). The assignments are those of ExportBaseline_V3.m
% (DataModel, gyroscope noise variance scaled by 10000, tracking control
% mode, LVLH reference, fixed step 0.1 s); only the simulation length
% differs: one window of 10000 samples at the window sample time inj_Tw.
% The script runs in the base workspace from the folder sat_model.

addpath('functionsTesi');
addpath('subsystemsTesi');
DataModel;
sens.gyro_noise = sens.gyro_noise * 10000;
contol_type = control.control_options(3);
r_hat = orbit.r0 / norm(orbit.r0);
h_vect = cross(orbit.r0, orbit.v0);
h_hat = h_vect / norm(h_vect);
th_hat = cross(h_hat, r_hat);
LVLH_0 = [th_hat, -h_hat, -r_hat];
A0 = LVLH_0';
w0 = [0; 0; orbit.n];

% Window sample time: an integer multiple of the solver step, close to the
% 1.5 orbital periods per 10000 samples of the dataset windows.
sm.step_size = 0.1;
inj_n = 10000;
inj_Tw = 0.9;
sm.t_initial = 0;
sm.t_final = (inj_n - 1) * inj_Tw;
