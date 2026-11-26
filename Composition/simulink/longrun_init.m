% longrun_init.m
%
% Initialization of the satellite model for the long nominal runs
% (run_long_nominal.m). The assignments are those of ExportBaseline_V3.m
% (DataModel, gyroscope noise variance scaled by 10000, tracking control
% mode, LVLH reference, fixed step 0.1 s), with two differences:
%   - the sensor misalignment angles and the two sensor biases, drawn by
%     DataModel after rng("shuffle"), are drawn again from the same
%     distributions with the fixed seed lr_seed, so that a run can be
%     repeated;
%   - the simulation covers lr_orbits orbital periods.
% lr_seed and lr_orbits are base-workspace variables set by the caller.
% The script runs in the base workspace from the folder sat_model.

addpath('functionsTesi');
addpath('subsystemsTesi');
DataModel;

rng(lr_seed);
am = -0.0001;
bm = 0.0001;
sens.theta = am + (bm-am)*rand();
sens.psi = am + (bm-am)*rand();
sens.phi = am + (bm-am)*rand();
a = -3.99971*1e-5;
b = 3.99971*1e-5;
sens.bias = [a + (b-a)*rand(); a + (b-a)*rand()];
clear am bm a b

sens.gyro_noise = sens.gyro_noise * 10000;
contol_type = control.control_options(3);
r_hat = orbit.r0 / norm(orbit.r0);
h_vect = cross(orbit.r0, orbit.v0);
h_hat = h_vect / norm(h_vect);
th_hat = cross(h_hat, r_hat);
LVLH_0 = [th_hat, -h_hat, -r_hat];
A0 = LVLH_0';
w0 = [0; 0; orbit.n];

sm.t_initial = 0;
sm.t_final = lr_orbits * orbit.T;
sm.step_size = 0.1;
