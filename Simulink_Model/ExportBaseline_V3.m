% ExportBaseline_V3.m
%
% Exports the nominal (fault-free) attitude-pointing baseline of the
% Simulink model to disk.
%
% The script reproduces, with the same assignments in the same order, the
% "Inizialization" and "Simulation Pointing" sections of the main model
% script (main_tesi.mlx), runs provapertesi.slx once over a full orbital
% period and saves the logged signals:
%   MatlabBaseline_Pointing_V3.mat   t, w, w_est, alpha_pt, Mc_real
%   MatlabBaseline_Pointing_V3.csv   columns [t, w, w_est] (time, angular
%                                    velocity and its estimate)
% These files are the MATLAB/Simulink nominal baseline read by the Python
% pipeline in place of the parametric approximation.
%
% The script is standalone: neither main_tesi.mlx nor provapertesi.slx is
% modified. The model folder is the folder of this script; the outputs are
% written to its parent folder, next to the Scripts folder.

% Folder of the model: the helper functions and the subsystem libraries added
% to the path below are resolved relative to it.
cd(fileparts(mfilename('fullpath')));

clear
close all
clc

addpath("functionsTesi\")
addpath("subsystemsTesi\")
% Defines the parameter structures sat, sens, orbit, environment, control,
% act and sm (satellite, sensors, orbit, environment, control law, actuators
% and simulation settings).
DataModel;

% Local override, applied only in this export's workspace: the default
% gyroscope noise variance in DataModel.m produces a nominal (fault-free)
% angular velocity trace that is almost perfectly flat after the initial
% transient, since a correctly functioning pointing controller nulls out
% angular velocity error. That is physically accurate but yields an
% unrealistically featureless nominal baseline for the diffusion-model
% overlay pipeline. Scaling up the noise variance here (not in DataModel.m)
% adds measurement-noise texture to this baseline export only, leaving every
% other consumer of DataModel.m (main_tesi.mlx, provapertesi.slx run outside
% this script) unaffected.
sens.gyro_noise = sens.gyro_noise * 10000;

% Control mode: the third entry of control.control_options ("Tracking"). The
% model reads this variable through a string constant block to select the
% control mode (the variable name is spelled as in the model). The statement
% has no terminating semicolon, so the selected mode is echoed in the command
% window.
contol_type = control.control_options(3)

% Local vertical / local horizontal (LVLH) reference at the initial instant,
% built from the initial position and velocity: radial direction, orbit
% normal and along-track direction, combined into the axes X (along-track),
% Y (opposite to the orbit normal) and Z (nadir).
r_hat = orbit.r0 / norm(orbit.r0);
h_vect = cross(orbit.r0, orbit.v0);
h_hat = h_vect / norm(h_vect);
th_hat = cross(h_hat, r_hat);
X_aero = th_hat;
Y_aero = -h_hat;
Z_aero = -r_hat;
% Columns of LVLH_0 are the LVLH axes; A0 is its transpose. w0 holds the
% orbital mean motion on the third component.
LVLH_0 = [X_aero, Y_aero, Z_aero];
A0 = LVLH_0';
w0 = [0; 0; orbit.n];

% Simulation window: one orbital period with a fixed step of 0.1 s, equal to
% the sensor sample time sens.Ts.
sm.t_initial = 0;
sm.t_final = orbit.T;
sm.step_size = 0.1;
% Run the model and print the elapsed time.
tic
out = sim("provapertesi.slx");
toc

% Logged model outputs: time, angular velocity and its estimate, alpha_pt
% and Mc_real.
t = out.t;
w = out.w;
w_est = out.w_est;
alpha_pt = out.alpha_pt;
Mc_real = out.Mc_real;

% Export to the project folder: all signals to a .mat file, time and angular
% velocities to a .csv file.
out_dir = fileparts(pwd);
save(fullfile(out_dir, 'MatlabBaseline_Pointing_V3.mat'), 't', 'w', 'w_est', 'alpha_pt', 'Mc_real');
writematrix([t, w, w_est], fullfile(out_dir, 'MatlabBaseline_Pointing_V3.csv'));

fprintf('Baseline export complete: %d samples, t_final=%.1f s\n', numel(t), t(end));
