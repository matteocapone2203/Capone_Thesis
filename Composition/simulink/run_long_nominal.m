function run_long_nominal(n_orbits, seed, out_mat)
%RUN_LONG_NOMINAL Long nominal run of the satellite model.
%
%   run_long_nominal(n_orbits, seed, out_mat) simulates the copy of the
%   satellite model in sat_model\provapertesi.slx over n_orbits orbital
%   periods, with the initialization of longrun_init.m and the sensor draws
%   fixed by seed, and saves to out_mat:
%     t       time [s], fixed step 0.1 s
%     w       body angular velocity (samples x 3), the signal of the
%             nominal baseline export
%     w_est   its estimate (samples x 3)
%     T_orb   orbital period [s]
%     t_sim   wall-clock time of the simulation [s]
%   The model is only loaded and simulated, never saved.

here = fileparts(mfilename('fullpath'));
sat_dir = fullfile(here, 'sat_model');
old = cd(sat_dir);
restore = onCleanup(@() cd(old));
assignin('base', 'lr_orbits', n_orbits);
assignin('base', 'lr_seed', seed);
evalin('base', 'longrun_init');
T_orb = evalin('base', 'orbit.T');
model = 'provapertesi';
load_system(fullfile(sat_dir, [model '.slx']));
fprintf('%s start: %d orbits (%.0f s), seed %d\n', datestr(now, 31), n_orbits, n_orbits * T_orb, seed);
tic;
res = sim(model);
t_sim = toc;
t = res.t;
w = res.w;
w_est = res.w_est;
close_system(model, 0);
save(out_mat, 't', 'w', 'w_est', 'T_orb', 't_sim', 'seed', '-v7');
fprintf('%s end: %d samples, t_final %.1f s, wall clock %.0f s (%.1fx real time)\n', ...
    datestr(now, 31), numel(t), t(end), t_sim, t(end) / t_sim);
end
