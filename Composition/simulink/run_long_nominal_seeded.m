function run_long_nominal_seeded(n_orbits, seed, out_mat)
%RUN_LONG_NOMINAL_SEEDED Long nominal run with its own noise realization.
%
%   run_long_nominal_seeded(n_orbits, seed, out_mat) is run_long_nominal with
%   one difference: the seeds of the noise sources are fixed in the model, so
%   runs of run_long_nominal with different seeds share the same noise and
%   differ only in the sensor misalignment and biases. Here every noise seed
%   is shifted by (seed - 1) * 1000 in memory, so that seed 1 repeats the run
%   of run_long_nominal and any other seed draws different noise.
%   The model is only loaded and simulated, never saved. Saves to out_mat:
%     t       time [s], fixed step 0.1 s
%     w       body angular velocity (samples x 3)
%     w_est   its estimate (samples x 3)
%     T_orb   orbital period [s]
%     t_sim   wall-clock time of the simulation [s]
%     noise   noise blocks and their seeds used in the run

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
shift = (seed - 1) * 1000;
blocks = {[model '/Orbit Det/r error/noise/Random Number1'], 'Seed'
          [model '/Orbit Det/r error/noise/Random Number2'], 'Seed'
          [model '/Orbit Det/v error/noise/Simil Brown'], 'Seed'
          [model '/Orbit Det/v error/noise/White'], 'Seed'
          [model '/Star Sensor/Subsystem/Dir 1/Random Errors (noise)/White Noise'], 'Seed'
          [model '/Star Sensor/Subsystem/Dir 2/Random Errors (noise)/White Noise'], 'Seed'
          [model '/Star Sensor/Subsystem/Dir 3/Random Errors (noise)/White Noise'], 'Seed'
          [model '/Star Sensor/Subsystem/Dir 4/Random Errors (noise)/White Noise'], 'Seed'
          [model '/Star Sensor/Subsystem/Dir 5/Random Errors (noise)/White Noise'], 'Seed'
          [model '/Star Sensor/Three-axis Gyroscope'], 'g_seeds'};
noise = cell(size(blocks, 1), 2);
for i = 1:size(blocks, 1)
    value = str2num(get_param(blocks{i, 1}, blocks{i, 2})); %#ok<ST2NM>
    set_param(blocks{i, 1}, blocks{i, 2}, mat2str(value + shift));
    noise{i, 1} = blocks{i, 1};
    noise{i, 2} = get_param(blocks{i, 1}, blocks{i, 2});
    fprintf('%s = %s\n', noise{i, 1}, noise{i, 2});
end
fprintf('%s start: %d orbits (%.0f s), seed %d\n', datestr(now, 31), n_orbits, n_orbits * T_orb, seed);
tic;
res = sim(model);
t_sim = toc;
t = res.t;
w = res.w;
w_est = res.w_est;
close_system(model, 0);
save(out_mat, 't', 'w', 'w_est', 'T_orb', 't_sim', 'seed', 'noise', '-v7');
fprintf('%s end: %d samples, t_final %.1f s, wall clock %.0f s (%.1fx real time)\n', ...
    datestr(now, 31), numel(t), t(end), t_sim, t(end) / t_sim);
end
