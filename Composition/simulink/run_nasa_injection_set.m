function run_nasa_injection_set(cls)
%RUN_NASA_INJECTION_SET Telemetry-only injection of several NASA windows in the satellite model.
%
%   run_nasa_injection_set(cls) reads io_ninj_<cls>.mat, written by
%   ../exp29_nasa_injection.py (one row per window: unit shape of 250
%   values, interval lo-hi on the 10000-sample grid, magnitude amp in rad/s,
%   axis), simulates sat_model\provapertesi_injm.slx once per window with the
%   fault on the measured angular rate only (inj_loop = 0, additive mode) and
%   writes the faulted measured rate on the axis of each window to
%   out_ninj_<cls>.mat (wm, 10000 x windows). The block settings are those of
%   run_nasa_injection.m.

here = fileparts(mfilename('fullpath'));
sat_dir = fullfile(here, 'sat_model');
model = 'provapertesi_injm';
addpath(here);
S = load(fullfile(here, ['io_ninj_' cls '.mat']));
old = cd(sat_dir);
restore = onCleanup(@() cd(old));
evalin('base', 'sat_injection_init');
L = evalin('base', 'inj_n');
Tw = evalin('base', 'inj_Tw');
load_system(model);
m = size(S.shape, 1);
wm = zeros(L, m);
for i = 1:m
    e = zeros(1, 3);
    e(S.axis(i)) = 1;
    assignin('base', 'inj_e', e);
    assignin('base', 'inj_t0', S.lo(i) * Tw);
    assignin('base', 'inj_t1', S.hi(i) * Tw);
    assignin('base', 'inj_shape', S.shape(i, :));
    assignin('base', 'inj_amp', S.amp(i));
    assignin('base', 'inj_level', 0);
    assignin('base', 'inj_rep', 0);
    assignin('base', 'inj_loop', 0);
    tic;
    res = sim(model);
    wm(:, i) = res.inj_wm(1:L, S.axis(i));
    fprintf('%s window %d of %d, axis %d, interval %d-%d, sim %.1f s\n', cls, i, m, S.axis(i), S.lo(i), S.hi(i), toc);
end
close_system(model, 0);
save(fullfile(here, ['out_ninj_' cls '.mat']), 'wm');
end
