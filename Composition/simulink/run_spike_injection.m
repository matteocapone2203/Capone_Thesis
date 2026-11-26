function R = run_spike_injection(kmag, axis, loop, out_png)
%RUN_SPIKE_INJECTION Generated Spikes fault on the measured angular rate of the satellite model.
%
%   R = run_spike_injection(kmag, axis, loop, out_png) reads the inputs
%   written by ../exp23_spike_injection.py (seg_Spikes_inj.mat: generated
%   impulse shape, interval on the 10000-sample window, paired real window)
%   and simulates sat_model\provapertesi_injm.slx (build_sat_injection_meas.m)
%   over one window:
%     - shape: the generated segment minus its first value, divided by its
%       largest absolute deviation (250 values);
%     - interval: the native interval of the paired NASA window mapped to
%       the 10000-sample grid (40x, as the windows are upsampled on loading);
%     - magnitude: inj_amp = kmag * r_nom, r_nom the 0.5-99.5 percentile
%       range of the nominal measured rate on the axis over the window;
%     - additive mode: w_meas + f;
%     - loop = 1: the attitude control reads the faulted rate (closed loop);
%       loop = 0: the fault stays on the telemetry. A closed-loop run that
%       stops on a non-finite state returns R.diverged = true and the time
%       of the stop in R.t_stop.
%   The nominal run is read from sat_model\injm_nominal.mat, written by
%   run_sat_injection_meas.m. The figure compares the measured and true rates
%   with the nominal ones and the faulted measured rate, normalized as the
%   dataset windows, with the paired real Spikes window.

if nargin < 1 || isempty(kmag)
    kmag = 1;
end
if nargin < 2 || isempty(axis)
    axis = 1;
end
if nargin < 3 || isempty(loop)
    loop = 1;
end
if nargin < 4
    out_png = '';
end
here = fileparts(mfilename('fullpath'));
sat_dir = fullfile(here, 'sat_model');
model = 'provapertesi_injm';
addpath(here);
if ~isempty(out_png) && ~java.io.File(out_png).isAbsolute()
    out_png = fullfile(pwd, out_png);
end
S = load(fullfile(here, 'seg_Spikes_inj.mat'));
N = load(fullfile(sat_dir, 'injm_nominal.mat'));
old = cd(sat_dir);
restore = onCleanup(@() cd(old));
evalin('base', 'sat_injection_init');
L = evalin('base', 'inj_n');
Tw = evalin('base', 'inj_Tw');
load_system(model);

lo = S.lo;
hi = S.hi;
shape = S.shape(:)';
x_nom = N.wm_nom(:, axis);
r_nom = prctile(x_nom, 99.5) - prctile(x_nom, 0.5);
e = zeros(1, 3);
e(axis) = 1;
assignin('base', 'inj_e', e);
assignin('base', 'inj_t0', lo * Tw);
assignin('base', 'inj_t1', hi * Tw);
assignin('base', 'inj_shape', shape);
assignin('base', 'inj_amp', kmag * r_nom);
assignin('base', 'inj_level', 0);
assignin('base', 'inj_rep', 0);
assignin('base', 'inj_loop', loop);
tic;
try
    res = sim(model);
catch err
    close_system(model, 0);
    tok = regexp(err.message, 'at time ([0-9.eE+-]+)', 'tokens', 'once');
    if isempty(tok)
        rethrow(err);
    end
    R = struct('kmag', kmag, 'axis', axis, 'loop', loop, 'lo', lo, 'hi', hi, 'r_nom', r_nom, ...
        'diverged', true, 't_stop', str2double(tok{1}));
    fprintf('Spikes, axis %d, loop %d, magnitude %.3g x nominal range %.3g rad/s: interval %.0f-%.0f s, simulation stopped at %.1f s (non-finite state)\n', ...
        axis, loop, kmag, r_nom, lo * Tw, hi * Tw, R.t_stop);
    return;
end
t_sim = toc;
close_system(model, 0);

wm = res.inj_wm(1:L, axis);
wg = res.inj_wg(1:L, axis);
w = res.inj_w(1:L, :);
in = false(L, 1);
in(lo + 1:hi + 1) = true;
u = ((0:L - 1)' * Tw - lo * Tw) / ((hi - lo) * Tw);
f_expected = zeros(L, 1);
f_expected(in) = kmag * r_nom * interp1(linspace(0, 1, numel(shape)), shape, min(max(u(in), 0), 1));
R = struct('kmag', kmag, 'axis', axis, 'loop', loop, 'lo', lo, 'hi', hi, 'r_nom', r_nom, 't_sim', t_sim, ...
    'diverged', false);
R.f_check = max(abs(wm(in) - wg(in) - f_expected(in)));
R.outside = max(abs(wm(~in) - x_nom(~in))) / r_nom;
R.dw_true = max(abs(w(:, axis) - N.w_nom(:, axis))) / r_nom;
R.wm = wm; R.w = w;
z = (wm - min(wm)) / max(max(wm) - min(wm), 1e-12);
R.z = z;
fprintf('Spikes, axis %d, loop %d, magnitude %.3g x nominal range %.3g rad/s, interval %d-%d, sim %.1f s\n', ...
    axis, loop, kmag, r_nom, lo, hi, t_sim);
fprintf('  injected signal vs expected fault: %.3g rad/s\n', R.f_check);
fprintf('  measured rate outside the interval vs nominal: %.3g x nominal range\n', R.outside);
fprintf('  true rate deviation from nominal: %.3g x nominal range\n', R.dw_true);

if ~isempty(out_png)
    t = (0:L - 1)' * Tw;
    zoom = max(1, lo - 300):min(L, hi + 300);
    lt = {'telemetry only', 'closed loop'};
    f = figure('Visible', 'off', 'Position', [100 100 1100 1150]);
    subplot(4, 1, 1);
    plot(t, wm, 'Color', [0.75 0.22 0.17]);
    hold on;
    xline([lo hi] * Tw, ':', 'Color', [0.95 0.61 0.07]);
    ylabel('rad/s');
    xlabel('time [s]');
    title(sprintf('Measured angular rate, axis %d, with the Spikes fault (%s, magnitude %.3g x nominal range)', ...
        axis, lt{loop + 1}, kmag));
    subplot(4, 1, 2);
    plot(t(zoom), x_nom(zoom), 'Color', [0.6 0.6 0.6]);
    hold on;
    plot(t(zoom), wm(zoom), 'Color', [0.75 0.22 0.17]);
    xline([lo hi] * Tw, ':', 'Color', [0.95 0.61 0.07]);
    ylabel('rad/s');
    xlabel('time [s]');
    title('Detail around the fault: nominal measured rate (grey), faulted (red)');
    subplot(4, 1, 3);
    plot(t, N.w_nom(:, axis), 'Color', [0.6 0.6 0.6]);
    hold on;
    plot(t, w(:, axis), 'Color', [0.17 0.31 0.55]);
    xline([lo hi] * Tw, ':', 'Color', [0.95 0.61 0.07]);
    ylabel('rad/s');
    xlabel('time [s]');
    title('True angular rate of the dynamics: nominal (grey), with the fault on the measurement (blue)');
    subplot(4, 1, 4);
    real_up = interp1(linspace(0, 1, numel(S.real)), S.real(:), linspace(0, 1, L));
    plot(1:L, real_up, 'Color', [0.17 0.24 0.31]);
    hold on;
    plot(1:L, z, 'Color', [0.75 0.22 0.17]);
    ylim([-0.05 1.05]);
    xlabel('sample');
    title('Normalized as the dataset windows: paired real Spikes window (dark), faulted measured rate (red)');
    exportgraphics(f, out_png, 'Resolution', 110);
    close(f);
end
end
