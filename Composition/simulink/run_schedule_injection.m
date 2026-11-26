function run_schedule_injection(io_file, out_file)
%RUN_SCHEDULE_INJECTION Closed-loop injection of scheduled faults of a frozen stream.
%
%   run_schedule_injection(io_file, out_file) reads io_file, written by
%   frozen_generator/schedule_injection.py (one row per fault: unit shape of
%   250 values with its onset step, interval lo-hi on the 10000-sample grid,
%   magnitude kmag relative to the nominal range, axis, loop flag), and
%   simulates sat_model\provapertesi_injm.slx once per fault, in replacement
%   mode when rep = 1 (measured rate on the interval = nominal level over the
%   20 samples before the interval + fault) or additive mode when rep = 0.
%   The amplitude is kmag times the 0.5-99.5 percentile range of the nominal
%   measured rate on the axis (cached nominal run injm_nominal.mat of
%   run_sat_injection_meas.m). For every fault the measured rate, the
%   gyroscope output and the true rate are stored, together with:
%     f_check   largest difference between the measured rate on the interval
%               and the expected signal (level + fault, or gyroscope rate +
%               fault in additive mode), in rad/s
%     f_rel     f_check divided by the nominal range
%     A_visible largest excursion of the measured rate from the nominal
%               median inside the interval, in nominal ranges
%     dw_true   largest deviation of the true rate from the nominal run, in
%               nominal ranges (effect of the closed loop on the dynamics)
%     diverged  true when the simulation stops on a non-finite state

here = fileparts(mfilename('fullpath'));
sat_dir = fullfile(here, 'sat_model');
model = 'provapertesi_injm';
addpath(here);
S = load(io_file);
old = cd(sat_dir);
restore = onCleanup(@() cd(old));
evalin('base', 'sat_injection_init');
L = evalin('base', 'inj_n');
Tw = evalin('base', 'inj_Tw');
N = load(fullfile(sat_dir, 'injm_nominal.mat'));
m = size(S.shape, 1);
wm = nan(L, m); wg = nan(L, m); w_true = nan(L, m); wm_nom = nan(L, m);
f_check = nan(1, m); f_rel = nan(1, m); A_visible = nan(1, m); dw_true = nan(1, m);
diverged = false(1, m); t_sim = nan(1, m); amp = nan(1, m); r_nom = nan(1, m); level = nan(1, m);
for i = 1:m
    ax = S.axis(i);
    lo = S.lo(i);
    hi = S.hi(i);
    x_nom = N.wm_nom(:, ax);
    r_nom(i) = prctile(x_nom, 99.5) - prctile(x_nom, 0.5);
    amp(i) = S.kmag(i) * r_nom(i);
    wm_nom(:, i) = x_nom;
    e = zeros(1, 3);
    e(ax) = 1;
    assignin('base', 'inj_e', e);
    assignin('base', 'inj_t0', lo * Tw);
    assignin('base', 'inj_t1', hi * Tw);
    assignin('base', 'inj_shape', S.shape(i, :));
    assignin('base', 'inj_amp', amp(i));
    level(i) = median(x_nom(max(lo - 19, 1):lo));
    assignin('base', 'inj_level', level(i) * S.rep);
    assignin('base', 'inj_rep', S.rep);
    assignin('base', 'inj_loop', S.loop);
    load_system(model);
    tic;
    try
        res = sim(model);
    catch err
        close_system(model, 0);
        diverged(i) = true;
        t_sim(i) = toc;
        fprintf('fault %d of %d: simulation stopped (%s)\n', i, m, err.message);
        continue
    end
    t_sim(i) = toc;
    close_system(model, 0);
    wm(:, i) = res.inj_wm(1:L, ax);
    wg(:, i) = res.inj_wg(1:L, ax);
    w_true(:, i) = res.inj_w(1:L, ax);
    in = false(L, 1);
    in(lo + 1:hi + 1) = true;
    u = ((0:L - 1)' * Tw - lo * Tw) / max((hi - lo) * Tw, 0.1);
    f_exp = zeros(L, 1);
    f_exp(in) = amp(i) * interp1(linspace(0, 1, 250), S.shape(i, :), min(max(u(in), 0), 1));
    if S.rep
        f_check(i) = max(abs(wm(in, i) - level(i) - f_exp(in)));
    else
        f_check(i) = max(abs(wm(in, i) - wg(in, i) - f_exp(in)));
    end
    f_rel(i) = f_check(i) / r_nom(i);
    A_visible(i) = max(abs(wm(in, i) - median(x_nom))) / r_nom(i);
    dw_true(i) = max(abs(w_true(:, i) - N.w_nom(:, ax))) / r_nom(i);
    fprintf('fault %d of %d, axis %d, interval %d-%d, magnitude %.3g x nominal range: sim %.1f s, injected vs expected %.3g (%.3g of the amplitude), visible %.3g, true rate %.3g\n', ...
        i, m, ax, lo, hi, S.kmag(i), t_sim(i), f_check(i), f_rel(i), A_visible(i), dw_true(i));
    save(out_file, 'wm', 'wg', 'w_true', 'wm_nom', 'f_check', 'f_rel', 'A_visible', 'dw_true', 'diverged', ...
        't_sim', 'amp', 'r_nom', 'level', 'Tw');
end
save(out_file, 'wm', 'wg', 'w_true', 'wm_nom', 'f_check', 'f_rel', 'A_visible', 'dw_true', 'diverged', ...
    't_sim', 'amp', 'r_nom', 'level', 'Tw');
end
