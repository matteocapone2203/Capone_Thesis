function R = run_sat_injection_meas(cls, k, axis, mode, kmag, out_png, loop)
%RUN_SAT_INJECTION_MEAS Fault on the measured angular rate, in physical units, closed loop.
%
%   R = run_sat_injection_meas(cls, k, axis, mode, kmag) takes window k
%   (1-based) of the prepared inputs msio_<cls>.mat and its paired bank
%   window (../cache/bank_<cls>_v5.csv) and simulates
%   sat_model\provapertesi_injm.slx (build_sat_injection_meas.m) over one
%   window:
%     - shape: the generated slow part on the interval [lo, hi] of the
%       paired window, minus its first value, divided by its largest
%       absolute deviation (250 values);
%     - magnitude: inj_amp = kmag * r_nom, where r_nom is the 0.5-99.5
%       percentile range of the nominal measured rate on the axis over the
%       window, so kmag is the ratio between the fault excursion and the
%       nominal range (the quantity A/r_nom of mag_study.py);
%     - mode: 'add' (w_meas + f) or 'replace' (median nominal rate + f).
%   The faulted measured rate is normalized as the dataset (minimum to zero,
%   range ptp of the paired window) and also passed through the acquisition
%   chain of the paired window (tc_chain.slx, run_tc_chain.m).
%   With k = 0 only the nominal run is made and cached in
%   sat_model\injm_nominal.mat.
%   run_sat_injection_meas(..., out_png) also saves a figure, and
%   run_sat_injection_meas(..., out_png, loop) selects whether the attitude
%   control reads the faulted rate (loop = 1, default, closed loop) or the
%   gyroscope output (loop = 0, fault on the telemetry only). A closed-loop
%   run that stops on a non-finite state returns R.diverged = true and the
%   time of the stop in R.t_stop.

if nargin < 3 || isempty(axis)
    axis = 1;
end
if nargin < 6
    out_png = '';
end
if nargin < 7
    loop = 1;
end
here = fileparts(mfilename('fullpath'));
sat_dir = fullfile(here, 'sat_model');
model = 'provapertesi_injm';
addpath(here);
if ~exist(fullfile(sat_dir, [model '.slx']), 'file')
    build_sat_injection_meas(model);
end
old = cd(sat_dir);
restore = onCleanup(@() cd(old));
evalin('base', 'sat_injection_init');
L = evalin('base', 'inj_n');
Tw = evalin('base', 'inj_Tw');
load_system(model);

nom_file = fullfile(sat_dir, 'injm_nominal.mat');
if ~exist(nom_file, 'file')
    set_fault([1 0 0], 2 * L * Tw, 3 * L * Tw, zeros(1, 250), 0, 0, 0, 1);
    tic;
    res = sim(model);
    fprintf('nominal run: %.1f s\n', toc);
    wm_nom = res.inj_wm(1:L, :);
    w_nom = res.inj_w(1:L, :);
    save(nom_file, 'wm_nom', 'w_nom', 'Tw');
end
N = load(nom_file);
R = struct('nominal', N);
if k == 0
    close_system(model, 0);
    return
end

S = load(fullfile(here, ['msio_' cls '.mat']));
B = readtable(fullfile(here, '..', 'cache', ['bank_' cls '_v5.csv']));
b = B(S.pairs(k) + 1, :);
lo = b.lo;
hi = b.hi;
seg = S.slow(k, lo + 1:hi + 1);
if numel(seg) > 1
    seg = interp1(linspace(0, 1, numel(seg)), seg, linspace(0, 1, 250));
else
    seg = repmat(seg, 1, 250);
end
shape = seg - seg(1);
if max(abs(shape)) > 1e-12
    shape = shape / max(abs(shape));
end
x_nom = N.wm_nom(:, axis);
r_nom = prctile(x_nom, 99.5) - prctile(x_nom, 0.5);
level = median(x_nom);
e = zeros(1, 3);
e(axis) = 1;
set_fault(e, lo * Tw, hi * Tw, shape, kmag * r_nom, level, double(strcmp(mode, 'replace')), loop);
R.cls = cls; R.k = k; R.axis = axis; R.mode = mode; R.kmag = kmag; R.loop = loop; R.lo = lo; R.hi = hi;
R.r_nom = r_nom; R.level = level; R.diverged = false;
tic;
try
    res = sim(model);
catch err
    close_system(model, 0);
    tok = regexp(err.message, 'at time ([0-9.eE+-]+)', 'tokens', 'once');
    if isempty(tok)
        rethrow(err);
    end
    R.diverged = true;
    R.t_stop = str2double(tok{1});
    fprintf('%s window %d axis %d (%s, loop %d, magnitude %.3g x nominal range %.3g rad/s): interval %.0f-%.0f s, simulation stopped at %.1f s (non-finite state)\n', ...
        cls, k, axis, mode, loop, kmag, r_nom, lo * Tw, hi * Tw, R.t_stop);
    return
end
t_sim = toc;
close_system(model, 0);

wm = res.inj_wm(1:L, axis);
wg = res.inj_wg(1:L, axis);
w = res.inj_w(1:L, :);
in = false(L, 1);
in(lo + 1:hi + 1) = true;
f_expected = zeros(L, 1);
u = ((0:L - 1)' * Tw - lo * Tw) / max((hi - lo) * Tw, 0.1);
f_expected(in) = kmag * r_nom * interp1(linspace(0, 1, 250), shape, min(max(u(in), 0), 1));
if strcmp(mode, 'replace')
    f_check = max(abs(wm(in) - (level + f_expected(in))));
else
    f_check = max(abs(wm(in) - wg(in) - f_expected(in)));
end

% Visible magnitude in the measured rate and effect on the true rate.
R.t_sim = t_sim;
R.wm = wm; R.wg = wg; R.w = w; R.wm_nom = x_nom; R.w_nom = N.w_nom;
R.f_check = f_check;
R.A_visible = max(abs(wm(in) - median(x_nom))) / r_nom;
R.dw_true = max(abs(w(:, axis) - N.w_nom(:, axis))) / r_nom;
z = wm' - min(wm);
z = z / max(max(wm) - min(wm), 1e-12) * S.ptp(k);
R.out_plain = z;
tmp_in = [tempname '.mat'];
tmp_out = [tempname '.mat'];
slow = z; imp = S.imp(k, :); par = S.par(k, :); ptp = S.ptp(k); pairs = S.pairs(k); %#ok<NASGU>
save(tmp_in, 'slow', 'imp', 'par', 'ptp', 'pairs', '-v7');
run_tc_chain(tmp_in, tmp_out);
O = load(tmp_out);
delete(tmp_in); delete(tmp_out);
R.out_chain = O.out;
fprintf('%s window %d axis %d (%s, loop %d, magnitude %.3g x nominal range %.3g rad/s): interval %d-%d, sim %.1f s\n', ...
    cls, k, axis, mode, loop, kmag, r_nom, lo, hi, t_sim);
fprintf('  injected signal vs expected fault: %.3g\n', f_check);
fprintf('  visible excursion of the measured rate: %.3g x nominal range; true rate deviation: %.3g x nominal range\n', ...
    R.A_visible, R.dw_true);

if ~isempty(out_png)
    t = (0:L - 1)' * Tw;
    f = figure('Visible', 'off', 'Position', [100 100 1100 950]);
    subplot(4, 1, 1);
    shade(lo * Tw, hi * Tw, [x_nom; wm]);
    hold on;
    plot(t, x_nom, 'Color', [0.6 0.6 0.6]);
    plot(t, wm, 'Color', [0.75 0.22 0.17]);
    ylabel('rad/s');
    lt = {'telemetry only', 'closed loop'};
    title(sprintf('Measured angular rate, axis %d: nominal (grey), %s fault, %s (red), magnitude %.3g x nominal range', axis, mode, lt{loop + 1}, kmag));
    subplot(4, 1, 2);
    shade(lo * Tw, hi * Tw, [N.w_nom(:, axis); w(:, axis)]);
    hold on;
    plot(t, N.w_nom(:, axis), 'Color', [0.6 0.6 0.6]);
    plot(t, w(:, axis), 'Color', [0.17 0.31 0.55]);
    ylabel('rad/s');
    title('True angular rate of the dynamics: nominal (grey), with the fault on the measurement (blue)');
    subplot(4, 1, 3);
    plot(t, z, 'Color', [0.75 0.22 0.17]);
    title('Faulted measured rate normalized as the dataset windows');
    subplot(4, 1, 4);
    plot(t, O.out, 'Color', [0.75 0.22 0.17]);
    title('After the acquisition chain of the paired window (tc\_chain.slx)');
    xlabel('time [s]');
    exportgraphics(f, out_png, 'Resolution', 90);
    close(f);
end
end


function set_fault(e, t0, t1, shape, amp, level, rep, loop)
assignin('base', 'inj_e', e);
assignin('base', 'inj_t0', t0);
assignin('base', 'inj_t1', t1);
assignin('base', 'inj_shape', shape);
assignin('base', 'inj_amp', amp);
assignin('base', 'inj_level', level);
assignin('base', 'inj_rep', rep);
assignin('base', 'inj_loop', loop);
end


function shade(a, b, y)
lim = [min(y), max(y)];
if lim(2) - lim(1) < 1e-12
    lim = lim + [-1 1];
end
patch([a b b a], [lim(1) lim(1) lim(2) lim(2)], [0.95 0.61 0.07], 'FaceAlpha', 0.2, 'EdgeColor', 'none');
end
