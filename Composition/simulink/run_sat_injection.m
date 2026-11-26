function R = run_sat_injection(cls, k, axis, mode, out_png)
%RUN_SAT_INJECTION Inject one generated fault into the satellite model with blocks.
%
%   R = run_sat_injection(cls, k) takes window k (1-based) of the prepared
%   inputs msio_<cls>.mat (tc_prepare_sat.m) and the paired bank window
%   (../cache/bank_<cls>_v5.csv), sets the inj_* and tc_* variables of
%   sat_model\provapertesi_inj.slx (build_sat_injection.m) and simulates
%   the satellite model once over one window:
%     - background: the logged angular rate of the satellite, axis
%       axis (default 1), mapped on each side of the interval to the linear
%       side fit of the paired window plus the detrended rate scaled to the
%       spread of that window (the same map as tc_prepare_sat.m);
%     - fault: the generated segment, resampled to 250 values, read by the
%       lookup table on the interval [lo, hi] of the paired window; mode is
%       'replace' (default) or 'add';
%     - acquisition chain: the texture parameters of the paired window.
%   The output is normalized as the dataset (minimum to zero, range ptp).
%
%   The same window is also produced by the script path: the composite is
%   built in MATLAB from the same angular rate and run through tc_chain.slx
%   (run_tc_chain.m). R holds both outputs and their differences.
%   run_sat_injection(..., out_png) also saves a figure.
%
%   The nominal angular rate of the window is simulated once and cached in
%   sat_model\inj_nominal.mat; the injection acts on the logged channel only,
%   so the trajectory of every faulted run is the nominal one (checked in
%   R.dw_nominal).

if nargin < 3 || isempty(axis)
    axis = 1;
end
if nargin < 4 || isempty(mode)
    mode = 'replace';
end
if nargin < 5
    out_png = '';
end
here = fileparts(mfilename('fullpath'));
sat_dir = fullfile(here, 'sat_model');
model = 'provapertesi_inj';
addpath(here);
if ~exist(fullfile(sat_dir, [model '.slx']), 'file')
    build_sat_injection(model);
end
old = cd(sat_dir);
restore = onCleanup(@() cd(old));
evalin('base', 'sat_injection_init');
L = evalin('base', 'inj_n');
Tw = evalin('base', 'inj_Tw');
load_system(model);

% Nominal angular rate at the window sample time.
nom_file = fullfile(sat_dir, 'inj_nominal.mat');
if ~exist(nom_file, 'file')
    set_neutral(L, Tw);
    tic;
    res = sim(model);
    fprintf('nominal run: %.1f s\n', toc);
    w_nom = res.inj_w(1:L, :);
    save(nom_file, 'w_nom', 'Tw');
end
N = load(nom_file);
w_nom = N.w_nom;

% Paired window and its parameters.
S = load(fullfile(here, ['msio_' cls '.mat']));
B = readtable(fullfile(here, '..', 'cache', ['bank_' cls '_v5.csv']));
b = B(S.pairs(k) + 1, :);
lo = b.lo;
hi = b.hi;
dur = hi - lo + 1;
x = w_nom(:, axis)';

% Fault segment: 250 values of the generated slow part on the interval.
seg = S.slow(k, lo + 1:hi + 1);
if dur > 1
    seg = interp1(linspace(0, 1, dur), seg, linspace(0, 1, 250));
else
    seg = repmat(seg, 1, 250);
end

% Side maps c0 + c1*k + g*w(k) and the composite of the script path.
slow_ref = S.slow(k, :);
if dur > 1
    slow_ref(lo + 1:hi + 1) = interp1(linspace(0, 1, 250), seg, linspace(0, 1, dur));
end
sides = {'l', 1:lo, 0; 'r', hi + 2:L, hi + 1};
cpar = zeros(2, 3);
for s = 1:2
    idx = sides{s, 2};
    kk = idx - 1;
    m = numel(idx);
    level = b.([sides{s, 1} '_level']);
    if m >= 4 && isfinite(level)
        slope = b.([sides{s, 1} '_slope']);
        dev = b.([sides{s, 1} '_dev']);
        pq = polyfit(kk, x(idx), 1);
        r = x(idx) - polyval(pq, kk);
        sd = std(r, 1);
        g = 0;
        if sd > 1e-12
            g = dev / sd;
        end
        c1 = slope - g * pq(1);
        c0 = level - slope * sides{s, 3} - g * pq(2);
        slow_ref(idx) = c0 + c1 * kk + g * x(idx);
    elseif m >= 2
        pq = polyfit(kk, S.slow(k, idx), 1);
        c0 = pq(2); c1 = pq(1); g = 0;
    elseif m == 1
        c0 = S.slow(k, idx); c1 = 0; g = 0;
    else
        c0 = 0; c1 = 0; g = 0;
    end
    cpar(s, :) = [c0, c1, g];
end

% Block path.
assignin('base', 'inj_axis', axis);
assignin('base', 'inj_lo', lo);
assignin('base', 'inj_t0', lo * Tw);
assignin('base', 'inj_t1', hi * Tw);
assignin('base', 'inj_seg', seg);
assignin('base', 'inj_add', double(strcmp(mode, 'add')));
for s = 1:2
    c = sides{s, 1};
    assignin('base', ['inj_c0_' c], cpar(s, 1));
    assignin('base', ['inj_c1_' c], cpar(s, 2));
    assignin('base', ['inj_g_' c], cpar(s, 3));
end
set_texture(S.par(k, :), S.imp(k, :), L, Tw);
tic;
res = sim(model);
t_sim = toc;
y = res.inj_out(1:L)';
z = normalize_ptp(y, S.ptp(k));

% Script path on the same angular rate.
tmp_in = [tempname '.mat'];
tmp_out = [tempname '.mat'];
slow = slow_ref; imp = S.imp(k, :); par = S.par(k, :); ptp = S.ptp(k); pairs = S.pairs(k); %#ok<NASGU>
save(tmp_in, 'slow', 'imp', 'par', 'ptp', 'pairs', '-v7');
run_tc_chain(tmp_in, tmp_out);
O = load(tmp_out);
delete(tmp_in); delete(tmp_out);

R = struct();
R.cls = cls; R.k = k; R.axis = axis; R.mode = mode; R.lo = lo; R.hi = hi;
R.t_sim = t_sim;
R.w = x;
R.bg = res.inj_bg(1:L)';
R.slow = res.inj_slow(1:L)';
R.out = z;
R.slow_ref = slow_ref;
R.out_ref = O.out;
R.dw_nominal = max(abs(res.inj_w(1:L, :) - w_nom), [], 'all');
R.dslow = max(abs(R.slow - slow_ref));
R.dslow_orig = max(abs(R.slow - S.slow(k, :)) .* ((0:L - 1) >= lo & (0:L - 1) <= hi));
R.dout = max(abs(z - O.out));
fprintf('%s window %d axis %d (%s): interval %d-%d, sim %.1f s\n', cls, k, axis, mode, lo, hi, t_sim);
fprintf('  open loop, max |w - w_nominal| = %.3g\n', R.dw_nominal);
fprintf('  composite, blocks vs script: %.3g (lookup vs original segment on the interval: %.3g)\n', R.dslow, R.dslow_orig);
fprintf('  output, blocks vs script: %.3g (range %.3g)\n', R.dout, S.ptp(k));
close_system(model, 0);

if ~isempty(out_png)
    t = (0:L - 1) * Tw;
    f = figure('Visible', 'off', 'Position', [100 100 1100 800]);
    subplot(3, 1, 1);
    plot(t, x, 'Color', [0.3 0.3 0.3]);
    ylabel('rad/s');
    title(sprintf('Satellite model: angular rate, axis %d (provapertesi\\_inj, nominal)', axis));
    subplot(3, 1, 2);
    patch_interval(lo * Tw, hi * Tw, R.slow);
    hold on;
    plot(t, R.bg, 'Color', [0.6 0.6 0.6]);
    plot(t, R.slow, 'Color', [0.75 0.22 0.17]);
    title('Fault injection block: background (grey) and injected signal, interval shaded');
    subplot(3, 1, 3);
    plot(t, R.out_ref, 'Color', [0.6 0.6 0.6], 'LineWidth', 1.5);
    hold on;
    plot(t, z, 'Color', [0.75 0.22 0.17], 'LineWidth', 0.5);
    title(sprintf('After the acquisition chain, normalized: blocks (red), script path (grey); max diff %.2g', R.dout));
    xlabel('time [s]');
    exportgraphics(f, out_png, 'Resolution', 90);
    close(f);
end
end


function z = normalize_ptp(y, ptp)
z = y - min(y);
span = max(y) - min(y);
if span > 1e-12
    z = z / span * ptp;
end
end


function patch_interval(a, b, y)
lim = [min(y), max(y)];
if lim(2) - lim(1) < 1e-12
    lim = lim + [-1 1];
end
patch([a b b a], [lim(1) lim(1) lim(2) lim(2)], [0.95 0.61 0.07], 'FaceAlpha', 0.2, 'EdgeColor', 'none');
end


function set_texture(p, imp, L, Tw)
% Parameters of the acquisition chain, as in run_tc_chain.m, with the time in seconds.
names = {'sigma', 'phi', 'per_a', 'per_p', 'per_phase', 'rho_up', 'amp_up', 'lam_up', 'abs_up', 'lvl_up', ...
         'rho_dn', 'amp_dn', 'lam_dn', 'abs_dn', 'lvl_dn', 'q', 'qoff'};
for j = 1:numel(names)
    assignin('base', ['tc_' names{j}], p(j));
end
seed = p(end);
assignin('base', 'tc_n', L);
assignin('base', 'tc_imp', [(0:L - 1)' * Tw, imp(:)]);
assignin('base', 'tc_seed_noise', seed);
assignin('base', 'tc_seed_on_up', seed + 1);
assignin('base', 'tc_seed_hold_up', seed + 2);
assignin('base', 'tc_seed_on_dn', seed + 3);
assignin('base', 'tc_seed_hold_dn', seed + 4);
end


function set_neutral(L, Tw)
% Injection and chain switched off: interval after the end of the window, no texture.
assignin('base', 'inj_axis', 1);
assignin('base', 'inj_lo', L);
assignin('base', 'inj_t0', 2 * L * Tw);
assignin('base', 'inj_t1', 3 * L * Tw);
assignin('base', 'inj_seg', zeros(1, 250));
assignin('base', 'inj_add', 0);
for c = {'l', 'r'}
    assignin('base', ['inj_c0_' c{1}], 0);
    assignin('base', ['inj_c1_' c{1}], 0);
    assignin('base', ['inj_g_' c{1}], 1);
end
set_texture([0 0 0 1 0 0 0 1 0 0 0 0 1 0 0 0 0 1000], zeros(1, L), L, Tw);
end
