function T = run_taxonomy_check(reuse)
%RUN_TAXONOMY_CHECK Labeling rules of the NASA pipeline on faults of known type.
%
%   T = run_taxonomy_check() injects canonical faults on the measured angular
%   rate (axis 1) of sat_model\provapertesi_injm.slx (build_sat_injection_meas.m)
%   in open loop, so that the fault stays on the telemetry and the dynamics
%   are those of the nominal run. The measured rate over one window (10000
%   samples) is treated as a NASA channel with one labeled interval, the
%   injection interval, and classified by the original rule
%   (..\relabel\nasa_taxonomy_original.m) and by the corrected rule
%   (..\relabel\nasa_taxonomy_relabel.m). The 250-sample windows of the
%   corrected pipeline (stride 100) are routed by ..\relabel\nasa_route_window.m:
%   a window overlapping the interval is visible when the routing assigns it
%   the fault class, and is counted as empty when the injected fault is below
%   10% of its amplitude over the whole window. A control case labels an
%   interval without injecting any fault.
%   Faults: level shift restored after the interval, level shift lasting to
%   the end of the window, linear drift, three isolated spikes, noise burst
%   (magnitudes 0.5, 1 and 2 times the 0.5-99.5 percentile range of the
%   nominal measured rate), stuck value (replace mode).
%   Output: taxonomy_check.csv and taxonomy_check.png in this folder; the
%   simulated signals are stored in taxonomy_check_signals.mat.
%
%   T = run_taxonomy_check(true) classifies the stored signals again
%   without simulating.

if nargin < 1
    reuse = false;
end
here = fileparts(mfilename('fullpath'));
rel = fullfile(fileparts(here), 'relabel');
addpath(here);
addpath(rel);
sat_dir = fullfile(here, 'sat_model');
model = 'provapertesi_injm';
ax = 1;
N = load(fullfile(sat_dir, 'injm_nominal.mat'));
P = nasa_relabel_params();
old = cd(sat_dir);
restore = onCleanup(@() cd(old));
evalin('base', 'sat_injection_init');
L = evalin('base', 'inj_n');
Tw = evalin('base', 'inj_Tw');
x_nom = N.wm_nom(:, ax);
r_nom = prctile(x_nom, 99.5) - prctile(x_nom, 0.5);

spikes = zeros(1, 250);
spikes([40 120 200]) = [1 -0.8 0.9];
rng(1);
burst = randn(1, 250);
burst = burst / max(abs(burst));
C = struct('name', {}, 'expected', {}, 'shape', {}, 'lo', {}, 'hi', {}, 'rep', {}, 'k', {});
for k = [0.5 1 2]
    C(end + 1) = def('level shift, restored', "Bias", ones(1, 250), 4000, 5499, 0, k); %#ok<AGROW>
    C(end + 1) = def('level shift to the end', "Bias", ones(1, 250), 5000, L - 1, 0, k); %#ok<AGROW>
    C(end + 1) = def('linear drift', "Drifting", linspace(0, 1, 250), 5000, L - 1, 0, k); %#ok<AGROW>
    C(end + 1) = def('isolated spikes', "Spikes", spikes, 4000, 5999, 0, k); %#ok<AGROW>
    C(end + 1) = def('noise burst', "Erratic_Behavior", burst, 4000, 5999, 0, k); %#ok<AGROW>
end
C(end + 1) = def('stuck value', "Stuck", zeros(1, 250), 4000, 5999, 1, 0);
C(end + 1) = def('no fault', "Unclassified", zeros(1, 250), 4000, 5499, 0, 0);

sig_file = fullfile(here, 'taxonomy_check_signals.mat');
if reuse
    S = load(sig_file, 'wms', 'wgs');
    wms = S.wms;
    wgs = S.wgs;
else
    load_system(model);
    e = zeros(1, 3);
    e(ax) = 1;
    wms = zeros(L, numel(C));
    wgs = zeros(L, numel(C));
    for c = 1:numel(C)
        assignin('base', 'inj_e', e);
        assignin('base', 'inj_t0', C(c).lo * Tw);
        assignin('base', 'inj_t1', C(c).hi * Tw);
        assignin('base', 'inj_shape', C(c).shape);
        assignin('base', 'inj_amp', C(c).k * r_nom);
        assignin('base', 'inj_level', x_nom(C(c).lo + 1));
        assignin('base', 'inj_rep', C(c).rep);
        assignin('base', 'inj_loop', 0);
        res = sim(model);
        wms(:, c) = res.inj_wm(1:L, ax);
        wgs(:, c) = res.inj_wg(1:L, ax);
        fprintf('simulated %d/%d\n', c, numel(C));
    end
    close_system(model, 0);
    save(sig_file, 'wms', 'wgs', 'C', 'r_nom');
end
n_win = floor((L - P.window) / P.stride) + 1;
rows = cell(numel(C), 12);
for c = 1:numel(C)
    wm = wms(:, c);
    dev = abs(wm - wgs(:, c));
    ranges = [C(c).lo + 1, C(c).hi + 1];
    cls_orig = nasa_taxonomy_original(wm, ranges, 1, 2.0);
    ev = nasa_taxonomy_relabel(wm, ranges, 1, P);
    amp = max(dev);
    n_ov = 0;
    n_vis = 0;
    n_empty = 0;
    for i = 1:n_win
        ws = (i - 1) * P.stride + 1;
        we = ws + P.window - 1;
        lab = nasa_route_window(ws, we, ranges, ev, P);
        if lab == "Nominal"
            continue;
        end
        n_ov = n_ov + 1;
        if lab ~= "Excluded"
            n_vis = n_vis + 1;
            n_empty = n_empty + (max(dev(ws:we)) < 0.1 * amp);
        end
    end
    rows(c, :) = {string(C(c).name), C(c).k, C(c).expected, cls_orig, ev.cls, ev.branch, ...
        n_ov, n_vis, n_empty, cls_orig == C(c).expected, ev.cls == C(c).expected, ...
        max(abs(wm(dev == 0) - x_nom(dev == 0))) / r_nom};
    fprintf('%-24s k=%.1f expected %-16s original %-16s corrected %-16s (%s) windows %d, visible %d, empty %d\n', ...
        C(c).name, C(c).k, C(c).expected, cls_orig, ev.cls, ev.branch, n_ov, n_vis, n_empty);
end
T = cell2table(rows, 'VariableNames', {'Fault', 'Magnitude', 'Expected', 'ClassOriginal', ...
    'Class', 'Branch', 'WindowsOverlapping', 'WindowsVisible', 'VisibleWithoutFault', ...
    'OriginalCorrect', 'CorrectedCorrect', 'OutsideVsNominal'});
writetable(T, fullfile(here, 'taxonomy_check.csv'));
fprintf('Original rule correct: %d/%d | corrected rule correct: %d/%d\n', ...
    nnz(T.OriginalCorrect), height(T), nnz(T.CorrectedCorrect), height(T));

% Figure: magnitude 1 cases, stuck value and control.
pick = find([C.k] == 1 | [C.k] == 0);
f = figure('Visible', 'off', 'Position', [100 100 1200 220 * ceil(numel(pick) / 2)]);
tl = tiledlayout(f, ceil(numel(pick) / 2), 2, 'TileSpacing', 'compact', 'Padding', 'compact');
t = (0:L - 1)' * Tw;
for j = 1:numel(pick)
    c = pick(j);
    nexttile(tl);
    lim = [min(wms(:, c)), max(wms(:, c))];
    patch([C(c).lo C(c).hi C(c).hi C(c).lo] * Tw, lim([1 1 2 2]), [0.85 0.51 0.17], ...
        'FaceAlpha', 0.18, 'EdgeColor', 'none');
    hold on;
    plot(t, wms(:, c), 'Color', [0.18 0.36 0.54], 'LineWidth', 0.6);
    xlim(t([1 end]));
    title(sprintf('%s: original %s, corrected %s', C(c).name, rows{c, 4}, rows{c, 5}), ...
        'Interpreter', 'none', 'FontWeight', 'normal', 'FontSize', 9);
    xlabel('time [s]');
    ylabel('rad/s');
end
exportgraphics(f, fullfile(here, 'taxonomy_check.png'), 'Resolution', 110);
close(f);
end


function c = def(name, expected, shape, lo, hi, rep, k)
c = struct('name', name, 'expected', expected, 'shape', shape, 'lo', lo, 'hi', hi, 'rep', rep, 'k', k);
end
