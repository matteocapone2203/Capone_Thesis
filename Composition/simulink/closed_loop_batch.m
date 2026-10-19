function closed_loop_batch(out_csv)
%CLOSED_LOOP_BATCH Closed-loop check of the fault magnitudes of the injection rule.
%
%   closed_loop_batch(out_csv) injects the fault on the measured angular
%   rate with the attitude control reading the faulted rate (loop = 1,
%   additive mode) for a few windows and for the quartiles of the excursion
%   ratio A/r_nom of the real windows (mag_study.py), and writes one row per
%   run: class, window, magnitude, whether the simulation stopped on a
%   non-finite state, the time of the stop, the visible excursion of the
%   measured rate and the deviation of the true rate (both relative to the
%   nominal range r_nom), and the simulation time. Each run simulates one
%   window of 10000 samples (about 15 min).

if nargin < 1
    out_csv = fullfile(fileparts(mfilename('fullpath')), '..', 'results', 'closed_loop_batch.csv');
end
% Class, window (1-based, msio_<cls>.mat), axis, magnitude (A/r_nom quartiles: q25, q50, q75).
runs = {
    'Anomalies',   1, 1, 1.0
    'Anomalies',   1, 1, 2.19
    'Anomalies',   1, 1, 7.0
    'Anomalies',   2, 2, 2.19
    'Rare_Events', 1, 1, 1.01
    'Rare_Events', 1, 1, 2.0
    };
rows = {};
for i = 1:size(runs, 1)
    [cls, k, ax, kmag] = runs{i, :};
    t0 = tic;
    R = run_sat_injection_meas(cls, k, ax, 'add', kmag, '', 1);
    t_stop = NaN; A = NaN; dw = NaN;
    if R.diverged
        t_stop = R.t_stop;
    else
        A = R.A_visible; dw = R.dw_true;
    end
    rows(end + 1, :) = {cls, k, ax, kmag, R.diverged, t_stop, A, dw, toc(t0)}; %#ok<AGROW>
    T = cell2table(rows, 'VariableNames', {'cls', 'k', 'axis', 'kmag', 'diverged', 't_stop', 'A_visible', ...
        'dw_true', 't_run'});
    writetable(T, out_csv);
end
end
