function run_all_injections(kmag, classes)
%RUN_ALL_INJECTIONS One generated fault of every class on the measured angular rate.
%
%   run_all_injections(kmag, classes) injects one fault of each class on
%   axis 1 of the satellite model, in additive mode, with magnitude kmag
%   times the nominal range (default 1):
%     - Anomalies, Rare_Events, Comm_Gaps: window 1 of msio_<cls>.mat
%       (run_sat_injection_meas.m);
%     - Bias, Drifting, Erratic_Behavior, Spikes: seg_<cls>_inj.mat
%       (run_nasa_injection.m, inputs from ../exp24_fault_injection.py).
%   Every fault is first simulated in closed loop; a run that stops on a
%   non-finite state is repeated with the fault on the telemetry only.
%   Figures and results are written to inj_all/.

if nargin < 1 || isempty(kmag)
    kmag = 1;
end
if nargin < 2 || isempty(classes)
    classes = {'Anomalies', 'Rare_Events', 'Comm_Gaps', 'Bias', 'Drifting', 'Erratic_Behavior', 'Spikes'};
end
here = fileparts(mfilename('fullpath'));
addpath(here);
out_dir = fullfile(here, 'inj_all');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
esa = {'Anomalies', 'Rare_Events', 'Comm_Gaps'};
tag = {'tm', 'cl'};
for i = 1:numel(classes)
    cls = classes{i};
    for loop = [1 0]
        name = sprintf('inj_%s_%s_k%g', cls, tag{loop + 1}, kmag);
        png = fullfile(out_dir, [name '.png']);
        if ismember(cls, esa)
            R = run_sat_injection_meas(cls, 1, 1, 'add', kmag, png, loop);
        else
            R = run_nasa_injection(cls, kmag, 1, loop, png);
        end
        R = rmfield(R, intersect(fieldnames(R), {'nominal', 'wm_nom', 'w_nom'}));
        save(fullfile(out_dir, [name '.mat']), '-struct', 'R');
        if ~R.diverged
            break
        end
    end
end
end
