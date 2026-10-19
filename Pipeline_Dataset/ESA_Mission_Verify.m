% ESA_Mission_Verify.m
%
% Independent spot-check of the label routing performed by the ESA-ADB
% pipeline for one mission.
%
% A few windows are drawn at random for each assigned label (Nominal, Anomaly,
% Rare_Event, Comm_Gap) from the metadata table written by the pipeline. For
% each of them the raw channel is read again from its original archive and the
% annotations of the mission (labels.csv joined with anomaly_types.csv) that
% overlap the window in time are looked up. The window is consistent when the
% overlapping annotations agree with the assigned label (rules below). The raw
% signals are plotted in one figure and the number of consistent spot-checks is
% printed.
%
% Usage (current folder = Datasets):  MISSION_ID = 2; ESA_Mission_Verify
% Inputs:  <ESA-Mission folder>\labels.csv, anomaly_types.csv, channels\*.zip
%          Dataset_AI_M<MISSION_ID>\metadata.csv (columns Label, Channel,
%          StartSample, EndSample)
% Output:  Dataset_AI_M<MISSION_ID>\Exploratory_Plots\Routing_Verification.png
clearvars -except MISSION_ID;
close all;
if ~exist('MISSION_ID', 'var')
    error('ESA:mission', 'Set MISSION_ID (2 or 3) before running this script.');
end
% Folders derived from the mission number. STAGE is a temporary folder for the
% arrays extracted by the Python helper; it is removed at the end of the run.
MISSION_NAME   = sprintf('ESA-Mission%d', MISSION_ID);
OUT            = sprintf('Dataset_AI_M%d', MISSION_ID);
STAGE          = sprintf('_stage_verify_M%d', MISSION_ID);
PY_STAGER      = fullfile('Scripts', 'stage_channel.py');
CHANNEL_FOLDER = fullfile(MISSION_NAME, 'channels');
addpath("npy-matlab\");
set(0, 'DefaultFigureVisible', 'off');
% Fixed seed: the same windows are drawn at every execution.
rng(42);
[~,~,~] = mkdir(STAGE);

% Annotations: each label row is joined by ID with its anomaly-type record,
% which provides the Category field used in the consistency rules; the
% timestamps are converted to datetime.
opts = {'Delimiter', ',', 'PreserveVariableNames', true, 'TextType', 'string'};
labels_raw = readtable(fullfile(MISSION_NAME, 'labels.csv'), opts{:});
types      = readtable(fullfile(MISSION_NAME, 'anomaly_types.csv'), opts{:});
df = innerjoin(labels_raw, types, 'Keys', 'ID');
df.StartTime = parse_iso(df.StartTime);
df.EndTime   = parse_iso(df.EndTime);

% Windows produced by the pipeline and the labels to verify. The figure is a
% 4-row grid with one row per label and n_examples_per_class panels per row.
metadata = readtable(fullfile(OUT, 'metadata.csv'), 'TextType', 'string');
verify_labels = ["Nominal", "Anomaly", "Rare_Event", "Comm_Gap"];
n_examples_per_class = 3;
fig_ver = figure('Name', 'Routing Verification - Raw Signal', 'Position', [100 100 1400 800]);
plot_row = 1;
n_checked = 0; n_consistent = 0;
for lbl = verify_labels
    rows_lbl = metadata(metadata.Label == lbl, :);
    % A label without windows leaves its row of the grid empty.
    if isempty(rows_lbl)
        fprintf('  [%s] No windows found.\n', lbl);
        plot_row = plot_row + n_examples_per_class;
        continue;
    end
    n_pick = min(n_examples_per_class, height(rows_lbl));
    pick_idx = randperm(height(rows_lbl), n_pick);
    for j = 1:n_pick
        % Raw window: the channel is staged from its archive and the window is
        % cut at the sample indices stored in the metadata (the end index is
        % clipped to the signal length).
        r = rows_lbl(pick_idx(j), :);
        ch_name = r.Channel;
        [raw_signal, time_ch] = stage_and_load( ...
            fullfile(CHANNEL_FOLDER, ch_name + ".zip"), STAGE, PY_STAGER);
        s_idx = r.StartSample;
        e_idx = min(r.EndSample, length(raw_signal));
        window_raw = raw_signal(s_idx:e_idx);
        t_start = time_ch(s_idx);
        t_end   = time_ch(e_idx);
        % Annotations of the same channel whose interval overlaps the window in time.
        df_ch_check = df(strcmp(df.Channel, ch_name), :);
        overlapping = df_ch_check(df_ch_check.StartTime <= t_end & ...
                                   df_ch_check.EndTime   >= t_start, :);
        cats = overlapping.Category;
        % Consistency rules per assigned label:
        %   Anomaly     at least one overlapping Anomaly annotation;
        %   Rare_Event  at least one Rare Event and no Anomaly;
        %   Comm_Gap    at least one Communication Gap and no Anomaly or Rare Event;
        %   Nominal     no overlapping annotation, or none of the three categories.
        if     lbl == "Anomaly",    ok = any(cats == "Anomaly");
        elseif lbl == "Rare_Event", ok = any(cats == "Rare Event") && ~any(cats == "Anomaly");
        elseif lbl == "Comm_Gap",   ok = any(cats == "Communication Gap") && ~any(cats == "Anomaly" | cats == "Rare Event");
        else,                       ok = isempty(overlapping) || ~any(cats == "Anomaly" | cats == "Rare Event" | cats == "Communication Gap");
        end
        n_checked = n_checked + 1; n_consistent = n_consistent + ok;
        % One panel per window; the title reports the label, the channel and
        % the number of overlapping annotations.
        subplot(4, n_examples_per_class, plot_row);
        plot(window_raw, 'LineWidth', 1);
        title(sprintf('%s | %s | n=%d', lbl, ch_name, height(overlapping)), ...
            'FontSize', 16, 'Interpreter', 'none');
        xlabel('Sample'); grid on;
        plot_row = plot_row + 1;
        fprintf('  [%s] %s (samples %d-%d): %d overlapping label(s), consistent=%d\n', ...
            lbl, ch_name, s_idx, e_idx, height(overlapping), ok);
    end
end
sgtitle('Raw Telemetry per Assigned Label — Independent Spot-Check', 'FontSize', 20);
exportgraphics(fig_ver, fullfile(OUT, 'Exploratory_Plots', 'Routing_Verification.png'), 'Resolution', 150);
close(fig_ver);
rmdir(STAGE, 's');
fprintf('\n>>> VERIFICATION %s: %d/%d spot-checks consistent.\n', MISSION_NAME, n_consistent, n_checked);

% Reads one channel through the Python helper: the archive is converted into
% <channel>_signal.npy and <channel>_time.npy in stage_dir, which are loaded and
% then deleted. The time array (POSIX seconds) is returned as datetime values.
function [signal, time_array] = stage_and_load(zip_path, stage_dir, py_script)
    [~, ch, ~] = fileparts(char(zip_path));
    cmd = sprintf('python "%s" "%s" "%s"', py_script, char(zip_path), stage_dir);
    [status, out] = system(cmd);
    if status ~= 0
        error('ESA:stage', 'Channel staging failed for %s: %s', ch, out);
    end
    sig_file  = fullfile(stage_dir, [ch '_signal.npy']);
    time_file = fullfile(stage_dir, [ch '_time.npy']);
    signal    = double(readNPY(sig_file));
    time_array = datetime(double(readNPY(time_file)), 'ConvertFrom', 'posixtime');
    delete(sig_file); delete(time_file);
end

% Converts ISO-8601 timestamps ending in 'Z' to datetime. The strings with and
% without fractional seconds are parsed separately, because they need different
% input formats.
function t = parse_iso(str)
    s = erase(str, 'Z');
    t = NaT(size(s));
    has_frac = contains(s, '.');
    if any(has_frac)
        t(has_frac) = datetime(s(has_frac), 'InputFormat', 'yyyy-MM-dd''T''HH:mm:ss.SSS');
    end
    if any(~has_frac)
        t(~has_frac) = datetime(s(~has_frac), 'InputFormat', 'yyyy-MM-dd''T''HH:mm:ss');
    end
end
