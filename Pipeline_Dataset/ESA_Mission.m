% ESA_Mission.m
%
% Dataset-building pipeline of the ESA-ADB benchmark for missions 2 and 3.
%
% The script reads the annotations of one mission (labels.csv joined with
% anomaly_types.csv), plots the event statistics, cuts every telemetry channel
% into sliding windows, assigns each window a label from its temporal overlap
% with the annotations, and saves each window both as a normalised signal
% (.npy, the input of the generative-model pipeline) and as an Adaptive Recurrence Plot image
% (.png). A balance report and a routing spot-check close the run.
%
% Usage (current folder = Datasets):  MISSION_ID = 2; ESA_Mission
% Optional:  SAVE_NOMINAL = false;  to skip writing the nominal windows.
% Inputs:  <ESA-Mission folder>\labels.csv, anomaly_types.csv, channels\*.zip
% Outputs (Dataset_AI_M<MISSION_ID>\): one folder per label (Nominal,
%          Anomalies, Rare_Events, Comm_Gaps) with the .png and .npy windows,
%          metadata.csv and the exploratory figures in Exploratory_Plots.
clearvars -except MISSION_ID SAVE_NOMINAL;
close all;
if ~exist('MISSION_ID', 'var')
    error('ESA:mission', 'Set MISSION_ID (2 or 3) before running this script.');
end
% Nominal windows are counted but not written to disk when SAVE_NOMINAL is false.
if ~exist('SAVE_NOMINAL', 'var')
    SAVE_NOMINAL = true;
end
% Folders derived from the mission number. STAGE is a temporary folder for the
% arrays extracted by the Python helper.
MISSION_NAME = sprintf('ESA-Mission%d', MISSION_ID);
OUT          = sprintf('Dataset_AI_M%d', MISSION_ID);
STAGE        = sprintf('_stage_M%d', MISSION_ID);
PY_STAGER    = fullfile('Scripts', 'stage_channel.py');
addpath(MISSION_NAME);
addpath("npy-matlab\");
% Figure defaults: larger fonts and thicker lines, and figures are not shown on
% screen (they are only exported).
set(0, 'DefaultAxesFontSize', 18);
set(0, 'DefaultAxesLineWidth', 2);
set(0, 'DefaultLineLineWidth', 2);
set(0, 'DefaultFigureVisible', 'off');
% Reproducibility seed for downstream ML shuffling
rng(42);
% Every run starts from empty output and staging folders: the previous content
% of both is deleted.
if exist(OUT, 'dir')
    rmdir(OUT, 's');
end
if exist(STAGE, 'dir')
    rmdir(STAGE, 's');
end
[~,~,~] = mkdir(fullfile(OUT, 'Nominal'));
[~,~,~] = mkdir(fullfile(OUT, 'Anomalies'));
[~,~,~] = mkdir(fullfile(OUT, 'Rare_Events'));
[~,~,~] = mkdir(fullfile(OUT, 'Comm_Gaps'));
[~,~,~] = mkdir(fullfile(OUT, 'Exploratory_Plots'));
[~,~,~] = mkdir(STAGE);

% Configuration: folder and file pattern of the channel archives.
CHANNEL_FOLDER = fullfile(MISSION_NAME, 'channels');
CHANNEL_FILE   = 'channel_*.zip';

%% Section 1: data ingestion
% Each label row is joined by ID with its anomaly-type record (Class and
% Category fields). The timestamps are converted to datetime and every
% interval is made to run forward in time.
fprintf('>>> PHASE 1: Data Ingestion (%s)...\n', MISSION_NAME);
opts = {'Delimiter', ',', 'PreserveVariableNames', true, 'TextType', 'string'};
labels_raw = readtable(fullfile(MISSION_NAME, 'labels.csv'), opts{:});
types      = readtable(fullfile(MISSION_NAME, 'anomaly_types.csv'), opts{:});
df = innerjoin(labels_raw, types, 'Keys', 'ID');
% Robust ISO-8601 timestamp parsing: strip the trailing 'Z' and parse rows
% with and without fractional seconds separately.
df.StartTime = parse_iso(df.StartTime);
df.EndTime   = parse_iso(df.EndTime);
assert(~any(isnat(df.StartTime) | isnat(df.EndTime)), 'Unparsed label timestamps.');
% Some label rows carry an end time earlier than the start time; the two
% timestamps are swapped so that the interval can intersect the windows.
reversed = df.EndTime < df.StartTime;
if any(reversed)
    tmp = df.StartTime(reversed);
    df.StartTime(reversed) = df.EndTime(reversed);
    df.EndTime(reversed)   = tmp;
    fprintf('Reversed label intervals swapped: %d rows (IDs: %s)\n', ...
        nnz(reversed), strjoin(unique(df.ID(reversed))', ', '));
end
fprintf('Labels: %d rows | Anomaly types: %d rows\n', height(labels_raw), height(types));

%% Section 2: event preprocessing
% Label rows sharing an ID are one event: its interval runs from the earliest
% start to the latest end, and Class and Category are taken from the first
% row. The summary table is used by the plots of section 3 only; the routing
% of section 4 works on the label rows in df.
fprintf('>>> PHASE 2: Preprocessing and Grouping Events...\n');
[G, id_groups] = findgroups(df.ID);
StartTime  = splitapply(@min, df.StartTime, G);
AbsEndTime = splitapply(@max, df.EndTime,   G);
Class      = splitapply(@(x) x(1), df.Class,    G);
Category   = splitapply(@(x) x(1), df.Category, G);
% Verify each event ID maps to exactly one Category.
n_unique_cat = splitapply(@(x) numel(unique(x)), df.Category, G);
assert(all(n_unique_cat == 1), ...
    'Some event IDs have mixed Categories; review the grouping logic.');
Duration = AbsEndTime - StartTime;
% Force very short events to at least 10 days width so they remain visible
% on the mission timeline chart.
short_event_idx = Duration < days(10);
Duration(short_event_idx) = days(10);
df_summary = table(id_groups, StartTime, Duration, Class, Category, ...
    'VariableNames', {'ID', 'StartTime', 'Duration', 'Class', 'Category'});
fprintf('\n--- Event categories (grouped events) ---\n');
disp(groupcounts(df_summary, 'Category'));

%% Section 3: exploratory data analysis
% Two global figures: number of events per category, and a mission timeline
% with one row per event class and one coloured bar per event.
fprintf('>>> PHASE 3: Generating Exploratory Plots...\n');
fig_cat = figure('Name', 'Event Category Distribution', 'Position', [100 100 800 400]);
cat_counts = groupcounts(df_summary, 'Category');
bar(cat_counts.GroupCount, 'FaceColor', [0.2 0.6 0.8], ...
    'EdgeColor', 'k', 'LineWidth', 1.2);
set(gca, 'XTick', 1:height(cat_counts), 'XTickLabel', cat_counts.Category);
title(sprintf('Event Category Distribution — ESA Mission %d', MISSION_ID), 'FontSize', 20);
ylabel('Number of Events', 'FontSize', 20);
grid on;
fig_tl = figure('Name', 'Mission Timeline', 'Position', [150 150 1200 600]);
hold on;
% Event classes are named class_<number> and sorted by number.
classes_str = unique(df_summary.Class);
class_nums  = cellfun(@(x) str2double(strrep(x, 'class_', '')), classes_str);
[~, sort_idx] = sort(class_nums);
classes = classes_str(sort_idx);
% Bar colour by category (RGBA): anomaly, rare event, communication gap and
% any other category (invalid segments).
color_anomaly = [1,    0,    0,    0.66];
color_rare    = [0,    0,    1,    0.66];
color_gap     = [0.17, 0.63, 0.17, 0.66];
color_invalid = [0.5,  0.5,  0.5,  0.66];
for i = 1:height(df_summary)
    y_idx = find(classes == df_summary.Class(i));
    cat   = df_summary.Category(i);
    if     strcmp(cat, 'Anomaly'),           c = color_anomaly;
    elseif strcmp(cat, 'Rare Event'),        c = color_rare;
    elseif strcmp(cat, 'Communication Gap'), c = color_gap;
    else,                                    c = color_invalid;
    end
    plot([df_summary.StartTime(i), df_summary.StartTime(i) + df_summary.Duration(i)], ...
         [y_idx, y_idx], 'Color', c, 'LineWidth', 15);
end
ytick_labels = strrep(classes, 'class_', '');
yticks(1:length(classes)); yticklabels(ytick_labels);
ylim([0, length(classes) + 1]);
xlim([min(df_summary.StartTime) - days(30), max(df_summary.StartTime + df_summary.Duration) + days(30)]);
grid on; ax = gca; ax.GridAlpha = 0.4;
xlabel('Time', 'FontSize', 20); ylabel('Event Class', 'FontSize', 20);
title(sprintf('ESA Mission %d: Anomalies, Communication Gaps, Rare Events and Invalid Segments', MISSION_ID), 'FontSize', 16);
% Empty lines used only to build the legend entries.
h1 = plot(NaT, NaN, 'Color', 'r',       'LineWidth', 8);
h2 = plot(NaT, NaN, 'Color', '#2ca02c', 'LineWidth', 8);
h3 = plot(NaT, NaN, 'Color', 'b',       'LineWidth', 8);
h4 = plot(NaT, NaN, 'Color', [0.5 0.5 0.5], 'LineWidth', 8);
legend([h1, h2, h3, h4], {'Anomaly', 'Communication Gap', 'Rare Event', 'Invalid Segment'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'FontSize', 20);
hold off;
exportgraphics(fig_cat, fullfile(OUT, 'Exploratory_Plots', 'Global_Category_Distribution.png'), 'Resolution', 150);
exportgraphics(fig_tl, fullfile(OUT, 'Exploratory_Plots', 'Global_Mission_Timeline.png'), 'Resolution', 150);
close(fig_cat); close(fig_tl);

%% Section 4: image extraction
% For every channel: staging of the raw signal, exploratory figures, and
% sliding-window extraction with label routing and A-RP generation.
file_list = dir(fullfile(CHANNEL_FOLDER, CHANNEL_FILE));
fprintf('>>> PHASE 4: Found %d telemetry channels. Starting image extraction...\n', ...
    length(file_list));
% Sliding window and A-RP parameters (identical to Mission 1)
window_size = 10000;   % Window length (samples)
stride      = 8000;    % Step between consecutive windows (samples)
image_size  = 64;      % A-RP output resolution (pixels x pixels)
% Window counters and the first A-RP image of each label (used in section 6).
count_nominal  = 0;
count_anomaly  = 0;
count_rare     = 0;
count_commgap  = 0;
count_invalid  = 0;    % Windows overlapping only Invalid Segments (discarded)
count_skipped  = 0;    % Channels too short for a single window
count_nanwin   = 0;    % Windows containing at least one NaN sample
example_nominal  = [];
example_anomaly  = [];
example_rare     = [];
example_commgap  = [];
% One metadata row per saved window.
meta_cells = {};
meta_row   = 0;
for f = 1:length(file_list)
    current_file = file_list(f).name;
    [~, channel_name, ~] = fileparts(current_file);
    fprintf('\nProcessing channel [%s] (%d/%d)...\n', channel_name, f, length(file_list));
    clear telemetry_signal time_array;
    % Signal and timestamps of the channel (the sampling step is estimated on
    % the first 1000 samples) and the label rows of that channel.
    [telemetry_signal, time_array] = stage_and_load( ...
        fullfile(CHANNEL_FOLDER, current_file), STAGE, PY_STAGER);
    n_sig       = length(telemetry_signal);
    median_step = median(diff(time_array(1:min(1000, n_sig))));
    fprintf('  Samples: %d | Median sampling step: %.2f s\n', n_sig, seconds(median_step));
    df_ch = df(strcmp(df.Channel, string(channel_name)), :);
    fprintf('  Labels for this channel: %d rows\n', height(df_ch));

    ch_label_title = strrep(channel_name, '_', ' ');
    ch_label_title(1) = upper(ch_label_title(1));

    % Full-signal figure with the annotated anomaly intervals shaded in red.
    fig_sig = figure('Name', sprintf('%s - Full Signal with Labels', ch_label_title), ...
        'Position', [200 200 1400 400]);
    hold on;
    % Downsample for plotting (max ~10,000 points)
    skip_factor = max(1, floor(n_sig / 10000));
    plot_idx = 1:skip_factor:n_sig;
    plot(time_array(plot_idx), telemetry_signal(plot_idx), 'Color', [0.2 0.4 0.8], 'LineWidth', 0.8, ...
        'DisplayName', 'Telemetry');
    anomaly_rows = df_ch(strcmp(df_ch.Category, 'Anomaly'), :);
    % Vertical extent of the shaded patches; a constant signal gets a fixed
    % range around its value.
    y_lims = [min(telemetry_signal), max(telemetry_signal)];
    if ~(y_lims(2) > y_lims(1))
        y_lims = y_lims(1) + [-0.5 0.5];
    end
    % Only the intervals that intersect the channel's time span are drawn.
    for k = 1:height(anomaly_rows)
        t_s = anomaly_rows.StartTime(k);
        t_e = anomaly_rows.EndTime(k);
        if t_s < time_array(end) && t_e > time_array(1)
            patch([t_s t_e t_e t_s], ...
                  [y_lims(1) y_lims(1) y_lims(2) y_lims(2)], ...
                  'r', 'FaceAlpha', 0.25, 'EdgeColor', 'none', ...
                  'HandleVisibility', 'off');
        end
    end
    % The patches above are hidden from the legend; this one, placed before
    % the first sample, provides the single legend entry for the shaded regions.
    dummy_t = time_array(1) + days([-2 -1 -1 -2]);
    patch(dummy_t, [0 0 1 1], 'r', 'FaceAlpha', 0.25, 'EdgeColor', 'none', ...
        'DisplayName', 'Labeled Anomaly');
    title(sprintf('%s — Full Mission Telemetry with Labeled Anomaly Regions', ...
        ch_label_title), 'FontSize', 20);
    xlabel('Time', 'FontSize', 20); ylabel('Value', 'FontSize', 20);
    legend('Location', 'best'); grid on; hold off;
    exportgraphics(fig_sig, fullfile(OUT, 'Exploratory_Plots', sprintf('%s_Signal.png', channel_name)), 'Resolution', 150);
    close(fig_sig);

    % Statistics figure: value histogram and autocorrelation up to lag 100. The
    % autocorrelation is computed directly when autocorr cannot be used.
    fig_stat = figure('Name', sprintf('%s - Statistics', ch_label_title), ...
        'Position', [250 250 1000 400]);
    subplot(1, 2, 1);
    histogram(telemetry_signal, 60, 'FaceColor', [0.2 0.6 0.8], 'EdgeColor', 'none');
    title({sprintf('Value Distribution — %s', ch_label_title), ''}, 'FontSize', 18);
    xlabel('Value'); ylabel('Count'); grid on;
    subplot(1, 2, 2);
    try
        autocorr(telemetry_signal, 'NumLags', 100);
    catch
        maxLag = 100;
        x = telemetry_signal - mean(telemetry_signal, 'omitnan');
        c0 = sum(x.^2, 'omitnan');
        acf = arrayfun(@(k) sum(x(1:end-k).*x(1+k:end), 'omitnan')/c0, 0:maxLag);
        stem(0:maxLag, acf, 'filled', 'MarkerSize', 3, 'Color', [0.2 0.4 0.8]);
        xlabel('Lag'); ylabel('ACF');
    end
    title({sprintf('Autocorrelation — %s', ch_label_title), ''}, 'FontSize', 18); grid on;
    exportgraphics(fig_stat, fullfile(OUT, 'Exploratory_Plots', sprintf('%s_Statistics.png', channel_name)), 'Resolution', 150);
    close(fig_stat);

    % Channels shorter than one window produce no windows.
    if n_sig < window_size
        count_skipped = count_skipped + 1;
        fprintf('  Channel shorter than one window: skipped.\n');
        continue;
    end
    % Sliding windows of window_size samples every stride samples; the last
    % incomplete window of the channel is not used.
    total_steps = floor((n_sig - window_size) / stride) + 1;
    for i = 1:total_steps
        start_idx   = (i - 1) * stride + 1;
        end_idx     = start_idx + window_size - 1;
        window_data = telemetry_signal(start_idx:end_idx);
        if any(isnan(window_data))
            count_nanwin = count_nanwin + 1;
        end

        % Routing: temporal intersection with the event labels.
        % Priority: Anomaly > Rare Event > Communication Gap > Nominal.
        % Windows overlapping only an Invalid Segment carry unreliable data
        % and are discarded instead of being labelled Nominal.
        win_start = time_array(start_idx);
        win_end   = time_array(end_idx);
        overlaps  = df_ch.Category(df_ch.StartTime <= win_end & df_ch.EndTime >= win_start);
        if any(strcmp(overlaps, 'Anomaly'))
            target_folder = fullfile(OUT, 'Anomalies');
            label_str     = "Anomaly";
            count_anomaly = count_anomaly + 1;
        elseif any(strcmp(overlaps, 'Rare Event'))
            target_folder = fullfile(OUT, 'Rare_Events');
            label_str     = "Rare_Event";
            count_rare    = count_rare + 1;
        elseif any(strcmp(overlaps, 'Communication Gap'))
            target_folder = fullfile(OUT, 'Comm_Gaps');
            label_str     = "Comm_Gap";
            count_commgap = count_commgap + 1;
        elseif any(strcmp(overlaps, 'Invalid Segment'))
            count_invalid = count_invalid + 1;
            continue;
        else
            target_folder = fullfile(OUT, 'Nominal');
            label_str     = "Nominal";
            count_nominal = count_nominal + 1;
            if ~SAVE_NOMINAL
                continue;
            end
        end
        % Feature extraction: Adaptive Recurrence Plot (A-RP).
        % The window is min-max normalised to [0, 1] (range floored at 0.02),
        % reduced to image_size values by Piecewise Aggregate Approximation
        % (mean over consecutive bins of floor(window length / image_size)
        % samples; the few samples left over at the end are not used) and
        % normalised again. The recurrence matrix marks the pairs of values
        % closer than epsilon.
        c_min      = min(window_data);
        safe_range = max(max(window_data) - c_min, 0.02);
        ch_norm    = (window_data - c_min) / safe_range;
        bin_size = floor(length(ch_norm) / image_size);
        paa = arrayfun(@(b) mean(ch_norm((b-1)*bin_size+1 : b*bin_size)), ...
            1:image_size);
        paa_safe_range = max(max(paa) - min(paa), 0.02);
        paa_01 = (paa - min(paa)) / paa_safe_range;
        % Adaptive threshold: 50% of the signal's standard deviation
        epsilon = 0.5 * std(paa_01) + 1e-3;
        D = pdist2(paa_01', paa_01');
        a_rp_image = double(D <= epsilon);
        % Image: recurrent pairs in black on a white background.
        rp_visual = uint8(~a_rp_image) * 255;
        % Outputs: the A-RP image and the normalised window, named after the
        % channel and the window number within the channel.
        output_filename = fullfile(target_folder, ...
            sprintf('%s_win_%06d.png', channel_name, i));
        imwrite(rp_visual, output_filename);

        npy_filename = fullfile(target_folder, ...
            sprintf('%s_win_%06d.npy', channel_name, i));
        writeNPY(ch_norm, npy_filename);

        % Metadata row (image file, channel, first and last sample, label) and
        % first example image of each label.
        meta_row = meta_row + 1;
        meta_cells(meta_row, :) = {string(output_filename), string(channel_name), ...
            start_idx, end_idx, label_str}; %#ok<SAGROW>
        if isempty(example_nominal) && label_str == "Nominal"
            example_nominal = rp_visual;
        elseif isempty(example_anomaly) && label_str == "Anomaly"
            example_anomaly = rp_visual;
        elseif isempty(example_rare) && label_str == "Rare_Event"
            example_rare = rp_visual;
        elseif isempty(example_commgap) && label_str == "Comm_Gap"
            example_commgap = rp_visual;
        end
    end
    fprintf('  Cumulative windows saved: %d\n', meta_row);
end
% Metadata table of all saved windows (an empty table with the same columns if
% no window was saved).
if meta_row > 0
    metadata = cell2table(meta_cells(1:meta_row, :), ...
        'VariableNames', {'Filename', 'Channel', 'StartSample', 'EndSample', 'Label'});
else
    metadata = table('Size', [0 5], ...
        'VariableTypes', {'string', 'string', 'double', 'double', 'string'}, ...
        'VariableNames', {'Filename', 'Channel', 'StartSample', 'EndSample', 'Label'});
end
writetable(metadata, fullfile(OUT, 'metadata.csv'));
fprintf('\nMetadata saved: %s (%d rows)\n', fullfile(OUT, 'metadata.csv'), height(metadata));

%% Section 5: dataset balance report
% Window counts per label and densities, printed and shown as a bar chart.
% The nominal windows are included in the totals even when they are not
% written to disk (SAVE_NOMINAL false).
fprintf('\n>>> PHASE 5: Dataset Balance Report\n');
total_saved     = count_nominal + count_anomaly + count_rare + count_commgap;
anomaly_density = 100 * count_anomaly / max(total_saved, 1);
fprintf('==============================================\n');
fprintf('  Nominal windows    : %7d\n', count_nominal);
fprintf('  Anomaly windows    : %7d\n', count_anomaly);
fprintf('  Rare Event windows : %7d\n', count_rare);
fprintf('  Comm Gap windows   : %7d\n', count_commgap);
fprintf('  Invalid (discarded): %7d\n', count_invalid);
fprintf('  Skipped channels   : %7d\n', count_skipped);
fprintf('  Windows with NaN   : %7d\n', count_nanwin);
fprintf('  Total saved        : %7d\n', total_saved);
fprintf('----------------------------------------------\n');
fprintf('  Anomaly density    : %.2f%%\n', anomaly_density);
fprintf('  Rare Event density : %.2f%%\n', 100 * count_rare / max(total_saved, 1));
fprintf('  Comm Gap density   : %.2f%%\n', 100 * count_commgap / max(total_saved, 1));
fprintf('==============================================\n');
fig_bal = figure('Name', 'Dataset Balance Report', 'Position', [100 100 700 450]);
b = bar([count_nominal, count_anomaly, count_rare, count_commgap], ...
    'FaceColor', 'flat', 'EdgeColor', 'k', 'LineWidth', 1.2);
b.CData = [0.2 0.6 0.8;
           1.0 0.2 0.2;
           0.2 0.4 0.9;
           0.17 0.63 0.17];
set(gca, 'XTickLabel', {'Nominal', 'Anomaly', 'Rare Event', 'Comm Gap'});
title({'Generated Dataset — Window Distribution', ...
    sprintf('(Anomaly density: %.2f%%)', anomaly_density)}, 'FontSize', 18);
ylabel('Number of Windows', 'FontSize', 18);
grid on;
exportgraphics(fig_bal, fullfile(OUT, 'Exploratory_Plots', 'Dataset_Balance.png'), 'Resolution', 150);
close(fig_bal);

%% Section 6: A-RP visual quality check (one example per class)
% First A-RP image saved for each label; labels without any window are omitted.
fprintf('>>> PHASE 6: A-RP Visual Quality Check...\n');
examples     = {example_nominal, example_anomaly, example_rare, example_commgap};
class_labels = {'Nominal', 'Anomaly', 'Rare Event', 'Comm Gap'};
available    = ~cellfun(@isempty, examples);
if any(available)
    fig_ex = figure('Name', 'A-RP Examples per Class', 'Position', [150 150 1200 350]);
    n_plots = sum(available);
    plot_idx = 1;
    for k = 1:4
        if available(k)
            subplot(1, n_plots, plot_idx);
            imagesc(examples{k}, [0 255]); colormap(gca, 'gray'); axis square;
            title(class_labels{k}, 'FontSize', 20);
            set(gca, 'XTick', [], 'YTick', []);
            plot_idx = plot_idx + 1;
        end
    end
    sgtitle('Adaptive Recurrence Plot — First Example per Class', 'FontSize', 20);
    exportgraphics(fig_ex, fullfile(OUT, 'Exploratory_Plots', 'ARP_Examples.png'), 'Resolution', 150);
    close(fig_ex);
else
    fprintf('Warning: no example images captured.\n');
end
fprintf('\n>>> ALL PHASES COMPLETE. Dataset saved to %s/\n', OUT);

%% Section 7: routing verification (raw signal spot-check)
% Up to n_examples_per_class windows are drawn at random for each label from
% the metadata table; the raw channel is read again from its archive and the
% window is plotted next to the annotations that overlap it in time (listed in
% the command window), as an independent check of the routing of section 4.
% The consistency rules are applied in ESA_Mission_Verify.m.
fprintf('\n>>> PHASE 7: Routing Verification (raw signal spot-check)\n');
metadata = readtable(fullfile(OUT, 'metadata.csv'), 'TextType', 'string');
verify_labels = ["Nominal", "Anomaly", "Rare_Event", "Comm_Gap"];
n_examples_per_class = 3;
fig_ver = figure('Name', 'Routing Verification - Raw Signal', 'Position', [100 100 1400 800]);
plot_row = 1;
for lbl = verify_labels
    rows_lbl = metadata(metadata.Label == lbl, :);
    % A label without windows leaves its row of the 4-row grid empty.
    if isempty(rows_lbl)
        fprintf('  [%s] No windows found.\n', lbl);
        plot_row = plot_row + n_examples_per_class;
        continue;
    end
    n_pick = min(n_examples_per_class, height(rows_lbl));
    pick_idx = randperm(height(rows_lbl), n_pick);
    for j = 1:n_pick
        r = rows_lbl(pick_idx(j), :);
        ch_name = r.Channel;
        [raw_signal, time_ch] = stage_and_load( ...
            fullfile(CHANNEL_FOLDER, ch_name + ".zip"), STAGE, PY_STAGER);
        s_idx = r.StartSample;
        e_idx = min(r.EndSample, length(raw_signal));
        window_raw = raw_signal(s_idx:e_idx);
        t_start  = time_ch(s_idx);
        t_end    = time_ch(e_idx);
        df_ch_check = df(strcmp(df.Channel, ch_name), :);
        overlapping = df_ch_check(df_ch_check.StartTime <= t_end & ...
                                   df_ch_check.EndTime   >= t_start, :);
        subplot(4, n_examples_per_class, plot_row);
        plot(window_raw, 'LineWidth', 1);
        title(sprintf('%s | %s | n=%d', lbl, ch_name, height(overlapping)), ...
            'FontSize', 16, 'Interpreter', 'none');
        xlabel('Sample'); grid on;
        plot_row = plot_row + 1;
        fprintf('  [%s] %s (samples %d-%d): %d overlapping label(s)\n', ...
            lbl, ch_name, s_idx, e_idx, height(overlapping));
        if ~isempty(overlapping)
            disp(overlapping(:, {'ID', 'Category', 'Class', 'StartTime', 'EndTime'}));
        end
    end
end
sgtitle('Raw Telemetry per Assigned Label — Independent Spot-Check', 'FontSize', 20);
exportgraphics(fig_ver, fullfile(OUT, 'Exploratory_Plots', 'Routing_Verification.png'), 'Resolution', 150);
close(fig_ver);
if exist(STAGE, 'dir')
    rmdir(STAGE, 's');
end
fprintf('\n>>> PIPELINE FINISHED for %s.\n', MISSION_NAME);

%% Local functions

% Reads one channel through the Python helper: the archive is converted into
% <channel>_signal.npy and <channel>_time.npy in stage_dir, which are loaded and
% then deleted. The helper is run again, up to three more times at 20 s
% intervals, if it fails; the time array (POSIX seconds) is returned as
% datetime values.
function [signal, time_array] = stage_and_load(zip_path, stage_dir, py_script)
    [~, ch, ~] = fileparts(char(zip_path));
    cmd = sprintf('python "%s" "%s" "%s"', py_script, zip_path, stage_dir);
    [status, out] = system(cmd);
    for attempt = 1:3
        if status == 0, break; end
        pause(20);
        [status, out] = system(cmd);
    end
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
