%% ========================================================================
% ESA-ADB MASTER PIPELINE
% ========================================================================
clear; clc; close all;
addpath("ESA-Mission1");
addpath("npy-matlab\");
set(0, 'DefaultFigureWindowStyle', 'docked');
set(0, 'DefaultAxesFontSize', 18);
set(0, 'DefaultAxesLineWidth', 2);
set(0, 'DefaultLineLineWidth', 2);
% Reproducibility seed for downstream ML shuffling
rng(42);
if exist('Dataset_AI', 'dir')
    rmdir('Dataset_AI', 's');
end
[~,~,~] = mkdir('Dataset_AI/Nominal');
[~,~,~] = mkdir('Dataset_AI/Anomalies');
[~,~,~] = mkdir('Dataset_AI/Rare_Events');
[~,~,~] = mkdir('Dataset_AI/Comm_Gaps');   % Dedicated folder for Communication Gaps
% Global clock reference for onboard time reconstruction
TELEMETRY_START_DATE = datetime(2000, 1, 1, 0, 0, 0);

% === USER CONFIGURATION ===================================================
CHANNEL_FOLDER = 'ESA-Mission1/channels/';
CHANNEL_FILE   = '*.csv';
% ==========================================================================

%% ========================================================================
% SECTION 1: DATA INGESTION
% ========================================================================
fprintf('>>> PHASE 1: Data Ingestion...\n');
opts = {'Delimiter', ',', 'PreserveVariableNames', true, 'TextType', 'string'};
labels_raw = readtable('ESA-Mission1/labels.csv', opts{:});
types      = readtable('ESA-Mission1/anomaly_types.csv', opts{:});
df = innerjoin(labels_raw, types, 'Keys', 'ID');
% Robust ISO-8601 timestamp parsing
%   Handles trailing 'Z'; falls back to no-milliseconds format if '.SSS'
%   is absent or has a different number of fractional digits.
st_str = erase(df.StartTime, 'Z');
et_str = erase(df.EndTime,   'Z');
try
    df.StartTime = datetime(st_str, 'InputFormat', 'yyyy-MM-dd''T''HH:mm:ss.SSS');
    df.EndTime   = datetime(et_str, 'InputFormat', 'yyyy-MM-dd''T''HH:mm:ss.SSS');
catch
    df.StartTime = datetime(st_str, 'InputFormat', 'yyyy-MM-dd''T''HH:mm:ss');
    df.EndTime   = datetime(et_str, 'InputFormat', 'yyyy-MM-dd''T''HH:mm:ss');
    warning('ESA:timestamp', 'Timestamps parsed without fractional seconds.');
end
% -------------------------------------------------------------------------
% Timestamps are now read directly from each CSV file.
% The Python conversion script preserves the original DatetimeIndex
% as the first column ('datetime'). No more derived/approximate timestamps.
% -------------------------------------------------------------------------
% Create directory for Exploratory Plots
[~,~,~] = mkdir('Dataset_AI/Exploratory_Plots');
fprintf('Labels: %d rows | Anomaly types: %d rows\n', ...
    height(labels_raw), height(types));
%% ========================================================================
% SECTION 2: EVENT PREPROCESSING 
% ========================================================================
fprintf('>>> PHASE 2: Preprocessing and Grouping Events...\n');
[G, id_groups] = findgroups(df.ID);
StartTime  = splitapply(@min, df.StartTime, G);
AbsEndTime = splitapply(@max, df.EndTime,   G);
Class      = splitapply(@(x) x(1), df.Class,    G);
Category   = splitapply(@(x) x(1), df.Category, G);
% Sanity check: verify each event ID maps to exactly one Category.
n_unique_cat = splitapply(@(x) numel(unique(x)), df.Category, G);
assert(all(n_unique_cat == 1), ...
    'WARNING: some event IDs have mixed Categories — review the groupby logic!');
Duration = AbsEndTime - StartTime;
% Visual trick: force very short events to at least 10 days width
% so they remain visible on the 14-year mission timeline chart
short_event_idx = Duration < days(10);
Duration(short_event_idx) = days(10);
df_summary = table(id_groups, StartTime, Duration, Class, Category, ...
    'VariableNames', {'ID', 'StartTime', 'Duration', 'Class', 'Category'});
fprintf('\n--- Grouped Events Summary (first 5 rows) ---\n');
disp(head(df_summary, 5));
%% ========================================================================
% SECTION 3: EXPLORATORY DATA ANALYSIS (EDA)
% ========================================================================
fprintf('>>> PHASE 3: Generating Exploratory Plots...\n');
% --- PLOT 1: Event Category Distribution ---
fig_cat = figure('Name', 'Event Category Distribution', 'Position', [100 100 800 400], 'Visible', 'off');
cat_counts = groupcounts(df_summary, 'Category');
bar(cat_counts.GroupCount, 'FaceColor', [0.2 0.6 0.8], ...
    'EdgeColor', 'k', 'LineWidth', 1.2);
set(gca, 'XTick', 1:height(cat_counts), 'XTickLabel', cat_counts.Category);
title('Event Category Distribution — ESA Mission 1', 'FontSize', 20);
ylabel('Number of Events', 'FontSize', 20);
grid on;
% --- PLOT 2: Mission Timeline (Gantt Chart) ---
fig_tl = figure('Name', 'Mission Timeline', 'Position', [150 150 1200 600], 'Visible', 'off');
hold on;
classes_str = unique(df_summary.Class);
class_nums  = cellfun(@(x) str2double(strrep(x, 'class_', '')), classes_str);
[~, sort_idx] = sort(class_nums);
classes = classes_str(sort_idx);
color_anomaly = [1,    0,    0,    0.66];
color_rare    = [0,    0,    1,    0.66];
color_gap     = [0.17, 0.63, 0.17, 0.66];
for i = 1:height(df_summary)
    y_idx = find(classes == df_summary.Class(i));
    cat   = df_summary.Category(i);
    if     strcmp(cat, 'Anomaly'),           c = color_anomaly;
    elseif strcmp(cat, 'Rare Event'),        c = color_rare;
    elseif strcmp(cat, 'Communication Gap'), c = color_gap;
    else,                                    c = [0 0 0 0.66];
    end
    plot([df_summary.StartTime(i), df_summary.StartTime(i) + df_summary.Duration(i)], ...
         [y_idx, y_idx], 'Color', c, 'LineWidth', 15);
end
ytick_labels = strrep(classes, 'class_', '');
yticks(1:length(classes)); yticklabels(ytick_labels);
ylim([0, length(classes) + 1]);
xlim([datetime(1999, 12, 1), datetime(2014, 2, 1)]);
grid on; ax = gca; ax.GridAlpha = 0.4;
xlabel('Time', 'FontSize', 20); ylabel('Event Class', 'FontSize', 20);
title('ESA Mission 1: Anomalies, Communication Gaps and Rare Events', 'FontSize', 16);
h1 = plot(NaT, NaN, 'Color', 'r',       'LineWidth', 8);
h2 = plot(NaT, NaN, 'Color', '#2ca02c', 'LineWidth', 8);
h3 = plot(NaT, NaN, 'Color', 'b',       'LineWidth', 8);
legend([h1, h2, h3], {'Anomaly', 'Communication Gap', 'Rare Event'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'FontSize', 20);
hold off;
% Save global Mission Timeline and Distribution plots
exportgraphics(fig_cat, 'Dataset_AI/Exploratory_Plots/Global_Category_Distribution.png', 'Resolution', 150);
exportgraphics(fig_tl, 'Dataset_AI/Exploratory_Plots/Global_Mission_Timeline.png', 'Resolution', 150);
close(fig_cat); close(fig_tl);
%% ========================================================================
% SECTION 4: IMAGE EXTRACTION ENGINE & AUTOMATED LABELING
% ========================================================================
file_list = dir(fullfile(CHANNEL_FOLDER, CHANNEL_FILE));
fprintf('>>> PHASE 4: Found %d telemetry channels. Starting image extraction...\n', ...
    length(file_list));
% Sliding window and A-RP parameters
window_size = 10000;   % Window length (samples)
stride      = 8000;    % Step between consecutive windows (samples)
image_size  = 64;      % A-RP output resolution (pixels x pixels)
% Counters for the dataset balance report (Section 5)
count_nominal  = 0;
count_anomaly  = 0;
count_rare     = 0;
count_commgap  = 0;   % Dedicated counter for Communication Gaps
count_skipped  = 0;
% Storage for example images (one window per class, for Section 6)
example_nominal  = [];
example_anomaly  = [];
example_rare     = [];
example_commgap  = [];
% Metadata collected as cell array (faster than table row-append).
% Converted to table at the end.
meta_cells = {};
meta_row   = 0;
for f = 1:length(file_list)
    current_file = file_list(f).name;
    [~, channel_name, ~] = fileparts(current_file);
    fprintf('\nProcessing channel [%s] (%d/%d)...\n', channel_name, f, length(file_list));
    df_channel = readtable(fullfile(CHANNEL_FOLDER, current_file), ...
        'PreserveVariableNames', true);
    col_names        = df_channel.Properties.VariableNames;
    telemetry_signal = df_channel.(col_names{end});
    % Read real timestamps from the CSV's first column
    time_array = datetime(df_channel.(col_names{1}), 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
    n_sig      = length(telemetry_signal);
    median_step = median(diff(time_array(1:min(1000, n_sig))));
    fprintf('  Samples: %d | Median sampling step: %.2f s\n', n_sig, seconds(median_step));
    % Pre-filter labels for the current channel only.
    % This avoids cross-channel contamination: an anomaly labeled on
    % channel_13 must NOT tag windows of channel_50.
    df_ch = df(strcmp(df.Channel, string(channel_name)), :);
    fprintf('  Labels for this channel: %d rows\n', height(df_ch));

    % --- GENERATE AND SAVE EXPLORATORY PLOTS FOR THIS CHANNEL ---
    ch_label_title = strrep(channel_name, '_', ' ');
    ch_label_title(1) = upper(ch_label_title(1));
    
    fig_sig = figure('Name', sprintf('%s - Full Signal with Labels', ch_label_title), ...
        'Position', [200 200 1400 400], 'Visible', 'off');
    hold on;
    % Downsample for plotting to prevent massive .fig files (max 10,000 points)
    skip_factor = max(1, floor(n_sig / 10000));
    plot_idx = 1:skip_factor:n_sig;
    plot(time_array(plot_idx), telemetry_signal(plot_idx), 'Color', [0.2 0.4 0.8], 'LineWidth', 0.8, ...
        'DisplayName', 'Telemetry');
    anomaly_rows = df_ch(strcmp(df_ch.Category, 'Anomaly'), :);
    y_lims = [min(telemetry_signal), max(telemetry_signal)];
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
    dummy_t = time_array(1) + days([-2 -1 -1 -2]);
    patch(dummy_t, [0 0 1 1], 'r', 'FaceAlpha', 0.25, 'EdgeColor', 'none', ...
        'DisplayName', 'Labeled Anomaly');
    title(sprintf('%s — Full Mission Telemetry with Labeled Anomaly Regions', ...
        ch_label_title), 'FontSize', 20);
    xlabel('Time', 'FontSize', 20); ylabel('Value', 'FontSize', 20);
    legend('Location', 'best'); grid on; hold off;
    exportgraphics(fig_sig, fullfile('Dataset_AI/Exploratory_Plots', sprintf('%s_Signal.png', channel_name)), 'Resolution', 150);
    close(fig_sig);

    fig_stat = figure('Name', sprintf('%s - Statistics', ch_label_title), ...
        'Position', [250 250 1000 400], 'Visible', 'off');
    subplot(1, 2, 1);
    histogram(telemetry_signal, 60, 'FaceColor', [0.2 0.6 0.8], 'EdgeColor', 'none');
    title(sprintf('Value Distribution — %s', ch_label_title), 'FontSize', 20);
    xlabel('Value'); ylabel('Count'); grid on;
    subplot(1, 2, 2);
    try
        autocorr(telemetry_signal, 'NumLags', 100);
    catch
        maxLag = 100;
        x = telemetry_signal - mean(telemetry_signal);
        c0 = sum(x.^2);
        acf = arrayfun(@(k) sum(x(1:end-k).*x(1+k:end))/c0, 0:maxLag);
        stem(0:maxLag, acf, 'filled', 'MarkerSize', 3, 'Color', [0.2 0.4 0.8]);
        xlabel('Lag'); ylabel('ACF');
        yline(1.96/sqrt(length(x)), '--r', 'HandleVisibility', 'off');
        yline(-1.96/sqrt(length(x)), '--r', 'HandleVisibility', 'off');
    end
    title(sprintf('Autocorrelation — %s', ch_label_title), 'FontSize', 20); grid on;
    exportgraphics(fig_stat, fullfile('Dataset_AI/Exploratory_Plots', sprintf('%s_Statistics.png', channel_name)), 'Resolution', 150);
    close(fig_stat);

    % DIAGNOSTIC
    if f == 1
        fprintf('  === DIAGNOSTIC: unique Channel values in labels.csv ===\n');
        disp(unique(df.Channel));
        fprintf('  Channel name from filename: "%s"\n', channel_name);
    end
    total_steps = floor((n_sig - window_size) / stride) + 1;
    for i = 1:total_steps
        start_idx   = (i - 1) * stride + 1;
        end_idx     = start_idx + window_size - 1;
        window_data = telemetry_signal(start_idx:end_idx);
        % Skip flat windows (communication gaps: zero variance)
        if std(window_data) < 1e-10
            count_skipped = count_skipped + 1;
            continue;
        end

        % --- ROUTING: Temporal Intersection with Event Labels ---
        %
        % Labeling priority strategy (documented for thesis defense):
        %
        %   1. Anomaly           — highest priority: safety-critical events
        %   2. Rare Event        — operationally significant but non-critical
        %   3. Communication Gap — data-quality events, NOT nominal behavior
        %   4. Nominal           — default: no overlapping labeled event
        %
        % Rationale: if a window overlaps multiple event types, the most
        % safety-relevant label is assigned. Communication Gaps are
        % explicitly separated from Nominal to prevent polluting the
        % "healthy behavior" class with data-loss artifacts.
        win_start = time_array(start_idx);
        win_end   = time_array(end_idx);
        % Use channel-filtered labels (df_ch) instead of full df
        overlaps  = df_ch.Category(df_ch.StartTime <= win_end & df_ch.EndTime >= win_start);
        if any(strcmp(overlaps, 'Anomaly'))
            target_folder = 'Dataset_AI/Anomalies';
            label_str     = "Anomaly";
            count_anomaly = count_anomaly + 1;
        elseif any(strcmp(overlaps, 'Rare Event'))
            target_folder = 'Dataset_AI/Rare_Events';
            label_str     = "Rare_Event";
            count_rare    = count_rare + 1;
        elseif any(strcmp(overlaps, 'Communication Gap'))
            % Communication Gaps routed to own folder
            target_folder = 'Dataset_AI/Comm_Gaps';
            label_str     = "Comm_Gap";
            count_commgap = count_commgap + 1;
        else
            target_folder = 'Dataset_AI/Nominal';
            label_str     = "Nominal";
            count_nominal = count_nominal + 1;
        end
        % --- FEATURE EXTRACTION: Adaptive Recurrence Plot (A-RP) ---
        % Step 1: Safe min-max normalization
        c_min      = min(window_data);
        safe_range = max(max(window_data) - c_min, 0.02);
        ch_norm    = (window_data - c_min) / safe_range;
        % Step 2: Piecewise Aggregate Approximation (PAA) to image_size bins
        bin_size = floor(length(ch_norm) / image_size);
        paa = arrayfun(@(b) mean(ch_norm((b-1)*bin_size+1 : b*bin_size)), ...
            1:image_size);
        % Step 3: Re-normalize PAA to [0,1]
        paa_safe_range = max(max(paa) - min(paa), 0.02);
        paa_01 = (paa - min(paa)) / paa_safe_range;
        % Step 4 & 5: Binary recurrence matrix with adaptive threshold
        % Standard RQA literature threshold: 50% of the signal's standard deviation
        epsilon = 0.5 * std(paa_01) + 1e-3;
        D = pdist2(paa_01', paa_01');
        a_rp_image = double(D <= epsilon);
        % Step 6: Save as PNG
        % Consistent representation: white background, black recurrence dots
        rp_visual = uint8(~a_rp_image) * 255;
        output_filename = fullfile(target_folder, ...
            sprintf('%s_win_%06d.png', channel_name, i));
        imwrite(rp_visual, output_filename);
        
        % Save 1D tensor for Generative AI
        npy_filename = fullfile(target_folder, ...
            sprintf('%s_win_%06d.npy', channel_name, i));
        writeNPY(ch_norm, npy_filename);

        % Append metadata row (cell array, converted to table later)
        meta_row = meta_row + 1;
        meta_cells(meta_row, :) = {string(output_filename), string(channel_name), ...
            start_idx, end_idx, label_str}; %#ok<SAGROW>
        % Capture first valid example for each class (Section 6)
        if isempty(example_nominal) && strcmp(target_folder, 'Dataset_AI/Nominal')
            example_nominal = rp_visual;
        elseif isempty(example_anomaly) && strcmp(target_folder, 'Dataset_AI/Anomalies')
            example_anomaly = rp_visual;
        elseif isempty(example_rare) && strcmp(target_folder, 'Dataset_AI/Rare_Events')
            example_rare = rp_visual;
        elseif isempty(example_commgap) && strcmp(target_folder, 'Dataset_AI/Comm_Gaps')
            example_commgap = rp_visual;
        end
    end
end
% Convert metadata cell array to table and save
if meta_row > 0
    metadata = cell2table(meta_cells(1:meta_row, :), ...
        'VariableNames', {'Filename', 'Channel', 'StartSample', 'EndSample', 'Label'});
else
    metadata = table('Size', [0 5], ...
        'VariableTypes', {'string', 'string', 'double', 'double', 'string'}, ...
        'VariableNames', {'Filename', 'Channel', 'StartSample', 'EndSample', 'Label'});
end
writetable(metadata, 'Dataset_AI/metadata.csv');
fprintf('\nMetadata saved: Dataset_AI/metadata.csv (%d rows)\n', height(metadata));
%% ========================================================================
% SECTION 5: DATASET BALANCE REPORT
% ========================================================================
fprintf('\n>>> PHASE 5: Dataset Balance Report\n');
total_saved    = count_nominal + count_anomaly + count_rare + count_commgap;
anomaly_density = 100 * count_anomaly / max(total_saved, 1);
fprintf('==============================================\n');
fprintf('  Nominal windows    : %7d\n', count_nominal);
fprintf('  Anomaly windows    : %7d\n', count_anomaly);
fprintf('  Rare Event windows : %7d\n', count_rare);
fprintf('  Comm Gap windows   : %7d\n', count_commgap);
fprintf('  Skipped (flat)     : %7d\n', count_skipped);
fprintf('  Total saved        : %7d\n', total_saved);
fprintf('----------------------------------------------\n');
fprintf('  Anomaly density    : %.2f%%\n', anomaly_density);
fprintf('  Rare Event density : %.2f%%\n', 100 * count_rare / max(total_saved, 1));
fprintf('  Comm Gap density   : %.2f%%\n', 100 * count_commgap / max(total_saved, 1));
fprintf('==============================================\n');
% --- PLOT 5: Dataset Balance ---
figure('Name', 'Dataset Balance Report', 'Position', [100 100 700 450]);
b = bar([count_nominal, count_anomaly, count_rare, count_commgap], ...
    'FaceColor', 'flat', 'EdgeColor', 'k', 'LineWidth', 1.2);
b.CData = [0.2 0.6 0.8;     % Nominal  — blue
           1.0 0.2 0.2;     % Anomaly  — red
           0.2 0.4 0.9;     % Rare     — dark blue
           0.17 0.63 0.17]; % CommGap  — green
set(gca, 'XTickLabel', {'Nominal', 'Anomaly', 'Rare Event', 'Comm Gap'});
title({'Generated Dataset — Window Distribution', ...
    sprintf('(Anomaly density: %.2f%%)', anomaly_density)}, 'FontSize', 18);
ylabel('Number of Windows', 'FontSize', 18);
grid on;
exportgraphics(gcf, 'Dataset_AI/Exploratory_Plots/Dataset_Balance.png', 'Resolution', 150);
%% ========================================================================
% SECTION 6: A-RP VISUAL QUALITY CHECK (one example per class)
% ========================================================================
fprintf('>>> PHASE 6: A-RP Visual Quality Check...\n');
examples     = {example_nominal, example_anomaly, example_rare, example_commgap};
class_labels = {'Nominal', 'Anomaly', 'Rare Event', 'Comm Gap'};
available    = ~cellfun(@isempty, examples);
if any(available)
    figure('Name', 'A-RP Examples per Class', 'Position', [150 150 1200 350]);
    n_plots = sum(available);
    plot_idx = 1;
    for k = 1:4
        if available(k)
            subplot(1, n_plots, plot_idx);
            % Display rp_visual directly — no double inversion
            imagesc(examples{k}, [0 255]); colormap(gca, 'gray'); axis square;
            title(class_labels{k}, 'FontSize', 20);
            set(gca, 'XTick', [], 'YTick', []);
            plot_idx = plot_idx + 1;
        end
    end
    sgtitle('Adaptive Recurrence Plot — First Example per Class', 'FontSize', 20);
    exportgraphics(gcf, 'Dataset_AI/Exploratory_Plots/ARP_Examples.png', 'Resolution', 150);
else
    fprintf('Warning: no example images captured. Check that all three classes appear in the data.\n');
end
fprintf('\n>>> ALL PHASES COMPLETE. Dataset saved to Dataset_AI/\n');
set(0, 'DefaultFigureWindowStyle', 'normal');

%% ========================================================================
% SECTION 7: ROUTING VERIFICATION (RAW SIGNAL SPOT-CHECK)
% ========================================================================
% Independently verifies the categorization by plotting the RAW telemetry
% segment (not the A-RP transform) alongside its assigned label. This is
% the correct diagnostic tool: A-RP visual dissimilarity within a class is
% expected, so routing correctness must be checked on the raw signal.
fprintf('\n>>> PHASE 7: Routing Verification (raw signal spot-check)\n');

metadata = readtable('Dataset_AI/metadata.csv', 'TextType', 'string');

verify_labels = ["Nominal", "Anomaly", "Rare_Event", "Comm_Gap"];
n_examples_per_class = 3;

figure('Name', 'Routing Verification - Raw Signal', 'Position', [100 100 1400 800]);
plot_row = 1;

for lbl = verify_labels
    rows_lbl = metadata(metadata.Label == lbl, :);
    if isempty(rows_lbl)
        fprintf('  [%s] No windows found.\n', lbl);
        continue;
    end

    % Pick up to n_examples_per_class random rows for this label
    n_pick = min(n_examples_per_class, height(rows_lbl));
    pick_idx = randperm(height(rows_lbl), n_pick);

    for j = 1:n_pick
        r = rows_lbl(pick_idx(j), :);
        ch_name = r.Channel;

        % Re-load the raw channel signal
        ch_file = fullfile(CHANNEL_FOLDER, ch_name + ".csv");
        ch_table = readtable(ch_file, 'PreserveVariableNames', true);
        ch_cols  = ch_table.Properties.VariableNames;
        raw_signal = ch_table.(ch_cols{end});
        % Use real timestamps from CSV
        time_ch = datetime(ch_table.(ch_cols{1}), 'InputFormat', 'yyyy-MM-dd HH:mm:ss');

        s_idx = r.StartSample;
        e_idx = min(r.EndSample, length(raw_signal));
        window_raw = raw_signal(s_idx:e_idx);

        % Cross-check: which label rows actually overlap this exact window?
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
exportgraphics(gcf, 'Dataset_AI/Exploratory_Plots/Routing_Verification.png', 'Resolution', 150);
