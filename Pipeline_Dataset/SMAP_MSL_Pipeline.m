% SMAP_MSL_Pipeline.m
%
% Dataset-building pipeline of the SMAP and MSL telemetry benchmark.
%
% The script reads the raw telemetry channels (.npy), cuts each channel into
% sliding windows, generates an Adaptive Recurrence Plot (A-RP) image of every
% window via Piecewise Aggregate Approximation (PAA), and routes the windows
% into 'Nominal' and 'Anomalies' folders according to the ground truth of
% labeled_anomalies.csv. Each anomaly is also assigned a fault type
% (Data_Loss, Stuck, Spikes, Bias, Erratic_Behavior, Drifting) by a heuristic
% on its statistics, and anomalous windows are stored in one subfolder per
% type. The normalised window is saved next to each image as .npy.
%
% Usage: run from the folder that contains data\ (the test split in
% data\test\*.npy and labeled_anomalies.csv).
% Outputs (Dataset_SMAP_MSL\): Nominal\, Anomalies\<type>\ with the .png and
%          .npy windows, metadata.csv and the exploratory figures in
%          Exploratory_Plots.
clear; clc; close all;
% Figures are docked while the script runs; the default is restored at the end.
set(0, 'DefaultFigureWindowStyle', 'docked');
set(0, 'DefaultAxesFontSize', 18);
set(0, 'DefaultAxesLineWidth', 2);
set(0, 'DefaultLineLineWidth', 2);
addpath("data");
addpath("npy-matlab\");
rng(42); % For reproducibility

% Every run starts from an empty output folder: the previous
% Dataset_SMAP_MSL folder is deleted.
if exist('Dataset_SMAP_MSL', 'dir')
    rmdir('Dataset_SMAP_MSL', 's');
end
[~,~,~] = mkdir('Dataset_SMAP_MSL/Nominal');
[~,~,~] = mkdir('Dataset_SMAP_MSL/Anomalies');
[~,~,~] = mkdir('Dataset_SMAP_MSL/Exploratory_Plots');

% Configuration parameters
DATA_DIR    = 'data/test/';
WINDOW_SIZE = 250;     % Window length (samples)
STRIDE      = 100;     % Step between consecutive windows (samples)
IMAGE_SIZE  = 64;      % A-RP output resolution (pixels x pixels)

% Variance-ratio threshold (fault std / nominal std) above which an anomaly is
% labelled Erratic_Behavior. A single constant is used by every branch of the
% taxonomy heuristic below, so that the label has the same meaning wherever it
% is assigned.
ERRATIC_VAR_RATIO_THRESHOLD = 2.0;

%% Section 1: data ingestion
fprintf('>>> PHASE 1: Data Ingestion...\n');
% Read the labeled anomalies CSV file (one row per channel: chan_id,
% spacecraft, num_values and anomaly_sequences)
df_anomalies = readtable('labeled_anomalies.csv', 'PreserveVariableNames', true);
fprintf('Total labeled channels: %d\n', height(df_anomalies));

% Find all telemetry .npy files in the target directory
file_list = dir(fullfile(DATA_DIR, '*.npy'));
fprintf('Found %d telemetry channels in %s.\n', length(file_list), DATA_DIR);

% Global timeline: one row per channel (sorted by spacecraft and channel ID),
% with the channel length in blue and the labeled anomaly intervals in red.
% The anomaly sequences are stored as Python list strings, e.g.
% "[[start1, end1], [start2, end2]]", with 0-based indices.
fig_tl = figure('Name', 'NASA Dataset Timeline', 'Position', [150 150 1200 1000], 'Visible', 'off');
hold on;
num_channels = height(df_anomalies);
df_plot = sortrows(df_anomalies, {'spacecraft', 'chan_id'});
for i = 1:num_channels
    y_idx = num_channels - i + 1;
    total_len = df_plot.num_values(i);
    plot([1, total_len], [y_idx, y_idx], 'Color', [0.2 0.6 0.8], 'LineWidth', 4);
    seq_str = df_plot.anomaly_sequences{i};
    pairs = str2num(seq_str(2:end-1)); %#ok<ST2NM>
    if ~isempty(pairs) && mod(length(pairs), 2) == 0
        for p = 1:2:length(pairs)
            a_start = pairs(p) + 1;
            a_end   = pairs(p+1) + 1;
            plot([a_start, a_end], [y_idx, y_idx], 'Color', 'r', 'LineWidth', 4);
        end
    end
end
ylim([0, num_channels + 1]);
yticks(1:num_channels);
yticklabels(flipud(df_plot.chan_id));

% Visual separator between the MSL and SMAP channels: a dashed line placed
% at the first SMAP row of the sorted table, with one text label on each side.
is_smap = strcmp(string(df_plot.spacecraft), "SMAP");
first_smap_idx = find(is_smap, 1);
if ~isempty(first_smap_idx) && first_smap_idx > 1
    sep_y = num_channels - first_smap_idx + 1.5;
    max_len = max(df_plot.num_values);
    % Draw dashed line
    plot([0, max_len], [sep_y, sep_y], '--k', 'LineWidth', 2, 'HandleVisibility', 'off');
    % Add text labels (white background for readability)
    text(max_len * 0.85, sep_y + 3, 'MSL Telemetry', 'FontSize', 14, 'FontWeight', 'bold', 'BackgroundColor', 'w', 'EdgeColor', 'k');
    text(max_len * 0.85, sep_y - 3, 'SMAP Telemetry', 'FontSize', 14, 'FontWeight', 'bold', 'BackgroundColor', 'w', 'EdgeColor', 'k');
end

ax = gca;
ax.YAxis.FontSize = 6; % Reduce Y-axis font size to prevent overlapping
xlabel('Sample Index', 'FontSize', 18);
ylabel('Telemetry Channel', 'FontSize', 18);
title('SMAP and MSL Dataset: Anomaly Locations per Channel', 'FontSize', 20);
grid on; ax.GridAlpha = 0.4;
% Empty lines used only to build the legend entries.
h1 = plot(NaN, NaN, 'Color', [0.2 0.6 0.8], 'LineWidth', 4);
h2 = plot(NaN, NaN, 'Color', 'r', 'LineWidth', 4);
legend([h1, h2], {'Nominal Data', 'Labeled Anomaly'}, 'Location', 'northoutside', 'Orientation', 'horizontal');
exportgraphics(fig_tl, 'Dataset_SMAP_MSL/Exploratory_Plots/Global_Timeline.png', 'Resolution', 150);
close(fig_tl);

%% Section 2: image extraction and routing
% For every channel: anomaly intervals and fault-type classification,
% exploratory figures, and sliding-window extraction with routing and A-RP
% generation.
fprintf('\n>>> PHASE 2: Image Extraction & Routing...\n');

% Window counters (count_skipped: flat windows) and the first A-RP image of
% each label (used in section 4).
count_nominal = 0;
count_anomaly = 0;
count_skipped = 0;
example_nominal          = [];
example_data_loss        = [];
example_stuck            = [];
example_spikes           = [];
example_bias             = [];
example_erratic          = [];
example_drifting         = [];
% One metadata row per saved window.
meta_cells = {};
meta_row = 0;

for f = 1:length(file_list)
    current_file = file_list(f).name;
    [~, channel_name, ~] = fileparts(current_file);

    % Load the NPY file. For SMAP/MSL, telemetry signal is the first column.
    data_mat = readNPY(fullfile(DATA_DIR, current_file));
    telemetry_signal = data_mat(:, 1);
    n_sig = length(telemetry_signal);

    fprintf('Processing [%s] (%d/%d) - %d samples...\n', channel_name, f, length(file_list), n_sig);

    % Anomaly intervals of this channel as an N x 2 matrix [start, end]
    ch_rows = df_anomalies(strcmp(df_anomalies.chan_id, channel_name), :);
    anomaly_ranges = [];
    if ~isempty(ch_rows)
        for r = 1:height(ch_rows)
            seq = ch_rows.anomaly_sequences{r};
            % The sequence is formatted as a Python list string: "[[start1, end1], [start2, end2]]"
            pairs = str2num(seq(2:end-1)); %#ok<ST2NM>
            if ~isempty(pairs) && mod(length(pairs), 2) == 0
                for p = 1:2:length(pairs)
                    % Convert from 0-based Python indexing to 1-based MATLAB indexing
                    s_idx = pairs(p) + 1;
                    e_idx = pairs(p+1) + 1;
                    anomaly_ranges = [anomaly_ranges; s_idx, e_idx]; %#ok<AGROW>
                end
            end
        end
    end
    % Taxonomy classification of each anomaly: the fault window is compared
    % with a nominal reference window of the same channel and assigned one of
    % the fault types by the rules below.
    anomaly_types = strings(size(anomaly_ranges, 1), 1);
    for a = 1:size(anomaly_ranges, 1)
        a_s = anomaly_ranges(a, 1);
        a_e = anomaly_ranges(a, 2);
        fault_sig = telemetry_signal(a_s:a_e);

        % Extract a nominal context window (same length, just before the anomaly)
        len = a_e - a_s + 1;
        nom_start = max(1, a_s - len);
        nom_end   = max(1, a_s - 1);

        % The pre-anomaly segment can itself overlap a different labeled
        % anomaly on the same channel (e.g. two close-together events), and a
        % contaminated reference would corrupt mu_nom and sigma_nom, on which
        % the whole heuristic below depends. The candidate is therefore
        % checked against every other anomaly; if it is contaminated, the
        % post-anomaly segment is tried, and then the fault window itself.
        pre_overlaps = local_overlaps_other_anomaly(nom_start, nom_end, anomaly_ranges, a);

        if nom_end > nom_start && ~pre_overlaps
            nom_sig = telemetry_signal(nom_start:nom_end);
        else
            post_start = a_e + 1;
            post_end   = min(n_sig, a_e + len);
            post_overlaps = local_overlaps_other_anomaly(post_start, post_end, anomaly_ranges, a);
            if post_end > post_start && ~post_overlaps
                nom_sig = telemetry_signal(post_start:post_end);
            else
                % Both neighbors are contaminated or unavailable — last resort.
                nom_sig = fault_sig;
            end
        end
        % Ensure nominal window isn't too short (e.g. less than 10 samples)
        if length(nom_sig) < 10
            nom_sig = fault_sig;
        end
        if isempty(nom_sig), nom_sig = fault_sig; end % Safety fallback

        % Statistics of the reference and fault windows: mean shift, and the
        % ratio of the standard deviations (reference floored at 1e-6).
        mu_nom = mean(nom_sig);       sigma_nom = std(nom_sig);
        mu_fault = mean(fault_sig);   sigma_fault = std(fault_sig);
        bias_shift = abs(mu_fault - mu_nom);
        var_ratio  = sigma_fault / max(sigma_nom, 1e-6);

        % Evaluate if the shift persists after the anomaly (to distinguish Spikes from Bias)
        post_len = min(50, n_sig - a_e);
        if post_len > 10
            post_sig = telemetry_signal(a_e+1 : a_e+post_len);
            mu_post = mean(post_sig);
        else
            mu_post = fault_sig(end);
        end
        is_persistent = abs(mu_post - mu_nom) > 3 * max(sigma_nom, 1e-3);

        % Heuristic taxonomy classification, in order of precedence:
        %   Data_Loss         constant fault window at (almost) zero
        %   Stuck             constant fault window at a non-zero value
        %   Spikes            short window (< 150 samples) with a point beyond
        %                     3 nominal std from the nominal mean, and no
        %                     persistent shift afterwards
        %   Bias              persistent shift, or a shift above 2 nominal std
        %                     with a variance ratio below 2
        %   Erratic_Behavior  variance ratio above the shared threshold
        %   Drifting          otherwise, when the linear trend of the window is
        %                     steeper than 1% of the nominal std per sample
        %   remaining cases   Spikes if the window is short, Bias otherwise
        if sigma_fault < 1e-6 && abs(mu_fault) < 1e-3
            type_str = "Data_Loss";
        elseif sigma_fault < 1e-6
            type_str = "Stuck";
        elseif length(fault_sig) < 150 && max(abs(fault_sig - mu_nom)) > 3 * max(sigma_nom, 1e-3) && ~is_persistent
            type_str = "Spikes";
        elseif is_persistent
            type_str = "Bias";
        elseif bias_shift > 2 * max(sigma_nom, 1e-3) && var_ratio < 2
            type_str = "Bias";
        elseif var_ratio > ERRATIC_VAR_RATIO_THRESHOLD
            type_str = "Erratic_Behavior";
        else
            t_fault = (1:length(fault_sig))';
            p_coeff = polyfit(t_fault, fault_sig, 1);
            drift_rate = abs(p_coeff(1));
            if drift_rate > 0.01 * max(sigma_nom, 1e-3)
                type_str = "Drifting";
            else
                % Fallback mapping into the 6 categories. The Erratic_Behavior
                % test below repeats the threshold already rejected above, so
                % it cannot be true at this point.
                if length(fault_sig) < 150
                    type_str = "Spikes";
                elseif var_ratio > ERRATIC_VAR_RATIO_THRESHOLD
                    type_str = "Erratic_Behavior";
                else
                    type_str = "Bias";
                end
            end
        end
        anomaly_types(a) = type_str;
        [~,~,~] = mkdir(fullfile('Dataset_SMAP_MSL/Anomalies', char(type_str)));
    end

    % Exploratory plots of this channel
    ch_label_title = strrep(channel_name, '_', ' ');

    % 1. Full signal plot, downsampled to at most about 10,000 points, with the
    % labeled anomaly intervals shaded in red
    fig_sig = figure('Name', sprintf('%s - Full Signal with Labels', ch_label_title), ...
        'Position', [200 200 1400 400], 'Visible', 'off');
    hold on;
    skip_factor = max(1, floor(n_sig / 10000));
    plot_idx = 1:skip_factor:n_sig;
    plot(plot_idx, telemetry_signal(plot_idx), 'Color', [0.2 0.4 0.8], 'LineWidth', 0.8, 'DisplayName', 'Telemetry');
    y_lims = [min(telemetry_signal), max(telemetry_signal)];
    if ~isempty(anomaly_ranges)
        for a = 1:size(anomaly_ranges, 1)
            a_s = anomaly_ranges(a, 1);
            a_e = anomaly_ranges(a, 2);
            patch([a_s a_e a_e a_s], [y_lims(1) y_lims(1) y_lims(2) y_lims(2)], ...
                'r', 'FaceAlpha', 0.25, 'EdgeColor', 'none', 'HandleVisibility', 'off');
        end
        % Dummy patch for legend: the patches above are hidden from the
        % legend; this one is placed before the first sample.
        patch([-10 -5 -5 -10], [0 0 1 1], 'r', 'FaceAlpha', 0.25, 'EdgeColor', 'none', 'DisplayName', 'Labeled Anomaly');
    end
    title(sprintf('%s — Full Telemetry with Labeled Anomaly Regions', ch_label_title), 'FontSize', 20);
    xlabel('Sample', 'FontSize', 20); ylabel('Value', 'FontSize', 20);
    legend('Location', 'best'); grid on; hold off;
    exportgraphics(fig_sig, fullfile('Dataset_SMAP_MSL/Exploratory_Plots', sprintf('%s_Signal.png', channel_name)), 'Resolution', 150);
    close(fig_sig);

    % 2. Statistics plot: value histogram and autocorrelation up to lag 100
    fig_stat = figure('Name', sprintf('%s - Statistics', ch_label_title), ...
        'Position', [250 250 1000 400], 'Visible', 'off');
    subplot(1, 2, 1);
    histogram(telemetry_signal, 60, 'FaceColor', [0.2 0.6 0.8], 'EdgeColor', 'none');
    title({sprintf('Value Distribution — %s', ch_label_title), ''}, 'FontSize', 18);
    xlabel('Value'); ylabel('Count'); grid on;

    subplot(1, 2, 2);
    try
        autocorr(telemetry_signal, 'NumLags', 100);
    catch
        % Fallback if econometrics toolbox is missing
        maxLag = 100;
        x = telemetry_signal - mean(telemetry_signal);
        c0 = sum(x.^2);
        acf = arrayfun(@(k) sum(x(1:end-k).*x(1+k:end))/c0, 0:maxLag);
        stem(0:maxLag, acf, 'filled', 'MarkerSize', 3, 'Color', [0.2 0.4 0.8]);
        xlabel('Lag'); ylabel('ACF'); grid on;
    end
    title({sprintf('Autocorrelation — %s', ch_label_title), ''}, 'FontSize', 18); grid on;
    exportgraphics(fig_stat, fullfile('Dataset_SMAP_MSL/Exploratory_Plots', sprintf('%s_Statistics.png', channel_name)), 'Resolution', 150);
    close(fig_stat);

    % Global min/max of the channel, used to normalise every window.
    % Absolute min/max is strictly required to preserve the shape of extreme anomalies (Spikes).
    % Percentile clipping would flatten them and destroy the structural features in A-RP.
    global_min = min(telemetry_signal);
    global_max = max(telemetry_signal);
    global_safe_range = max(global_max - global_min, 0.02);

    % Sliding window processing (the last incomplete window of the channel is
    % not used)
    total_steps = floor((n_sig - WINDOW_SIZE) / STRIDE) + 1;
    for i = 1:total_steps
        start_idx = (i - 1) * STRIDE + 1;
        end_idx   = start_idx + WINDOW_SIZE - 1;
        window_data = telemetry_signal(start_idx:end_idx);

        % Skip flat windows (zero variance) because they cause normalization issues
        if std(window_data) < 1e-10
            count_skipped = count_skipped + 1;
            continue;
        end

        % Routing logic: temporal intersection. A window is anomalous if it
        % overlaps at least one anomaly interval; assigned_type is set only
        % in that case and is not read otherwise.
        is_anomaly = false;
        for a = 1:size(anomaly_ranges, 1)
            a_start = anomaly_ranges(a, 1);
            a_end   = anomaly_ranges(a, 2);
            % Overlap condition: max(start1, start2) <= min(end1, end2)
            if max(start_idx, a_start) <= min(end_idx, a_end)
                is_anomaly = true;
                assigned_type = anomaly_types(a);
                % Note: If a window overlaps multiple distinct anomaly sequences,
                % it will simply be assigned the type of the first one it overlaps.
                break;
            end
        end

        if is_anomaly
            target_folder = fullfile('Dataset_SMAP_MSL/Anomalies', char(assigned_type));
            label_str     = assigned_type;
            count_anomaly = count_anomaly + 1;
        else
            target_folder = 'Dataset_SMAP_MSL/Nominal';
            label_str     = "Nominal";
            count_nominal = count_nominal + 1;
        end

        % Feature extraction: Adaptive Recurrence Plot (A-RP)
        % Step 1: Global min-max normalization (with the channel-wide range
        % computed above, not a per-window range)
        ch_norm = (window_data - global_min) / global_safe_range;

        % Step 2: Piecewise Aggregate Approximation (PAA)
        % The bin edges are linspace-based. A fixed bin of
        % floor(length/IMAGE_SIZE) samples would discard the remainder of the
        % window: with WINDOW_SIZE=250 and IMAGE_SIZE=64 the bin size is 3,
        % which reads only 192 of the 250 samples and leaves the last 58
        % (nearly a quarter of the window) unused. With the linspace-based
        % edges every bin covers its 1/IMAGE_SIZE share of the window, so the
        % full 250 samples are always used and a late-window feature (e.g. a
        % late spike) cannot be dropped.
        edges = round(linspace(0, length(ch_norm), IMAGE_SIZE + 1));
        paa = arrayfun(@(b) mean(ch_norm(edges(b)+1 : edges(b+1))), 1:IMAGE_SIZE);

        % Step 3: Safety clamp only — do NOT rescale to fill [0,1], since that
        % would erase the global bias-level information deliberately preserved
        % by the global normalization in Step 1.
        paa_01 = min(max(paa, 0), 1);

        % Step 4 & 5: Binary recurrence matrix with adaptive threshold
        % Standard RQA literature threshold: 50% of the signal's standard deviation
        epsilon = 0.5 * std(paa_01) + 1e-3;
        D = pdist2(paa_01', paa_01');
        a_rp_image = double(D <= epsilon);

        % Step 6: Save as PNG (Invert so recurrence is black dots on white background)
        rp_visual = uint8(~a_rp_image) * 255;
        output_filename = fullfile(target_folder, sprintf('%s_win_%06d.png', channel_name, i));
        imwrite(rp_visual, output_filename);

        % Save 1D tensor: the normalised window, named like the image
        npy_filename = fullfile(target_folder, sprintf('%s_win_%06d.npy', channel_name, i));
        writeNPY(ch_norm, npy_filename);

        % First example image of each label
        if strcmp(label_str, "Nominal") && isempty(example_nominal)
            example_nominal = rp_visual;
        elseif strcmp(label_str, "Data_Loss") && isempty(example_data_loss)
            example_data_loss = rp_visual;
        elseif strcmp(label_str, "Stuck") && isempty(example_stuck)
            example_stuck = rp_visual;
        elseif strcmp(label_str, "Spikes") && isempty(example_spikes)
            example_spikes = rp_visual;
        elseif strcmp(label_str, "Bias") && isempty(example_bias)
            example_bias = rp_visual;
        elseif strcmp(label_str, "Erratic_Behavior") && isempty(example_erratic)
            example_erratic = rp_visual;
        elseif strcmp(label_str, "Drifting") && isempty(example_drifting)
            example_drifting = rp_visual;
        end

        % Append metadata: image file, channel, first and last sample, label
        meta_row = meta_row + 1;
        meta_cells(meta_row, :) = {string(output_filename), string(channel_name), start_idx, end_idx, label_str}; %#ok<SAGROW>
    end
end

%% Section 3: metadata and dataset balance report
% Metadata table of all saved windows (an empty table with the same columns if
% no window was saved), window counts and anomaly density, and a bar chart.
fprintf('\n>>> PHASE 3: Saving Metadata & Balance Report...\n');
if meta_row > 0
    metadata = cell2table(meta_cells(1:meta_row, :), ...
        'VariableNames', {'Filename', 'Channel', 'StartSample', 'EndSample', 'Label'});
else
    metadata = table('Size', [0 5], ...
        'VariableTypes', {'string', 'string', 'double', 'double', 'string'}, ...
        'VariableNames', {'Filename', 'Channel', 'StartSample', 'EndSample', 'Label'});
end
writetable(metadata, 'Dataset_SMAP_MSL/metadata.csv');
fprintf('Metadata saved: Dataset_SMAP_MSL/metadata.csv (%d rows)\n', height(metadata));

total_saved = count_nominal + count_anomaly;
anomaly_density = 100 * count_anomaly / max(total_saved, 1);

fprintf('\n==============================================\n');
fprintf('  Nominal windows    : %7d\n', count_nominal);
fprintf('  Anomaly windows    : %7d\n', count_anomaly);
fprintf('  Skipped (flat)     : %7d\n', count_skipped);
fprintf('  Total saved        : %7d\n', total_saved);
fprintf('----------------------------------------------\n');
fprintf('  Anomaly density    : %.2f%%\n', anomaly_density);
fprintf('==============================================\n');

% Balance plot
fig_bal = figure('Name', 'Dataset Balance Report', 'Position', [100 100 600 400], 'Visible', 'off');
b = bar([count_nominal, count_anomaly], 'FaceColor', 'flat', 'EdgeColor', 'k', 'LineWidth', 1.2);
b.CData = [0.2 0.6 0.8; 1.0 0.2 0.2]; % Nominal: blue, Anomaly: red
set(gca, 'XTick', 1:2, 'XTickLabel', {'Nominal', 'Anomaly'});
title({'SMAP/MSL Dataset Distribution', sprintf('(Anomaly density: %.2f%%)', anomaly_density)}, 'FontSize', 18);
ylabel('Number of Windows', 'FontSize', 18);
grid on;
exportgraphics(fig_bal, 'Dataset_SMAP_MSL/Exploratory_Plots/Dataset_Balance.png', 'Resolution', 150);
close(fig_bal);

%% Section 4: A-RP visual quality check (one example per class)
% First A-RP image saved for each label; labels without any window are omitted.
% The figure is shown on screen after it is exported.
examples     = {example_nominal, example_data_loss, example_stuck, example_spikes, example_bias, example_erratic, example_drifting};
class_labels = {'Nominal', 'Data Loss', 'Stuck', 'Spikes', 'Bias', 'Erratic', 'Drift'};
available    = ~cellfun(@isempty, examples);

if any(available)
    fig_arp = figure('Name', 'A-RP Examples per Class', 'Position', [100 150 1600 350], 'Visible', 'off');
    n_plots = sum(available);
    plot_idx = 1;
    for k = 1:7
        if available(k)
            subplot(1, n_plots, plot_idx);
            imagesc(examples{k}, [0 255]); colormap(gca, 'gray'); axis square;
            title(class_labels{k}, 'FontSize', 20);
            set(gca, 'XTick', [], 'YTick', []);
            plot_idx = plot_idx + 1;
        end
    end
    sgtitle('Adaptive Recurrence Plot — First Example per Class', 'FontSize', 20);
    exportgraphics(fig_arp, 'Dataset_SMAP_MSL/Exploratory_Plots/ARP_Examples.png', 'Resolution', 150);
    set(fig_arp, 'Visible', 'on');
else
    fprintf('Warning: no example images captured.\n');
end

%% Section 5: routing verification (raw signal spot-check)
% Up to n_examples_per_class windows are drawn at random from the nominal
% windows and from the anomalous windows of any type. The raw channel is
% loaded again and the window is plotted, with the labeled anomaly
% intervals that overlap it shaded in red (anomalous windows only).
fprintf('\n>>> PHASE 5: Routing Verification (raw signal spot-check)\n');
verify_labels = ["Nominal", "Any_Anomaly"];
n_examples_per_class = 3;
fig_verify = figure('Name', 'Routing Verification - Raw Signal', 'Position', [100 100 1200 600], 'Visible', 'off');
plot_row = 1;

for lbl_idx = 1:length(verify_labels)
    lbl = verify_labels(lbl_idx);

    if lbl == "Nominal"
        rows_lbl = metadata(metadata.Label == "Nominal", :);
    else
        rows_lbl = metadata(metadata.Label ~= "Nominal", :);
    end

    if isempty(rows_lbl)
        fprintf('  [%s] No windows found.\n', lbl);
        continue;
    end

    % Pick random rows for this label
    n_pick = min(n_examples_per_class, height(rows_lbl));
    pick_idx = randperm(height(rows_lbl), n_pick);

    for j = 1:n_pick
        r = rows_lbl(pick_idx(j), :);
        ch_name = r.Channel;
        actual_label = r.Label;

        % Load raw telemetry
        data_mat = readNPY(fullfile(DATA_DIR, ch_name + ".npy"));
        raw_signal = data_mat(:, 1);
        s_idx = r.StartSample;
        e_idx = min(r.EndSample, length(raw_signal));
        window_raw = raw_signal(s_idx:e_idx);

        subplot(2, n_examples_per_class, plot_row);
        plot(window_raw, 'Color', [0 0.45 0.74], 'LineWidth', 1.2);
        title(sprintf('%s | %s', actual_label, ch_name), 'FontSize', 20, 'Interpreter', 'none');
        xlabel('Sample'); grid on;

        % Overlay the red area if it is an anomaly
        if lbl == "Any_Anomaly"
            ch_rows_chk = df_anomalies(strcmp(df_anomalies.chan_id, ch_name), :);
            hold on;
            y_lims = ylim;
            for r_chk = 1:height(ch_rows_chk)
                seq = ch_rows_chk.anomaly_sequences{r_chk};
                pairs = str2num(seq(2:end-1)); %#ok<ST2NM>
                if ~isempty(pairs) && mod(length(pairs), 2) == 0
                    for p = 1:2:length(pairs)
                        a_start = pairs(p) + 1;
                        a_end   = pairs(p+1) + 1;
                        % Convert absolute indices to window-relative indices
                        w_start_rel = max(1, a_start - s_idx + 1);
                        w_end_rel   = min(length(window_raw), a_end - s_idx + 1);
                        % Plot patch if there is an overlap in this window
                        if w_start_rel <= w_end_rel && max(s_idx, a_start) <= min(e_idx, a_end)
                            patch([w_start_rel w_end_rel w_end_rel w_start_rel], ...
                                [y_lims(1) y_lims(1) y_lims(2) y_lims(2)], ...
                                'r', 'FaceAlpha', 0.25, 'EdgeColor', 'none', 'HandleVisibility', 'off');
                        end
                    end
                end
            end
            hold off;
        end
        plot_row = plot_row + 1;
    end
end
sgtitle('Raw Telemetry per Assigned Label — Independent Spot-Check', 'FontSize', 20);
exportgraphics(fig_verify, 'Dataset_SMAP_MSL/Exploratory_Plots/Routing_Verification.png', 'Resolution', 150);
set(fig_verify, 'Visible', 'on'); % Show the verification figure at the end

fprintf('\n>>> PIPELINE COMPLETE. Dataset saved to Dataset_SMAP_MSL/\n');
set(0, 'DefaultFigureWindowStyle', 'normal');

%% Local functions
function does_overlap = local_overlaps_other_anomaly(range_start, range_end, anomaly_ranges, self_idx)
% True if [range_start, range_end] overlaps any anomaly in anomaly_ranges
% other than the one at self_idx (the anomaly currently being classified).
% Used to reject a candidate "nominal" reference window that actually falls
% inside a different labeled anomaly.
    does_overlap = false;
    if range_end < range_start
        return;
    end
    for chk = 1:size(anomaly_ranges, 1)
        if chk == self_idx
            continue;
        end
        chk_s = anomaly_ranges(chk, 1);
        chk_e = anomaly_ranges(chk, 2);
        if max(range_start, chk_s) <= min(range_end, chk_e)
            does_overlap = true;
            return;
        end
    end
end
