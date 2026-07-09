%% ========================================================================
% SMAP/MSL MASTER PIPELINE: DATASET GENERATION
% ========================================================================
% This script implements a complete data preparation pipeline for the SMAP 
% and MSL telemetry dataset. It reads the raw .npy files, applies a sliding 
% window, generates Adaptive Recurrence Plots (A-RP) via PAA, and routes the 
% resulting images into 'Nominal' and 'Anomalies' directories based on the 
% ground truth provided in labeled_anomalies.csv.
% ========================================================================
clear; clc; close all;
set(0, 'DefaultFigureWindowStyle', 'docked');
addpath("data");
addpath("npy-matlab\");
rng(42); % For reproducibility

% --- Create Directories ---
if exist('Dataset_SMAP_MSL', 'dir')
    rmdir('Dataset_SMAP_MSL', 's');
end
[~,~,~] = mkdir('Dataset_SMAP_MSL/Nominal');
[~,~,~] = mkdir('Dataset_SMAP_MSL/Anomalies');
[~,~,~] = mkdir('Dataset_SMAP_MSL/Exploratory_Plots');

% --- Configuration Parameters ---
DATA_DIR    = 'data/test/';
WINDOW_SIZE = 250;     % Window length (samples)
STRIDE      = 100;     % Step between consecutive windows (samples)
IMAGE_SIZE  = 64;      % A-RP output resolution (pixels x pixels)

%% ========================================================================
% SECTION 1: DATA INGESTION
% ========================================================================
fprintf('>>> PHASE 1: Data Ingestion...\n');
% Read the labeled anomalies CSV file
df_anomalies = readtable('labeled_anomalies.csv', 'PreserveVariableNames', true);
fprintf('Total labeled channels: %d\n', height(df_anomalies));

% Find all telemetry .npy files in the target directory
file_list = dir(fullfile(DATA_DIR, '*.npy'));
fprintf('Found %d telemetry channels in %s.\n', length(file_list), DATA_DIR);

%% ========================================================================
% SECTION 2: IMAGE EXTRACTION ENGINE & ROUTING
% ========================================================================
fprintf('\n>>> PHASE 2: Image Extraction & Routing...\n');

count_nominal = 0;
count_anomaly = 0;
count_skipped = 0;
example_nominal = [];
example_anomaly = [];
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
    
    % --- Extract anomaly sequences for this channel ---
    ch_rows = df_anomalies(strcmp(df_anomalies.chan_id, channel_name), :);
    anomaly_ranges = [];
    if ~isempty(ch_rows)
        for r = 1:height(ch_rows)
            seq = ch_rows.anomaly_sequences{r};
            % The sequence is formatted as a Python list string: "[[start1, end1], [start2, end2]]"
            % We strip the outer brackets and parse the inner pairs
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
    % --- Taxonomy Classification for each anomaly ---
    anomaly_types = strings(size(anomaly_ranges, 1), 1);
    for a = 1:size(anomaly_ranges, 1)
        a_s = anomaly_ranges(a, 1);
        a_e = anomaly_ranges(a, 2);
        fault_sig = telemetry_signal(a_s:a_e);
        
        % Extract a nominal context window (same length, just before the anomaly)
        len = a_e - a_s + 1;
        nom_start = max(1, a_s - len);
        nom_end   = max(1, a_s - 1);
        if nom_end > nom_start
            nom_sig = telemetry_signal(nom_start:nom_end);
        else
            % Fallback if anomaly is at the very beginning
            nom_sig = telemetry_signal(a_e+1:min(n_sig, a_e+len));
        end
        % Ensure nominal window isn't too short (e.g. less than 10 samples)
        if length(nom_sig) < 10
            nom_sig = fault_sig;
        end
        if isempty(nom_sig), nom_sig = fault_sig; end % Safety fallback
        
        mu_nom = mean(nom_sig);       sigma_nom = std(nom_sig);
        mu_fault = mean(fault_sig);   sigma_fault = std(fault_sig);
        bias_shift = abs(mu_fault - mu_nom);
        var_ratio  = sigma_fault / max(sigma_nom, 1e-6);
        
        % Heuristic Taxonomy (Crotti & Colagrossi 2025 style)
        if sigma_nom < 1e-5
            type_str = "State_Shift";
        elseif std(fault_sig) < 1e-6
            type_str = "Stuck";
        elseif bias_shift > 2 * max(sigma_nom, 1e-3) && var_ratio < 2
            type_str = "Bias";
        elseif var_ratio > 2.5
            type_str = "Erratic";
        else
            t_fault = (1:length(fault_sig))';
            p_coeff = polyfit(t_fault, fault_sig, 1);
            drift_rate = abs(p_coeff(1));
            if drift_rate > 0.01 * max(sigma_nom, 1e-3)
                type_str = "Drift";
            else
                type_str = "Contextual";
            end
        end
        anomaly_types(a) = type_str;
        [~,~,~] = mkdir(fullfile('Dataset_SMAP_MSL/Anomalies', char(type_str)));
    end
    
    % --- EXPLORATORY PLOTS FOR THIS CHANNEL ---
    ch_label_title = strrep(channel_name, '_', ' ');
    
    % 1. Full Signal Plot
    fig_sig = figure('Name', sprintf('%s - Full Signal with Labels', ch_label_title), ...
        'Position', [200 200 1400 400], 'Visible', 'off');
    hold on;
    plot(1:n_sig, telemetry_signal, 'Color', [0.2 0.4 0.8], 'LineWidth', 0.8, 'DisplayName', 'Telemetry');
    y_lims = [min(telemetry_signal), max(telemetry_signal)];
    if ~isempty(anomaly_ranges)
        for a = 1:size(anomaly_ranges, 1)
            a_s = anomaly_ranges(a, 1);
            a_e = anomaly_ranges(a, 2);
            patch([a_s a_e a_e a_s], [y_lims(1) y_lims(1) y_lims(2) y_lims(2)], ...
                'r', 'FaceAlpha', 0.25, 'EdgeColor', 'none', 'HandleVisibility', 'off');
        end
        % Dummy patch for legend
        patch([-10 -5 -5 -10], [0 0 1 1], 'r', 'FaceAlpha', 0.25, 'EdgeColor', 'none', 'DisplayName', 'Labeled Anomaly');
    end
    title(sprintf('%s — Full Telemetry with Labeled Anomaly Regions', ch_label_title), 'FontSize', 14);
    xlabel('Sample', 'FontSize', 12); ylabel('Value', 'FontSize', 12);
    legend('Location', 'best'); grid on; hold off;
    exportgraphics(fig_sig, fullfile('Dataset_SMAP_MSL/Exploratory_Plots', sprintf('%s_Signal.png', channel_name)), 'Resolution', 150);
    close(fig_sig);

    % 2. Statistics Plot
    fig_stat = figure('Name', sprintf('%s - Statistics', ch_label_title), ...
        'Position', [250 250 1000 400], 'Visible', 'off');
    subplot(1, 2, 1);
    histogram(telemetry_signal, 60, 'FaceColor', [0.2 0.6 0.8], 'EdgeColor', 'none');
    title(sprintf('Value Distribution — %s', ch_label_title), 'FontSize', 13);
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
    title(sprintf('Autocorrelation — %s', ch_label_title), 'FontSize', 13);
    exportgraphics(fig_stat, fullfile('Dataset_SMAP_MSL/Exploratory_Plots', sprintf('%s_Statistics.png', channel_name)), 'Resolution', 150);
    close(fig_stat);
    
    % --- Calculate Global Min/Max for Normalization ---
    global_min = min(telemetry_signal);
    global_safe_range = max(max(telemetry_signal) - global_min, 0.02);
    
    % --- Sliding Window Processing ---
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
        
        % --- Routing Logic: Temporal Intersection ---
        is_anomaly = false;
        assigned_type = "Contextual";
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
        
        % --- FEATURE EXTRACTION: Adaptive Recurrence Plot (A-RP) ---
        % Step 1: Global min-max normalization (Crucial for Bias/State Shift)
        ch_norm = (window_data - global_min) / global_safe_range;
        
        % Step 2: Piecewise Aggregate Approximation (PAA)
        bin_size = floor(length(ch_norm) / IMAGE_SIZE);
        paa = arrayfun(@(b) mean(ch_norm((b-1)*bin_size+1 : b*bin_size)), 1:IMAGE_SIZE);
        
        % Step 3: Safety clamp only — do NOT rescale to fill [0,1], since that
        % would erase the global bias-level information deliberately preserved
        % by the global normalization in Step 1.
        paa_01 = min(max(paa, 0), 1);
        
        % Step 4: Adaptive recurrence threshold (mean + 0.5*std)
        epsilon = mean(paa_01) + 0.5 * std(paa_01);
        
        % Step 5: Binary recurrence matrix
        a_rp_image = double(pdist2(paa_01', paa_01') < epsilon);
        
        % Step 6: Save as PNG (Invert so recurrence is black dots on white background)
        rp_visual = uint8(~a_rp_image) * 255; 
        output_filename = fullfile(target_folder, sprintf('%s_win_%06d.png', channel_name, i));
        imwrite(rp_visual, output_filename);
        
        % Capture first valid example for each class
        if isempty(example_nominal) && strcmp(target_folder, 'Dataset_SMAP_MSL/Nominal')
            example_nominal = rp_visual;
        elseif isempty(example_anomaly) && strcmp(target_folder, 'Dataset_SMAP_MSL/Anomalies')
            example_anomaly = rp_visual;
        end
        
        % Append metadata
        meta_row = meta_row + 1;
        meta_cells(meta_row, :) = {string(output_filename), string(channel_name), start_idx, end_idx, label_str}; %#ok<SAGROW>
    end
end

%% ========================================================================
% SECTION 3: METADATA & DATASET BALANCE REPORT
% ========================================================================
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

% --- Generate Balance Plot ---
fig_bal = figure('Name', 'Dataset Balance Report', 'Position', [100 100 600 400], 'Visible', 'off');
b = bar([count_nominal, count_anomaly], 'FaceColor', 'flat', 'EdgeColor', 'k', 'LineWidth', 1.2);
b.CData = [0.2 0.6 0.8; 1.0 0.2 0.2]; % Nominal: blue, Anomaly: red
set(gca, 'XTick', 1:2, 'XTickLabel', {'Nominal', 'Anomaly'});
title(sprintf('SMAP/MSL Dataset Distribution (anomaly density: %.2f%%)', anomaly_density), 'FontSize', 13);
ylabel('Number of Windows', 'FontSize', 12);
grid on;
exportgraphics(fig_bal, 'Dataset_SMAP_MSL/Exploratory_Plots/Dataset_Balance.png', 'Resolution', 150);
savefig(fig_bal, 'Dataset_SMAP_MSL/Exploratory_Plots/Dataset_Balance.fig');
close(fig_bal);

%% ========================================================================
% SECTION 4: A-RP VISUAL QUALITY CHECK (one example per class)
% ========================================================================
fprintf('\n>>> PHASE 4: A-RP Visual Quality Check...\n');
examples     = {example_nominal, example_anomaly};
class_labels = {'Nominal', 'Anomaly'};
available    = ~cellfun(@isempty, examples);

if any(available)
    fig_arp = figure('Name', 'A-RP Examples per Class', 'Position', [150 150 700 350], 'Visible', 'off');
    n_plots = sum(available);
    plot_idx = 1;
    for k = 1:2
        if available(k)
            subplot(1, n_plots, plot_idx);
            imagesc(examples{k}, [0 255]); colormap(gca, 'gray'); axis square;
            title(class_labels{k}, 'FontSize', 13);
            set(gca, 'XTick', [], 'YTick', []);
            plot_idx = plot_idx + 1;
        end
    end
    sgtitle('Adaptive Recurrence Plot — First Example per Class', 'FontSize', 14);
    exportgraphics(fig_arp, 'Dataset_SMAP_MSL/Exploratory_Plots/ARP_Examples.png', 'Resolution', 150);
    set(fig_arp, 'Visible', 'on');
else
    fprintf('Warning: no example images captured.\n');
end

%% ========================================================================
% SECTION 5: ROUTING VERIFICATION (RAW SIGNAL SPOT-CHECK)
% ========================================================================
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
        title(sprintf('%s | %s', actual_label, ch_name), 'FontSize', 10, 'Interpreter', 'none');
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
sgtitle('Raw Telemetry per Assigned Label — Independent Spot-Check', 'FontSize', 14);
set(fig_verify, 'Visible', 'on'); % Show the verification figure at the end

fprintf('\n>>> PIPELINE COMPLETE. Dataset saved to Dataset_SMAP_MSL/\n');
set(0, 'DefaultFigureWindowStyle', 'normal');
