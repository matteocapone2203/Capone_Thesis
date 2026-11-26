% voraus-AD (100 Hz): conversion of the measured robot signals from parquet to a MAT file.
% Source (read only): Datasets_Esterni\voraus-AD\voraus-ad-dataset-100hz.parquet
% Output: cache\voraus_100hz.mat with X (rows x signals, single), names, sample, anomaly, category,
% action, time. Commanded quantities (target_*, computed_*) are left out; per joint the motor torque,
% motor current, joint velocity and electrical motor power are kept, plus the robot-level currents
% and voltage.
ext = getenv('TESI_EXTERNAL_ROOT'); if isempty(ext), ext = 'C:\Users\USER\Documents\MATLAB\THESIS\Datasets_Esterni'; end  % root of the external datasets
f = fullfile(ext, 'voraus-AD', 'voraus-ad-dataset-100hz.parquet');
here = fileparts(mfilename('fullpath'));
target = fullfile(here, 'cache', 'voraus_100hz.mat');
if exist(target, 'file')
    error('Output already exists: %s', target);
end
names = {'robot_voltage', 'robot_current', 'io_current', 'system_current'};
for j = 1:6
    names = [names, {sprintf('motor_torque_%d', j), sprintf('motor_iq_%d', j), ...
        sprintf('joint_velocity_%d', j), sprintf('power_motor_el_%d', j)}]; %#ok<AGROW>
end
meta = {'time', 'sample', 'anomaly', 'category', 'action'};
T = parquetread(f, 'SelectedVariableNames', [meta, names], 'VariableNamingRule', 'preserve');
X = single(T{:, names});
time = T.('time');
sample = double(T.('sample'));
anomaly = double(T.('anomaly'));
category = double(T.('category'));
action = double(T.('action'));
clear T
save(target, 'X', 'names', 'time', 'sample', 'anomaly', 'category', 'action', '-v7.3');
fprintf('rows %d, signals %d, samples %d\n', size(X, 1), size(X, 2), numel(unique(sample)));
