function build_tc_slowgain_bg(model)
%BUILD_TC_SLOWGAIN_BG Slow part of the background with a gain on its deviation term.
%
%   build_tc_slowgain_bg() creates tc_slowgain_bg.slx in the folder of this file;
%   build_tc_slowgain_bg(name) uses another model name.
%
%   From Workspace tc_trend ([time, level + slope * t]) and From Workspace
%   tc_unit ([time, unit deviation of the shaped satellite signal]) -> Gain
%   tc_gd (gain times the fitted deviation) on the unit deviation -> Sum ->
%   To Workspace tc_out (array). Fixed-step discrete solver, step 1, stop time
%   tc_n - 1. See simcheck_slowgain_run.m.

if nargin < 1
    model = 'tc_slowgain_bg';
end
here = fileparts(mfilename('fullpath'));
if bdIsLoaded(model)
    close_system(model, 0);
end
new_system(model);
set_param(model, 'Solver', 'FixedStepDiscrete', 'FixedStep', '1', 'StartTime', '0', 'StopTime', 'tc_n-1');
add_block('simulink/Sources/From Workspace', [model '/Trend'], 'Position', [40 40 120 70], ...
    'VariableName', 'tc_trend', 'SampleTime', '1', 'Interpolate', 'off', ...
    'OutputAfterFinalValue', 'Holding final value');
add_block('simulink/Sources/From Workspace', [model '/UnitDev'], 'Position', [40 120 120 150], ...
    'VariableName', 'tc_unit', 'SampleTime', '1', 'Interpolate', 'off', ...
    'OutputAfterFinalValue', 'Holding final value');
add_block('simulink/Math Operations/Gain', [model '/SlowGain'], 'Position', [170 120 230 150], ...
    'Gain', 'tc_gd');
add_block('simulink/Math Operations/Sum', [model '/Add'], 'Position', [280 70 310 120], ...
    'Inputs', '++');
add_block('simulink/Sinks/To Workspace', [model '/SlowOut'], 'Position', [360 80 440 110], ...
    'VariableName', 'tc_out', 'SaveFormat', 'Array', 'SampleTime', '1');
add_line(model, 'Trend/1', 'Add/1');
add_line(model, 'UnitDev/1', 'SlowGain/1');
add_line(model, 'SlowGain/1', 'Add/2');
add_line(model, 'Add/1', 'SlowOut/1');
save_system(model, fullfile(here, [model '.slx']));
close_system(model, 0);
end
