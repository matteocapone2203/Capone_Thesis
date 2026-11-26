function build_tc_toggle_level_bg(model)
%BUILD_TC_TOGGLE_LEVEL_BG Toggles on a fixed level of the owned-part texture.
%
%   build_tc_toggle_level_bg() creates tc_toggle_level_bg.slx in the folder of
%   this file; build_tc_toggle_level_bg(name) uses another model name.
%
%   Moving mean: From Workspace tc_y (part padded by the nearest value) ->
%   Discrete FIR Filter (tc_span coefficients 1/tc_span) -> To Workspace tc_base.
%   Toggles: Delay (tc_half) on tc_y, tc_tup, tc_tdn; Bias (tc_aup) and Bias
%   (tc_adn) on the moving mean; Switch (tc_tup > 0.5) between the raised level
%   and the delayed part; Switch (tc_tdn > 0.5) between the lowered level and the
%   first switch -> To Workspace tc_out. Fixed-step discrete solver, step 1,
%   stop time tc_n - 1. The causal filter output at sample m + 2*tc_half is the
%   centered moving mean at sample m. See simcheck_toggle_level_run.m.

if nargin < 1
    model = 'tc_toggle_level_bg';
end
here = fileparts(mfilename('fullpath'));
if bdIsLoaded(model)
    close_system(model, 0);
end
new_system(model);
set_param(model, 'Solver', 'FixedStepDiscrete', 'FixedStep', '1', 'StartTime', '0', 'StopTime', 'tc_n-1');
fw = {'SampleTime', '1', 'Interpolate', 'off', 'OutputAfterFinalValue', 'Holding final value'};
add_block('simulink/Sources/From Workspace', [model '/Part'], 'Position', [40 40 120 70], ...
    'VariableName', 'tc_y', fw{:});
add_block('simulink/Sources/From Workspace', [model '/ToggleUp'], 'Position', [40 200 120 230], ...
    'VariableName', 'tc_tup', fw{:});
add_block('simulink/Sources/From Workspace', [model '/ToggleDown'], 'Position', [40 300 120 330], ...
    'VariableName', 'tc_tdn', fw{:});
add_block('simulink/Discrete/Discrete FIR Filter', [model '/MovingMean'], 'Position', [170 30 250 80], ...
    'Coefficients', 'ones(1,tc_span)/tc_span');
add_block('simulink/Sinks/To Workspace', [model '/BaseOut'], 'Position', [600 20 680 50], ...
    'VariableName', 'tc_base', 'SaveFormat', 'Array', 'SampleTime', '1');
add_block('simulink/Math Operations/Bias', [model '/RaisedLevel'], 'Position', [300 80 350 110], 'Bias', 'tc_aup');
add_block('simulink/Math Operations/Bias', [model '/LoweredLevel'], 'Position', [300 260 350 290], 'Bias', 'tc_adn');
add_block('simulink/Discrete/Delay', [model '/DelayPart'], 'Position', [170 120 230 150], ...
    'DelayLength', 'tc_half', 'InitialCondition', '0');
add_block('simulink/Discrete/Delay', [model '/DelayUp'], 'Position', [170 200 230 230], ...
    'DelayLength', 'tc_half', 'InitialCondition', '0');
add_block('simulink/Discrete/Delay', [model '/DelayDown'], 'Position', [170 300 230 330], ...
    'DelayLength', 'tc_half', 'InitialCondition', '0');
add_block('simulink/Signal Routing/Switch', [model '/SwitchUp'], 'Position', [400 90 440 160], ...
    'Criteria', 'u2 > Threshold', 'Threshold', '0.5');
add_block('simulink/Signal Routing/Switch', [model '/SwitchDown'], 'Position', [500 200 540 300], ...
    'Criteria', 'u2 > Threshold', 'Threshold', '0.5');
add_block('simulink/Sinks/To Workspace', [model '/Out'], 'Position', [600 235 680 265], ...
    'VariableName', 'tc_out', 'SaveFormat', 'Array', 'SampleTime', '1');
add_line(model, 'Part/1', 'MovingMean/1');
add_line(model, 'Part/1', 'DelayPart/1');
add_line(model, 'MovingMean/1', 'BaseOut/1');
add_line(model, 'MovingMean/1', 'RaisedLevel/1');
add_line(model, 'MovingMean/1', 'LoweredLevel/1');
add_line(model, 'ToggleUp/1', 'DelayUp/1');
add_line(model, 'ToggleDown/1', 'DelayDown/1');
add_line(model, 'RaisedLevel/1', 'SwitchUp/1');
add_line(model, 'DelayUp/1', 'SwitchUp/2');
add_line(model, 'DelayPart/1', 'SwitchUp/3');
add_line(model, 'LoweredLevel/1', 'SwitchDown/1');
add_line(model, 'DelayDown/1', 'SwitchDown/2');
add_line(model, 'SwitchUp/1', 'SwitchDown/3');
add_line(model, 'SwitchDown/1', 'Out/1');
save_system(model, fullfile(here, [model '.slx']));
close_system(model, 0);
end
