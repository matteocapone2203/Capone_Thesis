function build_tc_limiter_bg(model)
%BUILD_TC_LIMITER_BG Residual limiter and channel grid after the acquisition chain.
%
%   build_tc_limiter_bg() creates tc_limiter_bg.slx in the folder of this file;
%   build_tc_limiter_bg(name) uses another model name.
%
%   From Workspace tc_z ([time, part before the chain]) and From Workspace
%   tc_zt ([time, chain output before the grid]) -> Sum (zt - z) -> Saturation
%   (tc_lo, tc_hi) -> Sum with z -> To Workspace tc_lim; then Bias (-tc_off) ->
%   Quantizer (tc_qz) -> Bias (tc_off) -> To Workspace tc_out. Fixed-step
%   discrete solver, step 1, stop time tc_n - 1. See simcheck_limiter_run.m.

if nargin < 1
    model = 'tc_limiter_bg';
end
here = fileparts(mfilename('fullpath'));
if bdIsLoaded(model)
    close_system(model, 0);
end
new_system(model);
set_param(model, 'Solver', 'FixedStepDiscrete', 'FixedStep', '1', 'StartTime', '0', 'StopTime', 'tc_n-1');
add_block('simulink/Sources/From Workspace', [model '/PartIn'], 'Position', [40 40 120 70], ...
    'VariableName', 'tc_z', 'SampleTime', '1', 'Interpolate', 'off', ...
    'OutputAfterFinalValue', 'Holding final value');
add_block('simulink/Sources/From Workspace', [model '/ChainOut'], 'Position', [40 120 120 150], ...
    'VariableName', 'tc_zt', 'SampleTime', '1', 'Interpolate', 'off', ...
    'OutputAfterFinalValue', 'Holding final value');
add_block('simulink/Math Operations/Sum', [model '/Residual'], 'Position', [170 110 200 160], ...
    'Inputs', '+-');
add_block('simulink/Discontinuities/Saturation', [model '/Limiter'], 'Position', [240 120 290 150], ...
    'UpperLimit', 'tc_hi', 'LowerLimit', 'tc_lo');
add_block('simulink/Math Operations/Sum', [model '/Restore'], 'Position', [330 60 360 140], ...
    'Inputs', '++');
add_block('simulink/Sinks/To Workspace', [model '/LimOut'], 'Position', [420 20 500 50], ...
    'VariableName', 'tc_lim', 'SaveFormat', 'Array', 'SampleTime', '1');
add_block('simulink/Math Operations/Bias', [model '/ShiftDown'], 'Position', [420 90 470 120], ...
    'Bias', '-tc_off');
add_block('simulink/Discontinuities/Quantizer', [model '/Grid'], 'Position', [500 90 550 120], ...
    'QuantizationInterval', 'tc_qz');
add_block('simulink/Math Operations/Bias', [model '/ShiftUp'], 'Position', [580 90 630 120], ...
    'Bias', 'tc_off');
add_block('simulink/Sinks/To Workspace', [model '/GridOut'], 'Position', [670 90 750 120], ...
    'VariableName', 'tc_out', 'SaveFormat', 'Array', 'SampleTime', '1');
add_line(model, 'ChainOut/1', 'Residual/1');
add_line(model, 'PartIn/1', 'Residual/2');
add_line(model, 'Residual/1', 'Limiter/1');
add_line(model, 'PartIn/1', 'Restore/1');
add_line(model, 'Limiter/1', 'Restore/2');
add_line(model, 'Restore/1', 'LimOut/1');
add_line(model, 'Restore/1', 'ShiftDown/1');
add_line(model, 'ShiftDown/1', 'Grid/1');
add_line(model, 'Grid/1', 'ShiftUp/1');
add_line(model, 'ShiftUp/1', 'GridOut/1');
save_system(model, fullfile(here, [model '.slx']));
close_system(model, 0);
end
