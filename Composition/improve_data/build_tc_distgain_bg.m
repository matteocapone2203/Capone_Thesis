function build_tc_distgain_bg(model)
%BUILD_TC_DISTGAIN_BG Distance gain of the window background and range saturation.
%
%   build_tc_distgain_bg() creates tc_distgain_bg.slx in the folder of this file;
%   build_tc_distgain_bg(name) uses another model name.
%
%   Window background: Constant tc_d -> Gain (-1/tc_s) -> Math Function exp ->
%   Gain (tc_gn - tc_gf) -> Bias (tc_gf) -> Product with From Workspace tc_u ->
%   Gain (tc_dev) -> Sum with Constant tc_level and Digital Clock -> Gain
%   (tc_slope) -> Gain (tc_sc) -> Bias (tc_rmin) -> To Workspace tc_b.
%   Saturation: From Workspace tc_z, tc_zb, tc_zt -> Sum (zt - z + zb) ->
%   Saturation (tc_lo, tc_hi) -> Sum (z + saturated - zb) -> To Workspace tc_out.
%   Fixed-step discrete solver, step 1, stop time tc_n - 1. See
%   simcheck_distgain_run.m.

if nargin < 1
    model = 'tc_distgain_bg';
end
here = fileparts(mfilename('fullpath'));
if bdIsLoaded(model)
    close_system(model, 0);
end
new_system(model);
set_param(model, 'Solver', 'FixedStepDiscrete', 'FixedStep', '1', 'StartTime', '0', 'StopTime', 'tc_n-1');
fw = {'SampleTime', '1', 'Interpolate', 'off', 'OutputAfterFinalValue', 'Holding final value'};
% Window background with the distance gain.
add_block('simulink/Sources/Constant', [model '/Distance'], 'Position', [40 40 100 70], 'Value', 'tc_d');
add_block('simulink/Math Operations/Gain', [model '/PerScale'], 'Position', [130 40 180 70], 'Gain', '-1/tc_s');
add_block('simulink/Math Operations/Math Function', [model '/Decay'], 'Position', [210 40 260 70], ...
    'Operator', 'exp');
add_block('simulink/Math Operations/Gain', [model '/NearMinusFar'], 'Position', [290 40 340 70], ...
    'Gain', 'tc_gn-tc_gf');
add_block('simulink/Math Operations/Bias', [model '/Far'], 'Position', [370 40 420 70], 'Bias', 'tc_gf');
add_block('simulink/Sources/From Workspace', [model '/Unit'], 'Position', [370 110 450 140], ...
    'VariableName', 'tc_u', fw{:});
add_block('simulink/Math Operations/Product', [model '/SlowGain'], 'Position', [480 50 510 130]);
add_block('simulink/Math Operations/Gain', [model '/Dev'], 'Position', [540 75 590 105], 'Gain', 'tc_dev');
add_block('simulink/Sources/Digital Clock', [model '/Clock'], 'Position', [380 180 430 210], 'SampleTime', '1');
add_block('simulink/Math Operations/Gain', [model '/Slope'], 'Position', [460 180 510 210], 'Gain', 'tc_slope');
add_block('simulink/Sources/Constant', [model '/Level'], 'Position', [460 240 510 270], 'Value', 'tc_level');
add_block('simulink/Math Operations/Sum', [model '/Window'], 'Position', [630 80 660 250], 'Inputs', '+++');
add_block('simulink/Math Operations/Gain', [model '/Scale'], 'Position', [690 150 740 180], 'Gain', 'tc_sc');
add_block('simulink/Math Operations/Bias', [model '/RawMin'], 'Position', [770 150 820 180], 'Bias', 'tc_rmin');
add_block('simulink/Sinks/To Workspace', [model '/WindowOut'], 'Position', [850 150 930 180], ...
    'VariableName', 'tc_b', 'SaveFormat', 'Array', 'SampleTime', '1');
add_line(model, 'Distance/1', 'PerScale/1');
add_line(model, 'PerScale/1', 'Decay/1');
add_line(model, 'Decay/1', 'NearMinusFar/1');
add_line(model, 'NearMinusFar/1', 'Far/1');
add_line(model, 'Far/1', 'SlowGain/1');
add_line(model, 'Unit/1', 'SlowGain/2');
add_line(model, 'SlowGain/1', 'Dev/1');
add_line(model, 'Clock/1', 'Slope/1');
add_line(model, 'Level/1', 'Window/1');
add_line(model, 'Slope/1', 'Window/2');
add_line(model, 'Dev/1', 'Window/3');
add_line(model, 'Window/1', 'Scale/1');
add_line(model, 'Scale/1', 'RawMin/1');
add_line(model, 'RawMin/1', 'WindowOut/1');
% Range saturation of the textured background, fault shapes added unchanged.
add_block('simulink/Sources/From Workspace', [model '/PartIn'], 'Position', [40 340 120 370], ...
    'VariableName', 'tc_z', fw{:});
add_block('simulink/Sources/From Workspace', [model '/PartBg'], 'Position', [40 400 120 430], ...
    'VariableName', 'tc_zb', fw{:});
add_block('simulink/Sources/From Workspace', [model '/ChainOut'], 'Position', [40 460 120 490], ...
    'VariableName', 'tc_zt', fw{:});
add_block('simulink/Math Operations/Sum', [model '/TexturedBg'], 'Position', [180 390 210 480], ...
    'Inputs', '+-+');
add_block('simulink/Discontinuities/Saturation', [model '/RangeSat'], 'Position', [250 420 300 450], ...
    'UpperLimit', 'tc_hi', 'LowerLimit', 'tc_lo');
add_block('simulink/Math Operations/Sum', [model '/Restore'], 'Position', [350 340 380 460], ...
    'Inputs', '++-');
add_block('simulink/Sinks/To Workspace', [model '/SatOut'], 'Position', [420 385 500 415], ...
    'VariableName', 'tc_out', 'SaveFormat', 'Array', 'SampleTime', '1');
add_line(model, 'ChainOut/1', 'TexturedBg/1');
add_line(model, 'PartIn/1', 'TexturedBg/2');
add_line(model, 'PartBg/1', 'TexturedBg/3');
add_line(model, 'TexturedBg/1', 'RangeSat/1');
add_line(model, 'PartIn/1', 'Restore/1');
add_line(model, 'RangeSat/1', 'Restore/2');
add_line(model, 'PartBg/1', 'Restore/3');
add_line(model, 'Restore/1', 'SatOut/1');
save_system(model, fullfile(here, [model '.slx']));
close_system(model, 0);
end
