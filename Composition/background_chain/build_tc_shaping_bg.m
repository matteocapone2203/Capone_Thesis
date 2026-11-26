function build_tc_shaping_bg(model)
%BUILD_TC_SHAPING_BG Shaping filter of the satellite signal for the corrected background.
%
%   build_tc_shaping_bg() creates tc_shaping_bg.slx in the folder of this file;
%   build_tc_shaping_bg(name) uses another model name.
%
%   From Workspace tc_u ([time, value], one value per sample) -> Discrete FIR
%   Filter with coefficients tc_fir (direct form, one coefficient per lag) ->
%   To Workspace tc_y (array). Fixed-step discrete solver, step 1, stop time
%   tc_n - 1. See run_tc_shaping_bg.m.

if nargin < 1
    model = 'tc_shaping_bg';
end
here = fileparts(mfilename('fullpath'));
if bdIsLoaded(model)
    close_system(model, 0);
end
new_system(model);
set_param(model, 'Solver', 'FixedStepDiscrete', 'FixedStep', '1', 'StartTime', '0', 'StopTime', 'tc_n-1');
add_block('simulink/Sources/From Workspace', [model '/SatIn'], 'Position', [40 60 120 90], ...
    'VariableName', 'tc_u', 'SampleTime', '1', 'Interpolate', 'off', ...
    'OutputAfterFinalValue', 'Holding final value');
add_block('simulink/Discrete/Discrete FIR Filter', [model '/Shaping'], 'Position', [180 55 280 95], ...
    'Coefficients', 'tc_fir', 'SampleTime', '1');
add_block('simulink/Sinks/To Workspace', [model '/SatOut'], 'Position', [340 60 420 90], ...
    'VariableName', 'tc_y', 'SaveFormat', 'Array', 'SampleTime', '1');
add_line(model, 'SatIn/1', 'Shaping/1');
add_line(model, 'Shaping/1', 'SatOut/1');
save_system(model, fullfile(here, [model '.slx']));
close_system(model, 0);
end
