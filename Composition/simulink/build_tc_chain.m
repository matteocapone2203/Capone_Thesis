function build_tc_chain(model)
%BUILD_TC_CHAIN Build the Simulink model of the telemetry acquisition chain.
%
%   build_tc_chain() creates tc_chain.slx in the folder of this file;
%   build_tc_chain(name) uses another model name.
%
%   The model reads the slow composite (tc_slow) and the impulse train
%   (tc_imp) from the workspace as [time, value] matrices and adds the
%   stochastic texture of the paired real window:
%     - AR(1) noise: Random Number -> Discrete Filter sqrt(1-phi^2)/(1-phi z^-1) -> Gain sigma
%     - periodic component: Sine Wave (amplitude tc_per_a, period tc_per_p samples)
%     - toggles (up and down): two-state Markov switch, onset probability rho,
%       release probability 1/lambda; the toggled sample either takes the
%       absolute level lvl (abs = 1) or is shifted by amp (abs = 0)
%     - isolated impulses: added from tc_imp
%     - quantizer of step tc_q with offset tc_qoff (step 0 disables it)
%   All parameters are base-workspace variables named tc_*; see run_tc_chain.m.
%   The sample time is one sample (Ts = 1), so the model time is the sample index.

if nargin < 1
    model = 'tc_chain';
end
here = fileparts(mfilename('fullpath'));
if bdIsLoaded(model)
    close_system(model, 0);
end
new_system(model);
set_param(model, 'Solver', 'FixedStepDiscrete', 'FixedStep', '1', 'StartTime', '0', ...
    'StopTime', 'tc_n-1', 'SaveOutput', 'off', 'SaveTime', 'off', 'ReturnWorkspaceOutputs', 'on');

% Slow composite and impulse train.
add(model, 'simulink/Sources/From Workspace', 'Slow', [30 40 110 70], ...
    'VariableName', 'tc_slow', 'SampleTime', '1', 'Interpolate', 'off', 'OutputAfterFinalValue', 'Holding final value');
add(model, 'simulink/Sources/From Workspace', 'Impulses', [30 520 110 550], ...
    'VariableName', 'tc_imp', 'SampleTime', '1', 'Interpolate', 'off', 'OutputAfterFinalValue', 'Holding final value');

% AR(1) noise.
add(model, 'simulink/Sources/Random Number', 'WhiteNoise', [30 110 80 140], ...
    'Mean', '0', 'Variance', '1', 'Seed', 'tc_seed_noise', 'SampleTime', '1');
add(model, 'simulink/Discrete/Discrete Filter', 'AR1', [120 105 220 145], ...
    'Numerator', 'sqrt(1-tc_phi^2)', 'Denominator', '[1 -tc_phi]', 'SampleTime', '1');
add(model, 'simulink/Math Operations/Gain', 'Sigma', [250 110 290 140], 'Gain', 'tc_sigma');
add_line(model, 'WhiteNoise/1', 'AR1/1');
add_line(model, 'AR1/1', 'Sigma/1');

% Periodic component.
add(model, 'simulink/Sources/Sine Wave', 'Periodic', [30 180 80 210], ...
    'SineType', 'Time based', 'Amplitude', 'tc_per_a', 'Frequency', '2*pi/max(tc_per_p,1)', ...
    'Phase', 'tc_per_phase', 'SampleTime', '1');

add(model, 'simulink/Math Operations/Sum', 'SumBase', [340 40 370 220], 'Inputs', '+++');
add_line(model, 'Slow/1', 'SumBase/1');
add_line(model, 'Sigma/1', 'SumBase/2');
add_line(model, 'Periodic/1', 'SumBase/3');

% Toggles, upward then downward, applied in this order as in the chain.
prev = 'SumBase/1';
y0 = 260;
for side = {'up', 'dn'}
    s = side{1};
    blk = toggle_block(model, s, [30 y0]);
    prev = toggle_apply(model, s, prev, blk, [420 y0]);
    y0 = y0 + 130;
end

% Impulses and quantizer.
add(model, 'simulink/Math Operations/Sum', 'SumImp', [760 500 790 560], 'Inputs', '++');
add_line(model, prev, 'SumImp/1');
add_line(model, 'Impulses/1', 'SumImp/2');
add(model, 'simulink/Math Operations/Bias', 'QOffIn', [830 515 880 545], 'Bias', '-tc_qoff');
add(model, 'simulink/Discontinuities/Quantizer', 'Quantizer', [910 515 960 545], ...
    'QuantizationInterval', 'max(tc_q,eps)');
add(model, 'simulink/Math Operations/Bias', 'QOffOut', [990 515 1040 545], 'Bias', 'tc_qoff');
add(model, 'simulink/Signal Routing/Switch', 'QOn', [1080 490 1120 570], ...
    'Criteria', 'u2 > Threshold', 'Threshold', '0.5');
add(model, 'simulink/Sources/Constant', 'QFlag', [990 580 1040 600], 'Value', 'double(tc_q>0)');
add_line(model, 'SumImp/1', 'QOffIn/1');
add_line(model, 'QOffIn/1', 'Quantizer/1');
add_line(model, 'Quantizer/1', 'QOffOut/1');
add_line(model, 'QOffOut/1', 'QOn/1');
add_line(model, 'QFlag/1', 'QOn/2');
add_line(model, 'SumImp/1', 'QOn/3');
add(model, 'simulink/Sinks/To Workspace', 'Out', [1160 515 1230 545], ...
    'VariableName', 'tc_out', 'SaveFormat', 'Array', 'SampleTime', '1');
add_line(model, 'QOn/1', 'Out/1');

save_system(model, fullfile(here, [model '.slx']));
close_system(model, 0);
end


function add(model, lib, name, pos, varargin)
add_block(lib, [model '/' name], 'Position', pos, varargin{:});
end


function name = toggle_block(model, s, xy)
% Two-state Markov switch: on(k) = onset(k) OR (on(k-1) AND hold(k)).
x = xy(1); y = xy(2);
add(model, 'simulink/Sources/Uniform Random Number', ['UOn_' s], [x y x+50 y+30], ...
    'Minimum', '0', 'Maximum', '1', 'Seed', ['tc_seed_on_' s], 'SampleTime', '1');
add(model, 'simulink/Sources/Uniform Random Number', ['UHold_' s], [x y+50 x+50 y+80], ...
    'Minimum', '0', 'Maximum', '1', 'Seed', ['tc_seed_hold_' s], 'SampleTime', '1');
add(model, 'simulink/Logic and Bit Operations/Compare To Constant', ['Onset_' s], [x+80 y x+130 y+30], ...
    'relop', '<', 'const', ['tc_rho_' s]);
add(model, 'simulink/Logic and Bit Operations/Compare To Constant', ['Hold_' s], [x+80 y+50 x+130 y+80], ...
    'relop', '<', 'const', ['1-1/max(tc_lam_' s ',1)']);
add(model, 'simulink/Logic and Bit Operations/Logical Operator', ['And_' s], [x+170 y+45 x+200 y+90], 'Operator', 'AND');
add(model, 'simulink/Logic and Bit Operations/Logical Operator', ['Or_' s], [x+230 y x+260 y+50], 'Operator', 'OR');
add(model, 'simulink/Discrete/Unit Delay', ['State_' s], [x+230 y+90 x+260 y+115], ...
    'InitialCondition', 'false', 'SampleTime', '1');
add(model, 'simulink/Signal Attributes/Data Type Conversion', ['On_' s], [x+290 y+10 x+340 y+40], ...
    'OutDataTypeStr', 'double');
add_line(model, ['UOn_' s '/1'], ['Onset_' s '/1']);
add_line(model, ['UHold_' s '/1'], ['Hold_' s '/1']);
add_line(model, ['Hold_' s '/1'], ['And_' s '/2']);
add_line(model, ['State_' s '/1'], ['And_' s '/1']);
add_line(model, ['Onset_' s '/1'], ['Or_' s '/1']);
add_line(model, ['And_' s '/1'], ['Or_' s '/2']);
add_line(model, ['Or_' s '/1'], ['State_' s '/1']);
add_line(model, ['Or_' s '/1'], ['On_' s '/1']);
name = ['On_' s '/1'];
end


function out = toggle_apply(model, s, in, onport, xy)
% Additive shift amp*on (relative toggles) or switch to the level lvl (absolute toggles).
x = xy(1); y = xy(2);
add(model, 'simulink/Math Operations/Gain', ['Amp_' s], [x y x+50 y+30], 'Gain', ['tc_amp_' s '*(1-tc_abs_' s ')']);
add(model, 'simulink/Math Operations/Sum', ['Add_' s], [x+90 y-20 x+120 y+40], 'Inputs', '++');
add(model, 'simulink/Math Operations/Gain', ['AbsOn_' s], [x y+50 x+50 y+80], 'Gain', ['tc_abs_' s]);
add(model, 'simulink/Sources/Constant', ['Level_' s], [x+90 y+60 x+130 y+80], 'Value', ['tc_lvl_' s]);
add(model, 'simulink/Signal Routing/Switch', ['Sel_' s], [x+170 y-10 x+210 y+80], ...
    'Criteria', 'u2 > Threshold', 'Threshold', '0.5');
add_line(model, onport, ['Amp_' s '/1']);
add_line(model, onport, ['AbsOn_' s '/1']);
add_line(model, in, ['Add_' s '/1']);
add_line(model, ['Amp_' s '/1'], ['Add_' s '/2']);
add_line(model, ['Level_' s '/1'], ['Sel_' s '/1']);
add_line(model, ['AbsOn_' s '/1'], ['Sel_' s '/2']);
add_line(model, ['Add_' s '/1'], ['Sel_' s '/3']);
out = ['Sel_' s '/1'];
end
