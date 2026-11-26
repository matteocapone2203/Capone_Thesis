function build_sat_injection(model)
%BUILD_SAT_INJECTION Satellite model with block-based fault injection and acquisition chain.
%
%   build_sat_injection() loads the copy of the satellite model in
%   sat_model\provapertesi.slx and saves an extended copy as
%   sat_model\provapertesi_inj.slx; build_sat_injection(name) uses another
%   name for the extended copy. provapertesi.slx itself is not modified.
%
%   The added blocks act on the logged channel only (open loop): the
%   attitude control keeps reading the unfaulted estimate w_est, so the
%   satellite trajectory is the nominal one. Top-level chain:
%
%     From [w] -> Rate Transition (inj_Tw) -> Selector (axis inj_axis)
%       -> "Sfondo"           satellite angular rate in window units:
%                             left of the interval  c0_l + c1_l*k + g_l*w(k)
%                             right of the interval c0_r + c1_r*k + g_r*w(k)
%                             (k = t/inj_Tw is the sample index)
%       -> "Iniezione guasto" Digital Clock, Compare To Constant (t >= t0) and
%                             (t <= t1), AND, 1-D Lookup Table with the
%                             generated segment on u = (t-t0)/(t1-t0), Switch;
%                             replace mode (inj_add = 0) outputs the segment,
%                             additive mode (inj_add = 1) adds its deviation
%                             from the first value to the background
%       -> "Catena di misura" the blocks of tc_chain.slx (AR(1) noise,
%                             periodic component, toggles, impulses,
%                             quantizer) at sample time inj_Tw
%       -> To Workspace inj_out
%   The intermediate signals are logged as inj_w (three axes at inj_Tw),
%   inj_bg (background) and inj_slow (background with the fault).
%   All parameters are base-workspace variables named inj_* and tc_*; see
%   run_sat_injection.m. inj_Tw must be an integer multiple of the solver
%   step sm.step_size.

if nargin < 1
    model = 'provapertesi_inj';
end
here = fileparts(mfilename('fullpath'));
sat_dir = fullfile(here, 'sat_model');
addpath(here);
addpath(fullfile(sat_dir, 'functionsTesi'));
addpath(fullfile(sat_dir, 'subsystemsTesi'));
if ~exist(fullfile(here, 'tc_chain.slx'), 'file')
    build_tc_chain('tc_chain');
end
for name = {model, 'provapertesi', 'tc_chain'}
    if bdIsLoaded(name{1})
        close_system(name{1}, 0);
    end
end
load_system(fullfile(sat_dir, 'provapertesi.slx'));
save_system('provapertesi', fullfile(sat_dir, [model '.slx']));
close_system('provapertesi', 0);
load_system(fullfile(sat_dir, [model '.slx']));
m = model;

x0 = 900; y0 = 760;
add(m, 'simulink/Signal Routing/From', 'InjFrom_w', [x0 y0 x0+40 y0+28], 'GotoTag', 'w');
add(m, 'simulink/Signal Attributes/Rate Transition', 'InjRate', [x0+80 y0-6 x0+130 y0+34], ...
    'OutPortSampleTime', 'inj_Tw', 'Integrity', 'on', 'Deterministic', 'on');
add(m, 'simulink/Signal Routing/Selector', 'InjAxis', [x0+170 y0-6 x0+210 y0+34], ...
    'NumberOfDimensions', '1', 'IndexOptions', 'Index vector (dialog)', 'Indices', 'inj_axis', ...
    'InputPortWidth', '3');
add(m, 'simulink/Sinks/To Workspace', 'InjLog_w', [x0+170 y0+60 x0+250 y0+85], ...
    'VariableName', 'inj_w', 'SaveFormat', 'Array', 'SampleTime', 'inj_Tw');
add_line(m, 'InjFrom_w/1', 'InjRate/1');
add_line(m, 'InjRate/1', 'InjAxis/1');
add_line(m, 'InjRate/1', 'InjLog_w/1');

background(m, 'Sfondo', [x0+260 y0-10 x0+360 y0+40]);
injection(m, 'Iniezione guasto', [x0+410 y0-10 x0+510 y0+40]);
chain(m, 'Catena di misura', [x0+560 y0-10 x0+660 y0+40]);
add(m, 'simulink/Sinks/To Workspace', 'InjLog_bg', [x0+410 y0+60 x0+490 y0+85], ...
    'VariableName', 'inj_bg', 'SaveFormat', 'Array', 'SampleTime', 'inj_Tw');
add(m, 'simulink/Sinks/To Workspace', 'InjLog_slow', [x0+560 y0+60 x0+640 y0+85], ...
    'VariableName', 'inj_slow', 'SaveFormat', 'Array', 'SampleTime', 'inj_Tw');
add(m, 'simulink/Sinks/To Workspace', 'InjLog_out', [x0+710 y0 x0+790 y0+25], ...
    'VariableName', 'inj_out', 'SaveFormat', 'Array', 'SampleTime', 'inj_Tw');
add_line(m, 'InjAxis/1', 'Sfondo/1');
add_line(m, 'Sfondo/1', 'Iniezione guasto/1');
add_line(m, 'Sfondo/1', 'InjLog_bg/1');
add_line(m, 'Iniezione guasto/1', 'Catena di misura/1');
add_line(m, 'Iniezione guasto/1', 'InjLog_slow/1');
add_line(m, 'Catena di misura/1', 'InjLog_out/1');

save_system(m);
close_system(m, 0);
close_system('tc_chain', 0);
end


function add(model, lib, name, pos, varargin)
add_block(lib, [model '/' name], 'Position', pos, varargin{:});
end


function background(m, name, pos)
% Piecewise background: one affine map of the angular rate on each side of the interval.
s = [m '/' name];
add_block('simulink/Ports & Subsystems/Subsystem', s, 'Position', pos);
delete_line(s, 'In1/1', 'Out1/1');
delete_block([s '/In1']);
delete_block([s '/Out1']);
add(s, 'simulink/Sources/In1', 'w', [20 100 50 114]);
add(s, 'simulink/Sources/Digital Clock', 'Clock', [20 30 60 50], 'SampleTime', 'inj_Tw');
add(s, 'simulink/Math Operations/Gain', 'Index', [90 25 130 55], 'Gain', '1/inj_Tw');
add_line(s, 'Clock/1', 'Index/1');
y = 0;
for side = {'l', 'r'}
    c = side{1};
    add(s, 'simulink/Math Operations/Gain', ['Slope_' c], [180 20+y 230 50+y], 'Gain', ['inj_c1_' c]);
    add(s, 'simulink/Math Operations/Gain', ['Spread_' c], [180 90+y 230 120+y], 'Gain', ['inj_g_' c]);
    add(s, 'simulink/Sources/Constant', ['Level_' c], [180 60+y 230 80+y], 'Value', ['inj_c0_' c]);
    add(s, 'simulink/Math Operations/Sum', ['Side_' c], [280 30+y 310 110+y], 'Inputs', '+++');
    add_line(s, 'Index/1', ['Slope_' c '/1']);
    add_line(s, 'w/1', ['Spread_' c '/1']);
    add_line(s, ['Slope_' c '/1'], ['Side_' c '/1']);
    add_line(s, ['Level_' c '/1'], ['Side_' c '/2']);
    add_line(s, ['Spread_' c '/1'], ['Side_' c '/3']);
    y = y + 150;
end
add(s, 'simulink/Logic and Bit Operations/Compare To Constant', 'Left', [180 300 230 330], ...
    'relop', '<', 'const', 'inj_lo - 0.5');
add(s, 'simulink/Signal Routing/Switch', 'SelSide', [360 60 400 260], ...
    'Criteria', 'u2 > Threshold', 'Threshold', '0.5');
add(s, 'simulink/Sinks/Out1', 'bg', [440 153 470 167]);
add_line(s, 'Index/1', 'Left/1');
add_line(s, 'Side_l/1', 'SelSide/1');
add_line(s, 'Left/1', 'SelSide/2');
add_line(s, 'Side_r/1', 'SelSide/3');
add_line(s, 'SelSide/1', 'bg/1');
end


function injection(m, name, pos)
% Time-window fault injection: lookup table of the generated segment, replace or additive mode.
s = [m '/' name];
add_block('simulink/Ports & Subsystems/Subsystem', s, 'Position', pos);
delete_line(s, 'In1/1', 'Out1/1');
delete_block([s '/In1']);
delete_block([s '/Out1']);
add(s, 'simulink/Sources/In1', 'nominal', [20 240 50 254]);
add(s, 'simulink/Sources/Digital Clock', 'Clock', [20 40 60 60], 'SampleTime', 'inj_Tw');
add(s, 'simulink/Logic and Bit Operations/Compare To Constant', 'AfterStart', [110 20 160 50], ...
    'relop', '>=', 'const', 'inj_t0 - inj_Tw/2');
add(s, 'simulink/Logic and Bit Operations/Compare To Constant', 'BeforeEnd', [110 70 160 100], ...
    'relop', '<=', 'const', 'inj_t1 + inj_Tw/2');
add(s, 'simulink/Logic and Bit Operations/Logical Operator', 'Active', [200 35 230 85], 'Operator', 'AND');
add(s, 'simulink/Math Operations/Bias', 'FromStart', [110 130 160 160], 'Bias', '-inj_t0');
add(s, 'simulink/Math Operations/Gain', 'Phase', [190 130 240 160], 'Gain', '1/max(inj_t1-inj_t0, inj_Tw)');
add(s, 'simulink/Lookup Tables/1-D Lookup Table', 'Segment', [280 125 340 165], ...
    'Table', 'inj_seg', 'BreakpointsForDimension1', 'linspace(0,1,numel(inj_seg))', ...
    'InterpMethod', 'Linear point-slope', 'ExtrapMethod', 'Clip');
add(s, 'simulink/Math Operations/Bias', 'Deviation', [180 230 230 260], 'Bias', '-inj_seg(1)');
add(s, 'simulink/Math Operations/Gain', 'Additive', [260 230 310 260], 'Gain', 'inj_add');
add(s, 'simulink/Math Operations/Sum', 'Faulted', [370 140 400 250], 'Inputs', '++');
add(s, 'simulink/Signal Routing/Switch', 'Inject', [450 60 490 260], ...
    'Criteria', 'u2 > Threshold', 'Threshold', '0.5');
add(s, 'simulink/Signal Attributes/Data Type Conversion', 'ActiveD', [260 45 310 75], 'OutDataTypeStr', 'double');
add(s, 'simulink/Sinks/Out1', 'faulted', [530 153 560 167]);
add_line(s, 'Clock/1', 'AfterStart/1');
add_line(s, 'Clock/1', 'BeforeEnd/1');
add_line(s, 'AfterStart/1', 'Active/1');
add_line(s, 'BeforeEnd/1', 'Active/2');
add_line(s, 'Active/1', 'ActiveD/1');
add_line(s, 'Clock/1', 'FromStart/1');
add_line(s, 'FromStart/1', 'Phase/1');
add_line(s, 'Phase/1', 'Segment/1');
add_line(s, 'nominal/1', 'Deviation/1');
add_line(s, 'Deviation/1', 'Additive/1');
add_line(s, 'Segment/1', 'Faulted/1');
add_line(s, 'Additive/1', 'Faulted/2');
add_line(s, 'Faulted/1', 'Inject/1');
add_line(s, 'ActiveD/1', 'Inject/2');
add_line(s, 'nominal/1', 'Inject/3');
add_line(s, 'Inject/1', 'faulted/1');
end


function chain(m, name, pos)
% Blocks of tc_chain.slx with an inport in place of the slow composite and sample time inj_Tw.
s = [m '/' name];
add_block('simulink/Ports & Subsystems/Subsystem', s, 'Position', pos);
delete_line(s, 'In1/1', 'Out1/1');
delete_block([s '/In1']);
delete_block([s '/Out1']);
load_system('tc_chain');
Simulink.BlockDiagram.copyContentsToSubsystem('tc_chain', s);
pos_in = get_param([s '/Slow'], 'Position');
delete_line(s, 'Slow/1', 'SumBase/1');
delete_block([s '/Slow']);
add_block('simulink/Sources/In1', [s '/slow'], 'Position', pos_in);
add_line(s, 'slow/1', 'SumBase/1');
pos_out = get_param([s '/Out'], 'Position');
delete_line(s, 'QOn/1', 'Out/1');
delete_block([s '/Out']);
add_block('simulink/Sinks/Out1', [s '/out'], 'Position', pos_out);
add_line(s, 'QOn/1', 'out/1');
blocks = find_system(s, 'SearchDepth', 1, 'Type', 'Block');
for i = 1:numel(blocks)
    if isfield(get_param(blocks{i}, 'ObjectParameters'), 'SampleTime') && strcmp(get_param(blocks{i}, 'SampleTime'), '1')
        set_param(blocks{i}, 'SampleTime', 'inj_Tw');
    end
end
% The periodic component keeps its period in samples.
set_param([s '/Periodic'], 'Frequency', '2*pi/(max(tc_per_p,1)*inj_Tw)');
end
