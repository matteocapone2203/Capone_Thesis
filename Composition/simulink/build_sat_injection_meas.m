function build_sat_injection_meas(model)
%BUILD_SAT_INJECTION_MEAS Satellite model with a fault injected on the measured angular rate.
%
%   build_sat_injection_meas() loads the copy of the satellite model in
%   sat_model\provapertesi.slx and saves an extended copy as
%   sat_model\provapertesi_injm.slx; build_sat_injection_meas(name) uses
%   another name. provapertesi.slx itself is not modified.
%
%   The injection subsystem is placed between the gyroscope output of the
%   Star Sensor subsystem (w_est_gyro, port 3) and the Goto block w_est, so
%   with inj_loop = 1 the faulted measurement is the one read by the
%   attitude control and by the CMG logic (closed loop); with inj_loop = 0
%   the control reads the gyroscope output and the fault is only on the
%   logged measurement (telemetry fault, open loop). On the axis selected by the unit vector
%   inj_e, inside [inj_t0, inj_t1]:
%     f(t)  = inj_amp * shape((t - inj_t0) / (inj_t1 - inj_t0))
%     shape = generated segment minus its first value, divided by its
%             largest absolute deviation (1-D Lookup Table, inj_shape)
%     additive mode (inj_rep = 0):  w_meas + f
%     replace mode  (inj_rep = 1):  inj_level + f
%   inj_amp is in rad/s: the magnitude factor times the nominal range of
%   the measured rate (run_sat_injection_meas.m).
%   Logged at inj_Tw: inj_wm (faulted measured rate, three axes), inj_wg
%   (gyroscope output before the injection, three axes) and inj_w (true
%   angular rate of the dynamics, three axes).

if nargin < 1
    model = 'provapertesi_injm';
end
here = fileparts(mfilename('fullpath'));
sat_dir = fullfile(here, 'sat_model');
addpath(fullfile(sat_dir, 'functionsTesi'));
addpath(fullfile(sat_dir, 'subsystemsTesi'));
for name = {model, 'provapertesi'}
    if bdIsLoaded(name{1})
        close_system(name{1}, 0);
    end
end
load_system(fullfile(sat_dir, 'provapertesi.slx'));
save_system('provapertesi', fullfile(sat_dir, [model '.slx']));
close_system('provapertesi', 0);
load_system(fullfile(sat_dir, [model '.slx']));
m = model;

delete_line(m, 'Star Sensor/3', 'Goto/1');
pg = get_param([m '/Goto'], 'Position');
set_param([m '/Goto'], 'Position', pg + [240 0 240 0]);
injection(m, 'Iniezione guasto giroscopio', [pg(1) - 10, pg(2) - 15, pg(1) + 100, pg(4) + 15]);
add_line(m, 'Star Sensor/3', 'Iniezione guasto giroscopio/1', 'autorouting', 'on');
% The control loop reads the faulted rate when inj_loop is nonzero and the
% gyroscope output otherwise (fault on the telemetry only).
add(m, 'simulink/Sources/Constant', 'InjLoop', [pg(1) + 120, pg(4) + 20, pg(1) + 160, pg(4) + 40], 'Value', 'inj_loop');
add(m, 'simulink/Signal Routing/Switch', 'InjLoopSwitch', [pg(1) + 180, pg(2) - 15, pg(1) + 220, pg(4) + 45], ...
    'Criteria', 'u2 ~= 0');
add_line(m, 'Iniezione guasto giroscopio/1', 'InjLoopSwitch/1', 'autorouting', 'on');
add_line(m, 'InjLoop/1', 'InjLoopSwitch/2', 'autorouting', 'on');
add_line(m, 'Star Sensor/3', 'InjLoopSwitch/3', 'autorouting', 'on');
add_line(m, 'InjLoopSwitch/1', 'Goto/1', 'autorouting', 'on');

x0 = pg(1); y0 = pg(4) + 80;
add(m, 'simulink/Signal Attributes/Rate Transition', 'InjRate_wm', [x0+140 y0 x0+190 y0+30], ...
    'OutPortSampleTime', 'inj_Tw', 'Integrity', 'on', 'Deterministic', 'on');
add(m, 'simulink/Sinks/To Workspace', 'InjLog_wm', [x0+230 y0+2 x0+310 y0+28], ...
    'VariableName', 'inj_wm', 'SaveFormat', 'Array', 'SampleTime', 'inj_Tw');
add_line(m, 'Iniezione guasto giroscopio/1', 'InjRate_wm/1', 'autorouting', 'on');
add_line(m, 'InjRate_wm/1', 'InjLog_wm/1');
add(m, 'simulink/Signal Routing/From', 'InjFrom_w', [x0 y0+60 x0+40 y0+88], 'GotoTag', 'w');
add(m, 'simulink/Signal Attributes/Rate Transition', 'InjRate_w', [x0+140 y0+57 x0+190 y0+91], ...
    'OutPortSampleTime', 'inj_Tw', 'Integrity', 'on', 'Deterministic', 'on');
add(m, 'simulink/Sinks/To Workspace', 'InjLog_w', [x0+230 y0+62 x0+310 y0+88], ...
    'VariableName', 'inj_w', 'SaveFormat', 'Array', 'SampleTime', 'inj_Tw');
add_line(m, 'InjFrom_w/1', 'InjRate_w/1');
add_line(m, 'InjRate_w/1', 'InjLog_w/1');
add(m, 'simulink/Signal Attributes/Rate Transition', 'InjRate_wg', [x0+140 y0+117 x0+190 y0+151], ...
    'OutPortSampleTime', 'inj_Tw', 'Integrity', 'on', 'Deterministic', 'on');
add(m, 'simulink/Sinks/To Workspace', 'InjLog_wg', [x0+230 y0+122 x0+310 y0+148], ...
    'VariableName', 'inj_wg', 'SaveFormat', 'Array', 'SampleTime', 'inj_Tw');
add_line(m, 'Star Sensor/3', 'InjRate_wg/1', 'autorouting', 'on');
add_line(m, 'InjRate_wg/1', 'InjLog_wg/1');

save_system(m);
close_system(m, 0);
end


function add(model, lib, name, pos, varargin)
add_block(lib, [model '/' name], 'Position', pos, varargin{:});
end


function injection(m, name, pos)
% Time-window fault on one axis of the measured rate, additive or replace mode.
s = [m '/' name];
add_block('simulink/Ports & Subsystems/Subsystem', s, 'Position', pos);
delete_line(s, 'In1/1', 'Out1/1');
delete_block([s '/In1']);
delete_block([s '/Out1']);
add(s, 'simulink/Sources/In1', 'w_meas', [20 300 50 314]);
add(s, 'simulink/Math Operations/Reshape', 'Flat', [90 295 130 320], 'OutputDimensionality', '1-D array');
add(s, 'simulink/Sources/Digital Clock', 'Clock', [20 40 60 60], 'SampleTime', 'sens.Ts');
add(s, 'simulink/Logic and Bit Operations/Compare To Constant', 'AfterStart', [110 20 160 50], ...
    'relop', '>=', 'const', 'inj_t0');
add(s, 'simulink/Logic and Bit Operations/Compare To Constant', 'BeforeEnd', [110 70 160 100], ...
    'relop', '<=', 'const', 'inj_t1');
add(s, 'simulink/Logic and Bit Operations/Logical Operator', 'Active', [200 35 230 85], 'Operator', 'AND');
add(s, 'simulink/Signal Attributes/Data Type Conversion', 'ActiveD', [260 45 310 75], 'OutDataTypeStr', 'double');
add(s, 'simulink/Math Operations/Bias', 'FromStart', [110 130 160 160], 'Bias', '-inj_t0');
add(s, 'simulink/Math Operations/Gain', 'Phase', [190 130 240 160], 'Gain', '1/max(inj_t1-inj_t0, sens.Ts)');
add(s, 'simulink/Lookup Tables/1-D Lookup Table', 'Shape', [280 125 340 165], ...
    'Table', 'inj_shape', 'BreakpointsForDimension1', 'linspace(0,1,numel(inj_shape))', ...
    'InterpMethod', 'Linear point-slope', 'ExtrapMethod', 'Clip');
add(s, 'simulink/Math Operations/Gain', 'Magnitude', [370 130 420 160], 'Gain', 'inj_amp');
add(s, 'simulink/Sources/Constant', 'Level', [370 190 420 210], 'Value', 'inj_level');
add(s, 'simulink/Sources/Constant', 'Replace', [370 230 420 250], 'Value', 'inj_rep');
% Faulted value of the selected axis: f + rep * (level - w_axis).
add(s, 'simulink/Sources/Constant', 'Axis', [90 360 140 380], 'Value', 'inj_e(:)''', ...
    'VectorParams1D', 'on');
add(s, 'simulink/Math Operations/Dot Product', 'AxisValue', [180 320 220 360]);
add(s, 'simulink/Math Operations/Sum', 'LevelMinusW', [460 190 490 330], 'Inputs', '+-');
add(s, 'simulink/Math Operations/Product', 'RepTerm', [530 200 560 260], 'Inputs', '**');
add(s, 'simulink/Math Operations/Sum', 'Fault', [600 130 630 260], 'Inputs', '++');
add(s, 'simulink/Math Operations/Product', 'Gate', [670 80 700 160], 'Inputs', '**');
add(s, 'simulink/Math Operations/Product', 'OnAxis', [740 100 770 380], 'Inputs', '**');
add(s, 'simulink/Math Operations/Sum', 'Faulted', [820 280 850 330], 'Inputs', '++');
add(s, 'simulink/Math Operations/Reshape', 'Back', [890 290 930 330], ...
    'OutputDimensionality', 'Derive from reference input port');
add(s, 'simulink/Sinks/Out1', 'w_meas_faulted', [970 303 1000 317]);
add_line(s, 'w_meas/1', 'Flat/1');
add_line(s, 'Clock/1', 'AfterStart/1');
add_line(s, 'Clock/1', 'BeforeEnd/1');
add_line(s, 'AfterStart/1', 'Active/1');
add_line(s, 'BeforeEnd/1', 'Active/2');
add_line(s, 'Active/1', 'ActiveD/1');
add_line(s, 'Clock/1', 'FromStart/1');
add_line(s, 'FromStart/1', 'Phase/1');
add_line(s, 'Phase/1', 'Shape/1');
add_line(s, 'Shape/1', 'Magnitude/1');
add_line(s, 'Flat/1', 'AxisValue/1');
add_line(s, 'Axis/1', 'AxisValue/2');
add_line(s, 'Level/1', 'LevelMinusW/1');
add_line(s, 'AxisValue/1', 'LevelMinusW/2');
add_line(s, 'Replace/1', 'RepTerm/1');
add_line(s, 'LevelMinusW/1', 'RepTerm/2');
add_line(s, 'Magnitude/1', 'Fault/1');
add_line(s, 'RepTerm/1', 'Fault/2');
add_line(s, 'ActiveD/1', 'Gate/1');
add_line(s, 'Fault/1', 'Gate/2');
add_line(s, 'Gate/1', 'OnAxis/1');
add_line(s, 'Axis/1', 'OnAxis/2');
add_line(s, 'Flat/1', 'Faulted/1');
add_line(s, 'OnAxis/1', 'Faulted/2');
add_line(s, 'Faulted/1', 'Back/1');
add_line(s, 'w_meas/1', 'Back/2');
add_line(s, 'Back/1', 'w_meas_faulted/1');
end
