function build_tc_chain_iv(model)
%BUILD_TC_CHAIN_IV Acquisition chain with toggle rates that change over the window.
%
%   build_tc_chain_iv() creates tc_chain_iv.slx in the folder of this file;
%   build_tc_chain_iv(name) uses another model name.
%
%   The model is tc_chain (build_tc_chain.m) with one change in the toggle
%   switches: the onset and hold thresholds, constants in tc_chain, are read
%   per sample from the workspace as [time, value] matrices
%     tc_rho_up_t, tc_hold_up_t, tc_rho_dn_t, tc_hold_dn_t
%   (onset probability rho and hold probability 1 - 1/lambda of the part of the
%   window, inside or outside the fault interval, that holds the sample).
%   The toggle states are also logged (tc_on_up, tc_on_dn). See run_tc_chain_iv.m.

if nargin < 1
    model = 'tc_chain_iv';
end
here = fileparts(mfilename('fullpath'));
build_tc_chain(model);
load_system(fullfile(here, [model '.slx']));
for side = {'up', 'dn'}
    s = side{1};
    % Compare To Constant -> Relational Operator with the threshold from the workspace.
    for spec = {{'Onset', 'UOn', 'rho', ['Or_' s '/1']}, {'Hold', 'UHold', 'hold', ['And_' s '/2']}}
        c = spec{1};
        cmp = [c{1} '_' s];
        src = [c{2} '_' s '/1'];
        pos = get_param([model '/' cmp], 'Position');
        delete_line(model, src, [cmp '/1']);
        delete_line(model, [cmp '/1'], c{4});
        delete_block([model '/' cmp]);
        add_block('simulink/Logic and Bit Operations/Relational Operator', [model '/' cmp], ...
            'Position', pos, 'Operator', '<');
        thr = ['Rate_' c{3} '_' s];
        add_block('simulink/Sources/From Workspace', [model '/' thr], ...
            'Position', [pos(1) - 70, pos(4) + 5, pos(1) - 10, pos(4) + 25], ...
            'VariableName', ['tc_' c{3} '_' s '_t'], 'SampleTime', '1', 'Interpolate', 'off', ...
            'OutputAfterFinalValue', 'Holding final value');
        add_line(model, src, [cmp '/1']);
        add_line(model, [thr '/1'], [cmp '/2']);
        add_line(model, [cmp '/1'], c{4});
    end
    pos = get_param([model '/On_' s], 'Position');
    add_block('simulink/Sinks/To Workspace', [model '/OnLog_' s], ...
        'Position', [pos(1), pos(4) + 15, pos(3), pos(4) + 40], ...
        'VariableName', ['tc_on_' s], 'SaveFormat', 'Array', 'SampleTime', '1');
    add_line(model, ['On_' s '/1'], ['OnLog_' s '/1']);
end
save_system(model, fullfile(here, [model '.slx']));
close_system(model, 0);
end
