function simcheck_toggle_level_run()
%SIMCHECK_TOGGLE_LEVEL_RUN Simulink side of simcheck_toggle_level.py.
%
%   Runs tc_toggle_level_bg (built by build_tc_toggle_level_bg.m if missing) on
%   sim_toggle_level/io_toggle_level.mat and saves
%   sim_toggle_level/out_toggle_level.mat with the moving means (base) and the
%   toggled parts (out), both delayed by 2*half samples.

here = fileparts(mfilename('fullpath'));
addpath(here);
io = fullfile(here, 'sim_toggle_level');
t0 = tic;
model = 'tc_toggle_level_bg';
if ~exist(fullfile(here, [model '.slx']), 'file')
    build_tc_toggle_level_bg(model);
end
S = load(fullfile(io, 'io_toggle_level.mat'));
[W, np_] = size(S.ypad);
n = np_ + S.half;
t = (0:n-1)';
pad = @(x, v) [x(:); repmat(v, n - numel(x), 1)];
base = zeros(W, n);
out = zeros(W, n);
load_system(fullfile(here, [model '.slx']));
for w = 1:W
    si = Simulink.SimulationInput(model);
    si = si.setVariable('tc_n', n);
    si = si.setVariable('tc_span', S.span);
    si = si.setVariable('tc_half', S.half);
    si = si.setVariable('tc_y', [t, pad(S.ypad(w, :), S.ypad(w, end))]);
    si = si.setVariable('tc_tup', [t, pad(S.tup(w, :), 0)]);
    si = si.setVariable('tc_tdn', [t, pad(S.tdn(w, :), 0)]);
    si = si.setVariable('tc_aup', S.amp_up(w));
    si = si.setVariable('tc_adn', S.amp_dn(w));
    res = sim(si);
    base(w, :) = res.tc_base(:)';
    out(w, :) = res.tc_out(:)';
end
close_system(model, 0);
save(fullfile(io, 'out_toggle_level.mat'), 'base', 'out', '-v7');
fprintf('toggles on a fixed level done in %.0f s\n', toc(t0));
end
