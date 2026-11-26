function simcheck_slowgain_run()
%SIMCHECK_SLOWGAIN_RUN Simulink side of simcheck_slowgain.py.
%
%   Runs tc_slowgain_bg (built by build_tc_slowgain_bg.m if missing) on
%   sim_slowgain/io_slowgain.mat, then the existing shaping filter model
%   tc_shaping_bg and chain copy tc_chain_bg on the inputs exported from the
%   streams composed with the gain.

here = fileparts(mfilename('fullpath'));
bs = fileparts(here);
addpath(fullfile(bs, 'simulink'));
addpath(fullfile(bs, 'background_chain'));
addpath(here);
io = fullfile(here, 'sim_slowgain');
t0 = tic;
model = 'tc_slowgain_bg';
if ~exist(fullfile(here, [model '.slx']), 'file')
    build_tc_slowgain_bg(model);
end
S = load(fullfile(io, 'io_slowgain.mat'));
[W, n] = size(S.u);
t = (0:n-1)';
out = zeros(W, n);
load_system(fullfile(here, [model '.slx']));
for w = 1:W
    si = Simulink.SimulationInput(model);
    si = si.setVariable('tc_n', n);
    si = si.setVariable('tc_trend', [t, S.trend(w, :)']);
    si = si.setVariable('tc_unit', [t, S.u(w, :)']);
    si = si.setVariable('tc_gd', S.gd(w));
    res = sim(si);
    out(w, :) = res.tc_out(:)';
end
close_system(model, 0);
save(fullfile(io, 'out_slowgain.mat'), 'out', '-v7');
fprintf('slow-part gain done in %.0f s\n', toc(t0));
run_tc_shaping_bg(fullfile(io, 'io_bgchk_fir.mat'), fullfile(io, 'out_bgchk_fir.mat'));
fprintf('shaping filter done in %.0f s\n', toc(t0));
run_tc_chain_iv(fullfile(io, 'io_bgchk_chain.mat'), fullfile(io, 'out_bgchk_chain.mat'), 'tc_chain_bg');
fprintf('chain done in %.0f s\n', toc(t0));
end
