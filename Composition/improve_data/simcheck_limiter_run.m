function simcheck_limiter_run()
%SIMCHECK_LIMITER_RUN Simulink side of simcheck_limiter.py.
%
%   Runs tc_limiter_bg (built by build_tc_limiter_bg.m if missing) on
%   sim_limiter/io_limiter.mat and saves sim_limiter/out_limiter.mat with the
%   limited parts before the grid (lim) and after the grid (out).

here = fileparts(mfilename('fullpath'));
addpath(here);
io = fullfile(here, 'sim_limiter');
t0 = tic;
model = 'tc_limiter_bg';
if ~exist(fullfile(here, [model '.slx']), 'file')
    build_tc_limiter_bg(model);
end
S = load(fullfile(io, 'io_limiter.mat'));
[W, n] = size(S.z);
t = (0:n-1)';
lim = zeros(W, n);
out = zeros(W, n);
load_system(fullfile(here, [model '.slx']));
for w = 1:W
    si = Simulink.SimulationInput(model);
    si = si.setVariable('tc_n', n);
    si = si.setVariable('tc_z', [t, S.z(w, :)']);
    si = si.setVariable('tc_zt', [t, S.zt(w, :)']);
    si = si.setVariable('tc_lo', S.lo(w));
    si = si.setVariable('tc_hi', S.hi(w));
    si = si.setVariable('tc_qz', S.qz(w));
    si = si.setVariable('tc_off', S.off(w));
    res = sim(si);
    lim(w, :) = res.tc_lim(:)';
    out(w, :) = res.tc_out(:)';
end
close_system(model, 0);
save(fullfile(io, 'out_limiter.mat'), 'lim', 'out', '-v7');
fprintf('residual limiter done in %.0f s\n', toc(t0));
end
