function simcheck_distgain_run()
%SIMCHECK_DISTGAIN_RUN Simulink side of simcheck_distgain.py.
%
%   Runs tc_distgain_bg (built by build_tc_distgain_bg.m if missing) on
%   sim_distgain/io_distgain.mat and saves sim_distgain/out_distgain.mat with
%   the window backgrounds (b) and the saturated owned parts (out).

here = fileparts(mfilename('fullpath'));
addpath(here);
io = fullfile(here, 'sim_distgain');
t0 = tic;
model = 'tc_distgain_bg';
if ~exist(fullfile(here, [model '.slx']), 'file')
    build_tc_distgain_bg(model);
end
S = load(fullfile(io, 'io_distgain.mat'));
[W, nw] = size(S.u);
np_ = size(S.z, 2);
n = max(nw, np_);
t = (0:n-1)';
pad = @(x) [x(:); repmat(x(end), n - numel(x), 1)];
b = zeros(W, n);
out = zeros(W, n);
load_system(fullfile(here, [model '.slx']));
for w = 1:W
    si = Simulink.SimulationInput(model);
    si = si.setVariable('tc_n', n);
    si = si.setVariable('tc_d', S.d(w));
    si = si.setVariable('tc_s', S.g_scale);
    si = si.setVariable('tc_gn', S.g_near);
    si = si.setVariable('tc_gf', S.g_far);
    si = si.setVariable('tc_u', [t, pad(S.u(w, :))]);
    si = si.setVariable('tc_dev', S.dev(w));
    si = si.setVariable('tc_slope', S.slope(w));
    si = si.setVariable('tc_level', S.level(w));
    si = si.setVariable('tc_sc', S.scale(w));
    si = si.setVariable('tc_rmin', S.raw_min(w));
    si = si.setVariable('tc_z', [t, pad(S.z(w, :))]);
    si = si.setVariable('tc_zb', [t, pad(S.zb(w, :))]);
    si = si.setVariable('tc_zt', [t, pad(S.zt(w, :))]);
    si = si.setVariable('tc_lo', S.lo(w));
    si = si.setVariable('tc_hi', S.hi(w));
    res = sim(si);
    b(w, :) = res.tc_b(:)';
    out(w, :) = res.tc_out(:)';
end
close_system(model, 0);
save(fullfile(io, 'out_distgain.mat'), 'b', 'out', '-v7');
fprintf('distance gain and range saturation done in %.0f s\n', toc(t0));
end
