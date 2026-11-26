function simcheck_background_run()
%SIMCHECK_BACKGROUND_RUN Simulink side of simcheck_background.py.
%
%   Runs tc_chain_bg (renamed copy of the acquisition chain with logged toggle
%   states, built by build_tc_chain_iv.m) on sim/io_bgchk_chain.mat and the
%   shaping filter model tc_shaping_bg on sim/io_bgchk_fir.mat.

here = fileparts(mfilename('fullpath'));
simdir = fullfile(fileparts(here), 'simulink');
addpath(simdir);
addpath(here);
io = fullfile(here, 'sim');
t0 = tic;
run_tc_shaping_bg(fullfile(io, 'io_bgchk_fir.mat'), fullfile(io, 'out_bgchk_fir.mat'));
fprintf('shaping filter done in %.0f s\n', toc(t0));
run_tc_chain_iv(fullfile(io, 'io_bgchk_chain.mat'), fullfile(io, 'out_bgchk_chain.mat'), 'tc_chain_bg');
fprintf('chain done in %.0f s\n', toc(t0));
end
