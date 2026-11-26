function simcheck_samples_run()
%SIMCHECK_SAMPLES_RUN Simulink side of simcheck_samples.py.
%
%   Runs the shaping filter model tc_shaping_bg on sim_samples/io_bgchk_fir.mat
%   and tc_chain_bg (renamed copy of the acquisition chain with logged toggle
%   states) on sim_samples/io_bgchk_chain.mat. The models are those of
%   background_chain/simcheck_background_run.m; only the folder changes.

here = fileparts(mfilename('fullpath'));
bs = fileparts(here);
addpath(fullfile(bs, 'simulink'));
addpath(fullfile(bs, 'background_chain'));
io = fullfile(here, 'sim_samples');
t0 = tic;
run_tc_shaping_bg(fullfile(io, 'io_bgchk_fir.mat'), fullfile(io, 'out_bgchk_fir.mat'));
fprintf('shaping filter done in %.0f s\n', toc(t0));
run_tc_chain_iv(fullfile(io, 'io_bgchk_chain.mat'), fullfile(io, 'out_bgchk_chain.mat'), 'tc_chain_bg');
fprintf('chain done in %.0f s\n', toc(t0));
end
