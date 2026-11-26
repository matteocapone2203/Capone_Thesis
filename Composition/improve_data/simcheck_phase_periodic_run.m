function simcheck_phase_periodic_run()
%SIMCHECK_PHASE_PERIODIC_RUN Simulink side of simcheck_phase_periodic.py.
%
%   Runs tc_chain_phper_bg (new model built by simulink/build_tc_chain_iv.m if
%   missing; the existing chain models are not modified) on
%   sim_phase_periodic/io_phase_periodic.mat and saves
%   sim_phase_periodic/out_phase_periodic.mat with the normalized outputs and the
%   toggle states.

here = fileparts(mfilename('fullpath'));
simdir = fullfile(fileparts(here), 'simulink');
addpath(simdir);
addpath(here);
io = fullfile(here, 'sim_phase_periodic');
t0 = tic;
run_tc_chain_iv(fullfile(io, 'io_phase_periodic.mat'), fullfile(io, 'out_phase_periodic.mat'), 'tc_chain_phper_bg');
fprintf('phase-preserving residual check done in %.0f s\n', toc(t0));
end
