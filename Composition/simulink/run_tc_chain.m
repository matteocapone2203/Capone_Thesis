function run_tc_chain(in_file, out_file, model)
%RUN_TC_CHAIN Simulate the acquisition chain for a batch of windows.
%
%   run_tc_chain(in_file, out_file) loads from in_file (MAT) the variables
%     slow   (W x n)  slow composites
%     imp    (W x n)  impulse trains
%     par    (W x 18) one row per window with the columns
%            sigma phi per_a per_p per_phase
%            rho_up amp_up lam_up abs_up lvl_up
%            rho_dn amp_dn lam_dn abs_dn lvl_dn
%            q qoff seed
%     ptp    (W x 1)  value range of the paired real window
%   simulates tc_chain once per window and writes to out_file the matrix
%   out (W x n) of the chain outputs after the dataset normalization
%   (minimum moved to zero, range set to ptp).

if nargin < 3
    model = 'tc_chain';
end
here = fileparts(mfilename('fullpath'));
addpath(here);
if ~exist(fullfile(here, [model '.slx']), 'file')
    build_tc_chain(model);
end
S = load(in_file);
[W, n] = size(S.slow);
load_system(fullfile(here, [model '.slx']));
t = (0:n-1)';
out = zeros(W, n);
names = {'sigma', 'phi', 'per_a', 'per_p', 'per_phase', 'rho_up', 'amp_up', 'lam_up', 'abs_up', 'lvl_up', ...
         'rho_dn', 'amp_dn', 'lam_dn', 'abs_dn', 'lvl_dn', 'q', 'qoff', 'seed'};
for w = 1:W
    p = S.par(w, :);
    si = Simulink.SimulationInput(model);
    si = si.setVariable('tc_n', n);
    si = si.setVariable('tc_slow', [t, S.slow(w, :)']);
    si = si.setVariable('tc_imp', [t, S.imp(w, :)']);
    for k = 1:numel(names) - 1
        si = si.setVariable(['tc_' names{k}], p(k));
    end
    seed = p(end);
    si = si.setVariable('tc_seed_noise', seed);
    si = si.setVariable('tc_seed_on_up', seed + 1);
    si = si.setVariable('tc_seed_hold_up', seed + 2);
    si = si.setVariable('tc_seed_on_dn', seed + 3);
    si = si.setVariable('tc_seed_hold_dn', seed + 4);
    res = sim(si);
    y = res.tc_out(:)';
    span = max(y) - min(y);
    z = y - min(y);
    if span > 1e-12
        z = z / span * S.ptp(w);
    end
    out(w, :) = z;
end
close_system(model, 0);
save(out_file, 'out', '-v7');
end
