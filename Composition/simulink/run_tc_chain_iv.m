function run_tc_chain_iv(in_file, out_file, model)
%RUN_TC_CHAIN_IV Simulate the chain with toggle rates inside and outside the fault interval.
%
%   run_tc_chain_iv(in_file, out_file) loads from in_file (MAT) the variables
%   of run_tc_chain.m (slow, imp, par, ptp) and
%     tog    (W x 10) one row per window with the columns
%            lo hi (fault interval, 0-based sample indices)
%            rho_up_in lam_up_in rho_up_out lam_up_out
%            rho_dn_in lam_dn_in rho_dn_out lam_dn_out
%   simulates tc_chain_iv once per window, with the onset and hold thresholds
%   of each sample taken from the part (inside or outside [lo, hi]) that holds
%   it, and writes to out_file the normalized outputs out (W x n), as
%   run_tc_chain.m, and the toggle states on_up, on_dn (W x n, uint8).
%   A side whose whole-window rate (rho_up, rho_dn of par) or shift (amp_up,
%   amp_dn) is zero has no toggles, as in the Python chain.

if nargin < 3
    model = 'tc_chain_iv';
end
here = fileparts(mfilename('fullpath'));
addpath(here);
if ~exist(fullfile(here, [model '.slx']), 'file')
    build_tc_chain_iv(model);
end
S = load(in_file);
[W, n] = size(S.slow);
load_system(fullfile(here, [model '.slx']));
t = (0:n-1)';
out = zeros(W, n);
on_up = zeros(W, n, 'uint8');
on_dn = zeros(W, n, 'uint8');
names = {'sigma', 'phi', 'per_a', 'per_p', 'per_phase', 'rho_up', 'amp_up', 'lam_up', 'abs_up', 'lvl_up', ...
         'rho_dn', 'amp_dn', 'lam_dn', 'abs_dn', 'lvl_dn', 'q', 'qoff', 'seed'};
for w = 1:W
    p = S.par(w, :);
    g = S.tog(w, :);
    inside = t >= g(1) & t <= g(2);
    si = Simulink.SimulationInput(model);
    si = si.setVariable('tc_n', n);
    si = si.setVariable('tc_slow', [t, S.slow(w, :)']);
    si = si.setVariable('tc_imp', [t, S.imp(w, :)']);
    for k = 1:numel(names) - 1
        si = si.setVariable(['tc_' names{k}], p(k));
    end
    sides = {'up', 'dn'};
    for j = 1:2
        c = 3 + 4 * (j - 1);
        rho = g(c) * inside + g(c + 2) * ~inside;
        lam = g(c + 1) * inside + g(c + 3) * ~inside;
        if p(6 + 5 * (j - 1)) <= 0 || p(7 + 5 * (j - 1)) == 0
            rho(:) = 0;
        end
        si = si.setVariable(['tc_rho_' sides{j} '_t'], [t, rho]);
        si = si.setVariable(['tc_hold_' sides{j} '_t'], [t, 1 - 1 ./ max(lam, 1)]);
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
    on_up(w, :) = uint8(res.tc_on_up(:)' > 0);
    on_dn(w, :) = uint8(res.tc_on_dn(:)' > 0);
end
close_system(model, 0);
save(out_file, 'out', 'on_up', 'on_dn', '-v7');
end
