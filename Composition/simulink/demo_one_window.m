function demo_one_window(in_file, k, model)
%DEMO_ONE_WINDOW Inject one prepared window into the acquisition chain and plot it.
%
%   demo_one_window(in_file, k) takes window k (1-based) of the inputs
%   written by tc_prepare.m or tc_prepare_sat.m, assigns the tc_* variables
%   in the base workspace, opens the model, simulates it once and plots the
%   slow composite (fault segment plus background, before the chain) next
%   to the chain output after the dataset normalization. With the variables
%   in the base workspace the model can also be run from the Simulink
%   window (Run button) and inspected with scopes or signal logging.

if nargin < 3
    model = 'tc_chain';
end
here = fileparts(mfilename('fullpath'));
addpath(here);
if ~exist(fullfile(here, [model '.slx']), 'file')
    build_tc_chain(model);
end
S = load(in_file);
n = size(S.slow, 2);
t = (0:n-1)';
p = S.par(k, :);
names = {'sigma', 'phi', 'per_a', 'per_p', 'per_phase', 'rho_up', 'amp_up', 'lam_up', 'abs_up', 'lvl_up', ...
         'rho_dn', 'amp_dn', 'lam_dn', 'abs_dn', 'lvl_dn', 'q', 'qoff'};
assignin('base', 'tc_n', n);
assignin('base', 'tc_slow', [t, S.slow(k, :)']);
assignin('base', 'tc_imp', [t, S.imp(k, :)']);
for j = 1:numel(names)
    assignin('base', ['tc_' names{j}], p(j));
end
seed = p(end);
assignin('base', 'tc_seed_noise', seed);
assignin('base', 'tc_seed_on_up', seed + 1);
assignin('base', 'tc_seed_hold_up', seed + 2);
assignin('base', 'tc_seed_on_dn', seed + 3);
assignin('base', 'tc_seed_hold_dn', seed + 4);
open_system(fullfile(here, [model '.slx']));
res = sim(model);
y = res.tc_out(:)';
z = y - min(y);
if max(y) - min(y) > 1e-12
    z = z / (max(y) - min(y)) * S.ptp(k);
end
figure('Name', sprintf('Window %d', k));
subplot(2, 1, 1);
plot(t, S.slow(k, :));
title('Input: slow composite (fault segment and background)');
subplot(2, 1, 2);
plot(t, z);
title('Output of the acquisition chain, normalized');
xlabel('sample');
end
