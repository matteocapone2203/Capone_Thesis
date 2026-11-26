function run_tc_shaping_bg(in_file, out_file, model)
%RUN_TC_SHAPING_BG Filter satellite segments with the shaping filter model.
%
%   run_tc_shaping_bg(in_file, out_file) loads from in_file (MAT) the segments
%   u (S x m) and the coefficients h (S x L), simulates tc_shaping_bg once per
%   segment and writes to out_file the filtered segments y (S x m).

if nargin < 3
    model = 'tc_shaping_bg';
end
here = fileparts(mfilename('fullpath'));
addpath(here);
if ~exist(fullfile(here, [model '.slx']), 'file')
    build_tc_shaping_bg(model);
end
S = load(in_file);
[nseg, m] = size(S.u);
load_system(fullfile(here, [model '.slx']));
t = (0:m-1)';
y = zeros(nseg, m);
for k = 1:nseg
    si = Simulink.SimulationInput(model);
    si = si.setVariable('tc_n', m);
    si = si.setVariable('tc_u', [t, S.u(k, :)']);
    si = si.setVariable('tc_fir', S.h(k, :));
    res = sim(si);
    y(k, :) = res.tc_y(:)';
end
close_system(model, 0);
save(out_file, 'y', '-v7');
end
