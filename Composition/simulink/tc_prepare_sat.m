function tc_prepare_sat(bank_csv, seg_file, out_file, n, seed, exclude, sat_file)
%TC_PREPARE_SAT Inputs of the acquisition chain with the satellite dynamics as background.
%
%   tc_prepare_sat(bank_csv, seg_file, out_file, n, seed, exclude, sat_file)
%   runs tc_prepare with the same arguments and then replaces, in the slow
%   composite, the linear side backgrounds outside the interval of every
%   paired window with the dynamics of the Simulink satellite model:
%     - sat_file is the export of provapertesi.slx ("Simulation Pointing",
%       e.g. ../../MatlabBaseline_Pointing_V3.mat); its noiseless body
%       angular velocity w (samples x 3) is the physical signal;
%     - for every window one axis and one start are drawn, 1.5 orbital
%       periods (1.5 times the export length) are resampled to the window
%       length;
%     - on each side of the interval the chunk is linearly detrended,
%       scaled to unit spread and placed on the linear side fit of the
%       paired window with the spread of that window's slow part around
%       the fit (bank columns <side>_level, <side>_slope, <side>_dev).
%   Sides shorter than 4 samples or without a fit keep the tc_prepare value.
%   The variables of out_file are those of tc_prepare and are read by
%   run_tc_chain.m unchanged.

if nargin < 6
    exclude = [];
end
if nargin < 7
    sat_file = fullfile('..', '..', 'MatlabBaseline_Pointing_V3.mat');
end
CYCLES = 1.5;
tc_prepare(bank_csv, seg_file, out_file, n, seed, exclude);
P = load(out_file);
B = readtable(bank_csv);
W = load(sat_file, 'w');
w = double(W.w);
len = size(w, 1);
L = size(P.slow, 2);
n_slice = round(CYCLES * len);
reps = ceil(CYCLES) + 1;
rng(seed + 101, 'twister');
slow = P.slow;
for i = 1:size(slow, 1)
    sig = w(:, randi(size(w, 2)));
    tiled = repmat(sig, reps, 1);
    start = randi(numel(tiled) - n_slice + 1);
    chunk = interp1(linspace(0, 1, n_slice), tiled(start:start + n_slice - 1), linspace(0, 1, L));
    b = B(P.pairs(i) + 1, :);
    sides = {'l', 1:b.lo; 'r', b.hi + 2:L};
    for s = 1:2
        idx = sides{s, 2};
        m = numel(idx);
        level = b.([sides{s, 1} '_level']);
        if m < 4 || ~isfinite(level)
            continue
        end
        slope = b.([sides{s, 1} '_slope']);
        dev = b.([sides{s, 1} '_dev']);
        t = 0:m - 1;
        slow(i, idx) = level + slope * t + dev * unit_detrended(chunk(idx));
    end
end
pairs = P.pairs;
imp = P.imp;
par = P.par;
ptp = P.ptp;
save(out_file, 'slow', 'imp', 'par', 'ptp', 'pairs', '-v7');
end


function u = unit_detrended(x)
% Residual of the linear fit of x, scaled to unit (population) spread; zeros when flat.
t = 0:numel(x) - 1;
x = x - polyval(polyfit(t, x, 1), t);
s = std(x, 1);
if s > 1e-12
    u = x / s;
else
    u = zeros(size(x));
end
end
