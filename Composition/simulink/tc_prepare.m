function tc_prepare(bank_csv, seg_file, out_file, n, seed, exclude)
%TC_PREPARE Inputs of the acquisition chain for a batch of generated segments.
%
%   tc_prepare(bank_csv, seg_file, out_file, n, seed) reads the bank of
%   fitted real windows of one class (bank_csv, one row per window) and the
%   generated 250-sample segments (variable segs, P x 250, in seg_file),
%   draws n segments with the share of constant segments of the class,
%   pairs every segment with a bank window drawn among the 10 % of bank
%   windows closest in the segment descriptors, and writes to out_file the
%   variables read by run_tc_chain.m:
%     slow  (n x 10000) slow composite: segment slow part on the interval of
%           the paired window, linear side fits of that window outside it
%     imp   (n x 10000) isolated impulses with the statistics of that window
%     par   (n x 18)    texture parameters of that window (see run_tc_chain.m)
%     ptp   (n x 1)     value range of that window
%     pairs (n x 1)     bank row (0-based) of every paired window
%   tc_prepare(..., exclude) leaves the bank rows listed in exclude
%   (0-based) out of the pairing, e.g. the windows of a reference subset.

if nargin < 6
    exclude = [];
end
L = 10000;
K_FRAC = 0.1;
CONSTANT_TOL = 1e-3;
rng(seed, 'twister');
B = readtable(bank_csv);
S = load(seg_file);
pool = double(S.segs);

% Segment descriptors of the bank, standardized over the whole bank.
fb = B{:, arrayfun(@(c) sprintf('f%d', c), 0:6, 'UniformOutput', false)};
mu = mean(fb, 1);
sd = std(fb, 1, 1) + 1e-9;
fbz = (fb - mu) ./ sd;

% Share of constant segments restored as in the evaluation, then constant segments snapped.
share = mean(fb(:, 2) < CONSTANT_TOL);
const = std(pool, 1, 2) < CONSTANT_TOL;
ic = find(const);
io = find(~const);
if isempty(ic) || isempty(io)
    segs = pool(1:n, :);
else
    nc = round(share * n);
    pick = [ic(randi(numel(ic), nc, 1)); io(randi(numel(io), n - nc, 1))];
    segs = pool(pick(randperm(n)), :);
end
for i = find(std(segs, 1, 2) < CONSTANT_TOL)'
    level = mean(segs(i, :));
    if level < 0.02
        level = 0;
    elseif level > 0.98
        level = 1;
    end
    segs(i, :) = level;
end

cand = setdiff((1:height(B))', exclude(:) + 1);
k = max(1, round(K_FRAC * numel(cand)));
fz = (seg_features(segs) - mu) ./ sd;
slow = zeros(n, L);
imp = zeros(n, L);
par = zeros(n, 18);
ptp = zeros(n, 1);
pairs = zeros(n, 1);
for i = 1:n
    d = sum((fbz(cand, :) - fz(i, :)) .^ 2, 2);
    [~, order] = sort(d);
    j = cand(order(randi(k)));
    b = B(j, :);
    slow(i, :) = compose_slow(segs(i, :), b.lo, b.hi, [b.l_level, b.l_slope, b.r_level, b.r_slope], L);
    imp(i, :) = impulses(L, b);
    par(i, :) = [b.sigma, b.phi, b.per_a, b.per_p, 2 * pi * rand, ...
                 b.rho_up, b.amp_up, b.lam_up, b.abs_up, b.lvl_up, ...
                 b.rho_dn, b.amp_dn, b.lam_dn, b.abs_dn, b.lvl_dn, ...
                 b.q, rand * b.q, 1000 + 10 * (i - 1)];
    ptp(i) = b.ptp;
    pairs(i) = j - 1;
end
save(out_file, 'slow', 'imp', 'par', 'ptp', 'pairs', '-v7');
end


function m = median_nearest(x, k)
% Running median of odd length k with the edge samples repeated outside the signal.
h = (k - 1) / 2;
xp = [repmat(x(1), 1, h), x, repmat(x(end), 1, h)];
m = movmedian(xp, k, 'Endpoints', 'discard');
end


function f = seg_features(segs)
% Mean, std, range, roughness, plateau share, residual of a 5-sample running median, range of that median.
P = size(segs, 1);
f = zeros(P, 7);
for i = 1:P
    s = segs(i, :);
    sd = std(s, 1);
    d = diff(s);
    sm = median_nearest(s, 5);
    f(i, :) = [mean(s), sd, max(s) - min(s), min(std(d, 1) / max(sd, 1e-6), 2), ...
               mean(abs(d) < 1e-3), std(s - sm, 1), max(sm) - min(sm)];
end
end


function y = compose_slow(seg, lo, hi, sides, n)
% Segment slow part stretched on [lo, hi] (0-based) and linear backgrounds outside it; NaN levels hold the interval edge value.
dur = hi - lo + 1;
y = zeros(1, n);
y(lo + 1:hi + 1) = segment_slow(seg, dur);
if lo > 0
    if isfinite(sides(1))
        y(1:lo) = sides(1) + sides(2) * (0:lo - 1);
    else
        y(1:lo) = y(lo + 1);
    end
end
if hi < n - 1
    if isfinite(sides(3))
        y(hi + 2:n) = sides(3) + sides(4) * (0:n - hi - 2);
    else
        y(hi + 2:n) = y(hi + 1);
    end
end
end


function out = segment_slow(s, dur)
% Running median of the segment with the large deviations restored, linearly stretched to dur samples.
kernel = max(5, bitor(round(201 * numel(s) / max(dur, 1)), 1));
kernel = min(kernel, bitor(numel(s), 1));
m = median_nearest(s, kernel);
r = s - m;
spread = 1.4826 * median(abs(r));
big = abs(r) > max(4 * spread, 1e-3 * max(max(s) - min(s), 1e-12));
m(big) = s(big);
out = interp1(linspace(0, 1, numel(m)), m, linspace(0, 1, dur));
end


function y = impulses(n, b)
% Isolated excursions: the largest with the maximum fitted peak, the others log-uniform between median and maximum.
y = zeros(1, n);
placed = [];
gap = max(3, floor(n / 200));
sides = {'up', 1; 'dn', -1};
for side = 1:2
    key = sides{side, 1};
    sgn = sides{side, 2};
    k = round(b.(['imp_n_' key]));
    if k <= 0
        continue
    end
    a_med = max(b.(['imp_a_' key]), 1e-12);
    a_max = max(b.(['imp_amax_' key]), 1e-12);
    amps = exp(log(a_med) + rand(k, 1) * (log(max(a_max, a_med)) - log(a_med)));
    amps(1) = a_max;
    anchors = placed;
    p = 1 / max(b.(['imp_len_' key]), 1);
    for i = 1:k
        if p >= 1
            d = 1;
        else
            d = max(1, ceil(log(rand) / log(1 - p)));
        end
        if ~isempty(anchors)
            % Two-sided bursts: the excursions of the second side follow those of the first one.
            s = anchors(mod(i - 1, numel(anchors)) + 1) + randi([-gap, gap]);
            s = min(max(s, 0), max(n - d, 0));
        else
            s = randi([0, max(n - d, 1) - 1]);
        end
        placed(end + 1) = s; %#ok<AGROW>
        y(s + 1:min(s + d, n)) = y(s + 1:min(s + d, n)) + sgn * amps(i);
    end
end
end
