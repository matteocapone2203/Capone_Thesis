% voraus-AD: copy of cache\voraus_100hz.mat in the MAT v7 format, readable without HDF5 libraries.
here = fileparts(mfilename('fullpath'));
target = fullfile(here, 'cache', 'voraus_100hz_v7.mat');
if exist(target, 'file')
    error('Output already exists: %s', target);
end
S = load(fullfile(here, 'cache', 'voraus_100hz.mat'));
S.names = char(S.names);
save(target, '-struct', 'S', '-v7');
fprintf('saved %s\n', target);
