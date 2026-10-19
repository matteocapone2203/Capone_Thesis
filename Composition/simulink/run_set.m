function run_set()
%RUN_SET Simulate the acquisition chain for every input file of the folder set.
%
%   Every set/io_<name>.mat without a matching set/out_<name>.mat is passed
%   to run_tc_chain (exp15_simulink_set.py writes the inputs and scores the
%   outputs).

here = fileparts(mfilename('fullpath'));
files = dir(fullfile(here, 'set', 'io_*.mat'));
for k = 1:numel(files)
    name = files(k).name(4:end);
    out_file = fullfile(here, 'set', ['out_' name]);
    if exist(out_file, 'file')
        continue
    end
    t0 = tic;
    run_tc_chain(fullfile(here, 'set', files(k).name), out_file);
    fprintf('%s %.0fs\n', name, toc(t0));
end
end
