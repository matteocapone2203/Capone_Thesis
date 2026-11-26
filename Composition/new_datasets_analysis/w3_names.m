% 3W: check that every real instance has the same columns in the same order, and write the
% variable names of the MAT files (X columns) to cache\w3_names.csv as plain text.
ext = getenv('TESI_EXTERNAL_ROOT'); if isempty(ext), ext = 'C:\Users\USER\Documents\MATLAB\THESIS\Datasets_Esterni'; end  % root of the external datasets
src = fullfile(ext, 'Petrobras_3W', 'extracted_3W', '3W-main', 'dataset');
here = fileparts(mfilename('fullpath'));
ref = {};
nfiles = 0;
for lab = 0:9
    files = dir(fullfile(src, num2str(lab), 'WELL-*.parquet'));
    for k = 1:numel(files)
        info = parquetinfo(fullfile(files(k).folder, files(k).name));
        names = cellstr(info.VariableNames);
        names = names(~ismember(names, {'class', 'state', 'timestamp'}));
        if isempty(ref)
            ref = names;
        elseif ~isequal(ref, names)
            error('Different columns in %s', files(k).name);
        end
        nfiles = nfiles + 1;
    end
end
writecell(ref(:), fullfile(here, 'cache', 'w3_names.csv'));
fprintf('%d files, %d variables, same order\n', nfiles, numel(ref));
