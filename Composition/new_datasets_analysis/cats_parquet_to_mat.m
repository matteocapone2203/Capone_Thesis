% Converts the CATS parquet file into a MATLAB file readable from Python.
% The source file is read only; the output is written to the cache folder.
ext = getenv('TESI_EXTERNAL_ROOT'); if isempty(ext), ext = 'C:\Users\USER\Documents\MATLAB\THESIS\Datasets_Esterni'; end  % root of the external datasets
src = fullfile(ext, 'CATS', 'data.parquet');
dst = fullfile(fileparts(mfilename('fullpath')), 'cache', 'cats_data.mat');

T = parquetread(src);
names = string(T.Properties.VariableNames);
disp(names);
disp(head(T, 3));

isnum = varfun(@isnumeric, T, 'OutputFormat', 'uniform');
X = table2array(T(:, isnum));
numeric_names = names(isnum);
other_names = names(~isnum);
s = struct();
s.X = X;
s.numeric_names = cellstr(numeric_names);
s.other_names = cellstr(other_names);
for k = 1:numel(other_names)
    v = T.(other_names(k));
    if isdatetime(v)
        s.(matlab.lang.makeValidName(other_names(k) + "_posix")) = posixtime(v);
    else
        s.(matlab.lang.makeValidName(other_names(k) + "_str")) = cellstr(string(v));
    end
end
save(dst, '-struct', 's', '-v7');
fprintf('rows %d, numeric columns %d, saved %s\n', size(X, 1), size(X, 2), dst);
