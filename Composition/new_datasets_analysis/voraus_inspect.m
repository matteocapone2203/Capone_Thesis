% voraus-AD (100 Hz): structure of the parquet file (column names, types, row groups).
ext = getenv('TESI_EXTERNAL_ROOT'); if isempty(ext), ext = 'C:\Users\USER\Documents\MATLAB\THESIS\Datasets_Esterni'; end  % root of the external datasets
f = fullfile(ext, 'voraus-AD', 'voraus-ad-dataset-100hz.parquet');
info = parquetinfo(f);
disp(info.NumRowGroups);
disp(info.RowGroupHeights(1:min(5, end)));
disp(sum(info.RowGroupHeights));
disp(numel(info.VariableNames));
disp(strjoin(info.VariableNames, ' | '));
disp(strjoin(info.VariableTypes, ' | '));
