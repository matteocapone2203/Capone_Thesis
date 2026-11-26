% Inspection of the parquet files of 3W and voraus-AD: column names, types and sizes.
ext = getenv('TESI_EXTERNAL_ROOT'); if isempty(ext), ext = 'C:\Users\USER\Documents\MATLAB\THESIS\Datasets_Esterni'; end  % root of the external datasets
f3w = fullfile(ext, 'Petrobras_3W', 'extracted_3W', '3W-main', 'dataset', '1', 'WELL-00001_20170201010207.parquet');
d = dir(fullfile(ext, 'Petrobras_3W', 'extracted_3W', '3W-main', 'dataset', '1', 'WELL-*.parquet'));
f3w = fullfile(d(1).folder, d(1).name);
info = parquetinfo(f3w);
disp(info.VariableNames');
disp(info.VariableTypes');
t = parquetread(f3w);
disp(size(t));
disp(head(t, 3));
fv = fullfile(ext, 'voraus-AD', 'voraus-ad-dataset-100hz.parquet');
iv = parquetinfo(fv);
disp(numel(iv.VariableNames));
disp(strjoin(iv.VariableNames, ', '));
disp(iv.NumRowGroups);
disp(iv.RowGroupHeights(1:min(5, end)));
