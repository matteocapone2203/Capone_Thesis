% 3W (Petrobras): conversion of the real-well instances from parquet to MAT files.
% Source (read only): Datasets_Esterni\Petrobras_3W\extracted_3W\3W-main\dataset\<label>\WELL-*.parquet
% Output: cache\w3_mat\<label>\<instance>.mat with X (samples x variables), names, cls, t (seconds
% from the first sample). Simulated and hand-drawn instances are not converted.
ext = getenv('TESI_EXTERNAL_ROOT'); if isempty(ext), ext = 'C:\Users\USER\Documents\MATLAB\THESIS\Datasets_Esterni'; end  % root of the external datasets
src = fullfile(ext, 'Petrobras_3W', 'extracted_3W', '3W-main', 'dataset');
here = fileparts(mfilename('fullpath'));
dst = fullfile(here, 'cache', 'w3_mat');
for lab = 0:9
    files = dir(fullfile(src, num2str(lab), 'WELL-*.parquet'));
    out = fullfile(dst, num2str(lab));
    if ~exist(out, 'dir')
        mkdir(out);
    end
    for k = 1:numel(files)
        target = fullfile(out, strrep(files(k).name, '.parquet', '.mat'));
        if exist(target, 'file')
            continue
        end
        info = parquetinfo(fullfile(files(k).folder, files(k).name));
        names = info.VariableNames;
        T = parquetread(fullfile(files(k).folder, files(k).name), 'OutputType', 'table', ...
            'VariableNamingRule', 'preserve');
        keep = ~ismember(names, {'class', 'state', 'timestamp'});
        names = names(keep); %#ok<NASGU>
        X = double(T{:, keep});
        c = T.('class');
        if isinteger(c)
            cls = double(c);
        else
            cls = double(c);
        end
        t = seconds(T.('timestamp') - T.('timestamp')(1));
        save(target, 'X', 'names', 'cls', 't');
    end
    fprintf('label %d: %d instances\n', lab, numel(files));
end
