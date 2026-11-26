function esa_bank_sign_run()
%ESA_BANK_SIGN_RUN Simulink side of esa_bank_sign.py.
%
%   Runs tc_chain_bg (renamed copy of the acquisition chain with toggle rates
%   inside and outside the fault interval and logged toggle states) on the
%   inputs exported with the ESA banks whose down-toggle amplitude is negative.

here = fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(here), 'simulink'));
io = fullfile(here, 'sim', 'bank_sign');
t0 = tic;
classes = {'Anomalies', 'Rare_Events', 'Comm_Gaps'};
for k = 1:numel(classes)
    c = classes{k};
    run_tc_chain_iv(fullfile(io, ['io_chk_stit_' c '.mat']), fullfile(io, ['out_chk_stit_' c '.mat']), 'tc_chain_bg');
    fprintf('%s done in %.0f s\n', c, toc(t0));
end
end
