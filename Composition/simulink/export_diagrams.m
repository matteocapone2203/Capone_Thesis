function export_diagrams()
%EXPORT_DIAGRAMS Export the block diagrams of the acquisition chain and of the fault injection as PNG.
%
%   Writes diagram_tc_chain.png and diagram_injm_subsystem.png in the
%   folder of this file. The models are
%   only loaded, never saved: the automatic arrangement of the blocks is
%   applied in memory and discarded on close.

here = fileparts(mfilename('fullpath'));
sat_dir = fullfile(here, 'sat_model');
addpath(fullfile(sat_dir, 'functionsTesi'));
addpath(fullfile(sat_dir, 'subsystemsTesi'));

load_system(fullfile(here, 'tc_chain.slx'));
Simulink.BlockDiagram.arrangeSystem('tc_chain');
print('-stc_chain', '-dpng', '-r200', fullfile(here, 'diagram_tc_chain.png'));
close_system('tc_chain', 0);

load_system(fullfile(sat_dir, 'provapertesi_injm.slx'));
sub = 'provapertesi_injm/Iniezione guasto giroscopio';
set_param(sub, 'Permissions', 'ReadWrite');
Simulink.BlockDiagram.arrangeSystem(sub);
print(['-s' sub], '-dpng', '-r200', fullfile(here, 'diagram_injm_subsystem.png'));
close_system('provapertesi_injm', 0);
end
