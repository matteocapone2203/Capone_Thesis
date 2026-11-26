# Compares the Python and Simulink windows of the ESA window banks with the corrected
# toggle sign for the three ESA classes, then writes the sign summary.
# The study root defaults to the parent of the folder of this script and can be
# overridden with the TESI_STUDY_ROOT environment variable.
$studyRoot = if ($env:TESI_STUDY_ROOT) { $env:TESI_STUDY_ROOT } else { Split-Path -Parent $PSScriptRoot }
foreach ($c in 'Anomalies','Rare_Events','Comm_Gaps') { python "$studyRoot\background_chain\esa_bank_sign.py" simcompare $c }
python "$studyRoot\background_chain\esa_bank_sign.py" sign
