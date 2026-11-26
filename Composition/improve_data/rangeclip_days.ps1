# Composes and evaluates the range saturation variants of the acquisition chain on
# the fitting half for the three Simulink day runs.
# The study root defaults to the parent of the folder of this script and can be
# overridden with the TESI_STUDY_ROOT environment variable.
$studyRoot = if ($env:TESI_STUDY_ROOT) { $env:TESI_STUDY_ROOT } else { Split-Path -Parent $PSScriptRoot }
$py = "$studyRoot\improve_data\chain_range_clip.py"
$out = "$studyRoot\improve_data\results\rangeclip"
python $py 1 clip_n100f010s3,clip_n050f010s3 *> "$out\rangeclip_stdout_day1_more.txt"
python $py 2 clip_flat050,clip_n100f025s3,clip_n100f010s3,clip_n050f010s3 *> "$out\rangeclip_stdout_day2.txt"
python $py 3 clip_flat050,clip_n100f025s3,clip_n100f010s3,clip_n050f010s3 *> "$out\rangeclip_stdout_day3.txt"
