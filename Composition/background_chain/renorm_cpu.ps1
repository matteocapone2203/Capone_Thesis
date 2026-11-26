# Repeats the random forest and downstream evaluations of the stream layers with matched
# normalization for the three Simulink day runs and for the channel splits.
# The study root defaults to the parent of the folder of this script and can be
# overridden with the TESI_STUDY_ROOT environment variable.
$studyRoot = if ($env:TESI_STUDY_ROOT) { $env:TESI_STUDY_ROOT } else { Split-Path -Parent $PSScriptRoot }
$here = "$studyRoot\background_chain"
$log = "$here\results\renorm\console_cpu.txt"
New-Item -ItemType Directory -Force "$here\results\renorm" | Out-Null
foreach ($tag in "", "_day_seed2", "_day_seed3") {
    foreach ($mode in "rf", "tstr") {
        "== $mode $tag $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
        if ($tag) { python "$here\renorm_eval.py" $mode $tag *>> $log } else { python "$here\renorm_eval.py" $mode *>> $log }
    }
}
"== splits $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
python "$here\renorm_eval.py" splits *>> $log
"== done $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
