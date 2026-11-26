param([string]$tag, [string]$name)
# Runs the random forest and downstream evaluations of the fresh-pool streams of one day.
# Arguments: the day tag passed to fresh_eval.py and a short name for the log files.
# The study root defaults to the parent of the folder of this script and can be
# overridden with the TESI_STUDY_ROOT environment variable.
$studyRoot = if ($env:TESI_STUDY_ROOT) { $env:TESI_STUDY_ROOT } else { Split-Path -Parent $PSScriptRoot }
$here = "$studyRoot\frozen_generator"
foreach ($mode in @("rf", "tstr")) {
    $log = Join-Path $here ("fresh_eval_" + $mode + "_" + $name + ".log")
    $err = Join-Path $here ("fresh_eval_" + $mode + "_" + $name + ".err")
    $p = Start-Process -FilePath python -ArgumentList @("fresh_eval.py", $mode, $tag) -WorkingDirectory $here -RedirectStandardOutput $log -RedirectStandardError $err -NoNewWindow -PassThru
    $p.WaitForExit()
    Add-Content -Path (Join-Path $here "fresh_eval.done") -Value ($name + " " + $mode + " " + (Get-Date -Format "HH:mm"))
}
