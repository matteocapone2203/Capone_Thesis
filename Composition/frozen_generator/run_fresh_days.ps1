# Composes the frozen streams with freshly generated shape pools for the three Simulink
# day runs, one after the other, and records the exit code of each run.
# The study root defaults to the parent of the folder of this script and can be
# overridden with the TESI_STUDY_ROOT environment variable.
$studyRoot = if ($env:TESI_STUDY_ROOT) { $env:TESI_STUDY_ROOT } else { Split-Path -Parent $PSScriptRoot }
$here = "$studyRoot\frozen_generator"
$lr = "$studyRoot\longrun"
$runs = @(
    @{ name = "day1"; args = @("stream_fresh.py") },
    @{ name = "day2"; args = @("stream_fresh.py", "$lr\day_seed2.mat") },
    @{ name = "day3"; args = @("stream_fresh.py", "$lr\day_seed3.mat") }
)
foreach ($r in $runs) {
    $log = Join-Path $here ("stream_fresh_" + $r.name + ".log")
    $err = Join-Path $here ("stream_fresh_" + $r.name + ".err")
    $p = Start-Process -FilePath python -ArgumentList $r.args -WorkingDirectory $here -RedirectStandardOutput $log -RedirectStandardError $err -NoNewWindow -PassThru
    $p.WaitForExit()
    Add-Content -Path (Join-Path $here "stream_fresh_days.done") -Value ($r.name + " exit " + $p.ExitCode + " " + (Get-Date -Format "HH:mm"))
}
