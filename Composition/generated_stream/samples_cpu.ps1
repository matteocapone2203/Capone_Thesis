# Composes the long streams with durations in source-channel samples for the three
# Simulink day runs, two at a time, then runs the random forest and downstream evaluations.
# The study root defaults to the parent of the folder of this script and can be
# overridden with the TESI_STUDY_ROOT environment variable.
$studyRoot = if ($env:TESI_STUDY_ROOT) { $env:TESI_STUDY_ROOT } else { Split-Path -Parent $PSScriptRoot }
$here = "$studyRoot\generated_stream"
$res = "$here\results"
$log = "$res\stream_samples_console.txt"
$runs = @{"" = $null; "_day_seed2" = "$studyRoot\longrun\day_seed2.mat"; "_day_seed3" = "$studyRoot\longrun\day_seed3.mat"}
$procs = @()
foreach ($tag in "", "_day_seed2", "_day_seed3") {
    "== streams $tag $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
    $a = @("$here\stream_samples.py")
    if ($runs[$tag]) { $a += $runs[$tag] }
    $procs += Start-Process python -ArgumentList $a -NoNewWindow -PassThru -RedirectStandardOutput "$res\stream_samples${tag}_out.txt" -RedirectStandardError "$res\stream_samples${tag}_err.txt"
    if ($procs.Count -eq 2) { $procs | Wait-Process; $procs = @() }
}
$procs | Wait-Process
New-Item -ItemType Directory -Force "$res\renorm_samples" | Out-Null
foreach ($tag in "", "_day_seed2", "_day_seed3") {
    foreach ($mode in "rf", "tstr") {
        "== $mode $tag $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
        if ($tag) { python "$here\samples_eval.py" $mode $tag *>> $log } else { python "$here\samples_eval.py" $mode *>> $log }
    }
}
"== done $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
