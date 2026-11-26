# Composes the long streams with the group-matched background source (copied and generated
# variants) for the three Simulink day runs, then runs the random forest and downstream
# evaluations of each day. Output is appended to a console log in the results folder.
# The study root defaults to the parent of the folder of this script and can be
# overridden with the TESI_STUDY_ROOT environment variable.
$studyRoot = if ($env:TESI_STUDY_ROOT) { $env:TESI_STUDY_ROOT } else { Split-Path -Parent $PSScriptRoot }
$here = "$studyRoot\background_chain"
$res = "$here\results"
$log = "$res\stream_background_group_console.txt"
$runs = @{"" = $null; "_day_seed2" = "$studyRoot\longrun\day_seed2.mat"; "_day_seed3" = "$studyRoot\longrun\day_seed3.mat"}
foreach ($tag in "", "_day_seed2", "_day_seed3") {
    "== streams $tag $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
    $procs = @()
    foreach ($mode in "copied", "generated") {
        $a = @("$here\stream_background_group.py", $mode)
        if ($runs[$tag]) { $a += $runs[$tag] }
        $procs += Start-Process python -ArgumentList $a -NoNewWindow -PassThru -RedirectStandardOutput "$res\group_${mode}${tag}_out.txt" -RedirectStandardError "$res\group_${mode}${tag}_err.txt"
    }
    $procs | Wait-Process
    foreach ($mode in "copied", "generated") { Get-Content "$res\group_${mode}${tag}_out.txt" -Tail 3 | Out-File -Append -Encoding utf8 $log }
}
New-Item -ItemType Directory -Force "$res\renorm_group" | Out-Null
foreach ($tag in "", "_day_seed2", "_day_seed3") {
    foreach ($mode in "rf", "tstr") {
        "== $mode $tag $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
        if ($tag) { python "$here\group_eval.py" $mode $tag *>> $log } else { python "$here\group_eval.py" $mode *>> $log }
    }
}
"== done $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
