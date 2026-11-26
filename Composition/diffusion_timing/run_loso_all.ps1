# Eleven trainings of 30 minutes, one after the other: the reference on all sources, then one per left-out source.
# A training whose report already exists is skipped, so the sequence can be resumed.
# While this script runs, the system is kept from idle sleep (process-level request, released at exit).
$studyRoot = if ($env:TESI_STUDY_ROOT) { $env:TESI_STUDY_ROOT } else { Split-Path -Parent $PSScriptRoot }
Add-Type -Namespace Power -Name Exec -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Power.Exec]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
$wd = "$studyRoot\diffusion_timing"
$py = Join-Path $wd "timing_diffusion_loso.py"
$res = Join-Path $wd "results\leave_one_out"
New-Item -ItemType Directory -Force $res | Out-Null
$runs = @(
    @("none", "loso_ref"),
    @("ALFA", "loso_alfa"),
    @("BGL", "loso_bgl"),
    @("CATS", "loso_cats"),
    @("ESA", "loso_esa"),
    @("Hill of Towie", "loso_hot"),
    @("Kelmarsh", "loso_kel"),
    @("NASA", "loso_nasa"),
    @("NOAA", "loso_noaa"),
    @("NOAA TDRS-1 upsets", "loso_tdrs"),
    @("RflyMAD", "loso_rfly")
)
$log = Join-Path $res "run_log.txt"
foreach ($r in $runs) {
    $src = $r[0]; $tag = $r[1]
    if (Test-Path (Join-Path $res "train_${tag}_seed1.json")) { continue }
    Add-Content -Path $log -Value ("{0} start {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $tag) -Encoding utf8
    $p = Start-Process python -ArgumentList "`"$py`" --leave_out `"$src`" --tag $tag --seeds 1 --minutes 30" -WorkingDirectory $wd -RedirectStandardOutput (Join-Path $res "${tag}_stdout.txt") -RedirectStandardError (Join-Path $res "${tag}_stderr.txt") -NoNewWindow -PassThru
    $p.WaitForExit()
    Add-Content -Path $log -Value ("{0} end {1} exit {2}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $tag, $p.ExitCode) -Encoding utf8
}
