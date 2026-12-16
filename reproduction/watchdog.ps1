# Giam sat run_remaining.cmd: neu no chet truoc khi xong thi chay lai (toi da 10 lan). Ghi log moi phut.
$root = Split-Path $PSScriptRoot -Parent
$log = Join-Path $root 'results\logs\watchdog.log'
$summary = Join-Path $root 'results\summary.md'
$cmdFile = Join-Path $PSScriptRoot 'run_remaining.cmd'
function Write-Log($m) { Add-Content -Path $log -Encoding utf8 -Value ("{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $m) }
$restarts = 0
Write-Log "START"
while ($true) {
  $n = @(Get-ChildItem (Join-Path $root 'results\raw') -Filter *.csv).Count
  $alive = @(Get-CimInstance Win32_Process -Filter "Name='cmd.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'run_remaining\.cmd' }).Count
  $os = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
  $freeGB = [math]::Round($os.FreeVirtualMemory / 1MB, 1)
  Write-Log "files=$n/72 alive=$alive commitFreeGB=$freeGB restarts=$restarts"
  if ($os -and $alive -eq 0) {
    if ($n -ge 72 -and (Test-Path $summary)) { Write-Log "DONE"; break }
    if ($restarts -ge 10) { Write-Log "GIVEUP"; break }
    $restarts++
    Write-Log "RESTART $restarts"
    Start-Process cmd.exe -ArgumentList "/c `"`"$cmdFile`"`"" -WorkingDirectory $root -WindowStyle Hidden
  }
  Start-Sleep 60
}
