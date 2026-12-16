param(
    [string]$Time = "07:15",
    [ValidateSet("5m", "15m", "1h", "4h", "1d")]
    [string]$Interval = "1d",
    [string]$TaskName = "BQSimScan_Daily_ZeroToken_Prep"
)

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ScriptPath = Join-Path $RepoRoot "run_daily_zero_token.ps1"

$Action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$ScriptPath`" -Interval $Interval"
$Trigger = New-ScheduledTaskTrigger -Daily -At $Time
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Force | Out-Null
Write-Host "Da dang ky Windows Task Scheduler: '$TaskName' chay luc $Time hang ngay (Interval=$Interval, 0 token)." -ForegroundColor Green
