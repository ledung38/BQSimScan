param(
    [ValidateSet("5m", "15m", "1h", "4h", "1d")]
    [string]$Interval = "1d",
    [switch]$SkipSync,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Khong tim thay .venv\Scripts\python.exe. Hay chay setup Python truoc."
}

$PauseFile = Join-Path $RepoRoot "research_factory\PAUSE"
if (Test-Path $PauseFile) {
    Write-Host "[PAUSED] Dang bat cong tac PAUSE ($PauseFile). Dung chay de tiet kiem quota." -ForegroundColor Yellow
    exit 0
}

Write-Host "=== [0-TOKEN PREP] Interval: $Interval ===" -ForegroundColor Cyan

if (-not $SkipSync) {
    if ($DryRun) {
        & $Python -m research_factory.data_sync --interval $Interval --dry-run
    } else {
        & $Python -m research_factory.data_sync --interval $Interval
    }
}

& $Python -m research_factory.brief_builder --interval $Interval
Write-Host "=== DONE: context_brief.md & daily report da san sang ===" -ForegroundColor Green
