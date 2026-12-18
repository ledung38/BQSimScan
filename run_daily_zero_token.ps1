param(
    [ValidateSet("5m", "15m", "1h", "4h", "1d")]
    [string]$Interval = "1d",
    [switch]$SkipSync,
    [switch]$SkipDerivatives,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    $Python = $VenvPython
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $Python = (Get-Command python).Source
} else {
    throw "Khong tim thay .venv\Scripts\python.exe hoac python trong PATH."
}

$PauseFile = Join-Path $RepoRoot "research_factory\PAUSE"
if (Test-Path $PauseFile) {
    Write-Host "[PAUSED] Dang bat cong tac PAUSE ($PauseFile). Dung chay de tiet kiem quota." -ForegroundColor Yellow
    exit 0
}

Write-Host "=== [0-TOKEN PREP] Interval: $Interval | Python: $Python ===" -ForegroundColor Cyan

if (-not $SkipSync) {
    if ($DryRun) {
        & $Python -m research_factory.data_sync --interval $Interval --dry-run
    } else {
        & $Python -m research_factory.data_sync --interval $Interval
        if (-not $SkipDerivatives -and ($Interval -eq "1d" -or $Interval -eq "1h")) {
            $DerivDays = if ($Interval -eq "1d") { 1900 } else { 30 }
            & $Python -m research_factory.fetch_derivatives --interval $Interval --days $DerivDays
        }
    }
}

& $Python -m research_factory.brief_builder --interval $Interval
Write-Host "=== DONE: context_brief_$Interval.md & daily report da san sang ===" -ForegroundColor Green
