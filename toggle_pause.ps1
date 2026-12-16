param(
    [ValidateSet("on", "off", "status")]
    [string]$Mode = "status"
)

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PauseFile = Join-Path $RepoRoot "research_factory\PAUSE"

if ($Mode -eq "on") {
    New-Item -ItemType File -Path $PauseFile -Force | Out-Null
    Write-Host "[PAUSE = ON] Da tam dung AI Research de danh 100% quota cho code." -ForegroundColor Yellow
} elseif ($Mode -eq "off") {
    if (Test-Path $PauseFile) { Remove-Item $PauseFile -Force }
    Write-Host "[PAUSE = OFF] AI Research da san sang chay theo lich." -ForegroundColor Green
} else {
    if (Test-Path $PauseFile) {
        Write-Host "[STATUS] PAUSE = ON (dang tam dung AI Research)" -ForegroundColor Yellow
    } else {
        Write-Host "[STATUS] PAUSE = OFF (AI Research dang hoat dong)" -ForegroundColor Green
    }
}
