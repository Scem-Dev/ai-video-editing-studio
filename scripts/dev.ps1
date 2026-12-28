param(
    [switch]$SkipChecks
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

if (-not $SkipChecks) {
    python "$Root\scripts\check_deps.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Dependency check failed. Fix issues above before launching."
        exit 1
    }
}

Write-Host "Starting AI Video Studio Backend (http://127.0.0.1:8000) and Frontend (http://127.0.0.1:3000)..." -ForegroundColor Cyan

$BackendJob = Start-Process -FilePath "uv" -ArgumentList "run", "uvicorn", "app.main:app", "--reload", "--reload-dir", "app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory "$Root\backend" -PassThru
$FrontendJob = Start-Process -FilePath "npm.cmd" -ArgumentList "run", "dev" -WorkingDirectory "$Root\frontend" -PassThru

try {
    Write-Host "Press Ctrl+C to stop both services." -ForegroundColor Yellow
    Wait-Process -Id $BackendJob.Id, $FrontendJob.Id
} finally {
    if (-not $BackendJob.HasExited) { Stop-Process -Id $BackendJob.Id -Force -ErrorAction SilentlyContinue }
    if (-not $FrontendJob.HasExited) { Stop-Process -Id $FrontendJob.Id -Force -ErrorAction SilentlyContinue }
}
