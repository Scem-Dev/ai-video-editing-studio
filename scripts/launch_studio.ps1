$ErrorActionPreference = "Stop"
$Host.UI.RawUI.WindowTitle = "AI Video Editing Studio"

$Root = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $Root "backend"
$FrontendDir = Join-Path $Root "frontend"
$BackendPython = Join-Path $BackendDir ".venv\Scripts\python.exe"
$BackendPort = 8000
$FrontendPort = 3000
$FrontendUrl = "http://127.0.0.1:$FrontendPort"
$BackendUrl = "http://127.0.0.1:$BackendPort"

function Test-LocalPort {
    param([int]$Port)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $async = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        $connected = $async.AsyncWaitHandle.WaitOne(250, $false)
        if ($connected -and $client.Connected) {
            $client.EndConnect($async)
            return $true
        }
        return $false
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Stop-ProcessTree {
    param([int]$ProcessId)
    if ($ProcessId -gt 0) {
        & taskkill /PID $ProcessId /T /F 2>$null | Out-Null
    }
}

if (-not (Test-Path $BackendPython)) {
    Write-Host "[ERROR] Backend virtual environment not found at: $BackendPython" -ForegroundColor Red
    Write-Host "Run 'cd backend; uv sync' first." -ForegroundColor Yellow
    exit 1
}

$BackendAlreadyRunning = Test-LocalPort -Port $BackendPort
$FrontendAlreadyRunning = Test-LocalPort -Port $FrontendPort

if ($BackendAlreadyRunning -and $FrontendAlreadyRunning) {
    Write-Host "AI Video Editing Studio is already running!" -ForegroundColor Green
    Write-Host "Opening $FrontendUrl in your browser..." -ForegroundColor Cyan
    Start-Process $FrontendUrl
    Start-Sleep -Seconds 2
    exit 0
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Starting AI Video Editing Studio..." -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$BackendProc = $null
$FrontendProc = $null

try {
    if (-not $BackendAlreadyRunning) {
        Write-Host "[1/2] Launching FastAPI Backend ($BackendUrl)..." -ForegroundColor Yellow
        $BackendProc = Start-Process -FilePath $BackendPython `
            -ArgumentList "-m", "uvicorn", "app.main:app", "--reload", "--reload-dir", "app", "--host", "127.0.0.1", "--port", "$BackendPort" `
            -WorkingDirectory $BackendDir `
            -NoNewWindow `
            -PassThru
    } else {
        Write-Host "[1/2] Backend already running on port $BackendPort." -ForegroundColor Green
    }

    if (-not $FrontendAlreadyRunning) {
        Write-Host "[2/2] Launching Next.js Frontend ($FrontendUrl)..." -ForegroundColor Yellow
        $FrontendProc = Start-Process -FilePath "npm.cmd" `
            -ArgumentList "run", "dev" `
            -WorkingDirectory $FrontendDir `
            -NoNewWindow `
            -PassThru
    } else {
        Write-Host "[2/2] Frontend already running on port $FrontendPort." -ForegroundColor Green
    }

    Write-Host "Waiting for services to become ready..." -ForegroundColor Cyan
    $Deadline = (Get-Date).AddSeconds(60)
    $BackendReady = $BackendAlreadyRunning
    $FrontendReady = $FrontendAlreadyRunning

    while ((Get-Date) -lt $Deadline) {
        if (-not $BackendReady) { $BackendReady = Test-LocalPort -Port $BackendPort }
        if (-not $FrontendReady) { $FrontendReady = Test-LocalPort -Port $FrontendPort }

        if ($BackendReady -and $FrontendReady) {
            break
        }
        if ($BackendProc -and $BackendProc.HasExited) {
            throw "Backend process exited unexpectedly (exit code $($BackendProc.ExitCode))."
        }
        if ($FrontendProc -and $FrontendProc.HasExited) {
            throw "Frontend process exited unexpectedly (exit code $($FrontendProc.ExitCode))."
        }
        Start-Sleep -Milliseconds 500
    }

    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host "  AI Video Editing Studio is running!" -ForegroundColor Green
    Write-Host "  Frontend : $FrontendUrl" -ForegroundColor White
    Write-Host "  Backend  : $BackendUrl (Docs: $BackendUrl/docs)" -ForegroundColor White
    Write-Host "  Keep this window open while using the app." -ForegroundColor Gray
    Write-Host "  Press Ctrl+C or close this window to stop both servers." -ForegroundColor Yellow
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host ""

    Start-Process $FrontendUrl

    # Keep running until user interrupts (Ctrl+C) or a launched server stops
    while ($true) {
        if ($BackendProc -and $BackendProc.HasExited) {
            Write-Host "Backend stopped (exit code $($BackendProc.ExitCode)). Shutting down..." -ForegroundColor Yellow
            break
        }
        if ($FrontendProc -and $FrontendProc.HasExited) {
            Write-Host "Frontend stopped (exit code $($FrontendProc.ExitCode)). Shutting down..." -ForegroundColor Yellow
            break
        }
        Start-Sleep -Seconds 1
    }
} finally {
    Write-Host "`nStopping AI Video Editing Studio services..." -ForegroundColor Yellow
    if ($FrontendProc -and -not $FrontendProc.HasExited) {
        Stop-ProcessTree -ProcessId $FrontendProc.Id
    }
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Stop-ProcessTree -ProcessId $BackendProc.Id
    }
    Write-Host "Stopped." -ForegroundColor Green
}
