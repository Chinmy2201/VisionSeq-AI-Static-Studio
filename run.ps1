$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

Write-Host ""
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "       VisionSeq AI - Windows Local Launcher" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Verify virtual environment
if (-not (Test-Path $Python)) {
    Write-Host "[ERROR] Virtual environment Python not found." -ForegroundColor Red
    exit 1
}

Write-Host "[OK] Virtual environment found." -ForegroundColor Green

# 2. Verify required model and scaler files
$RequiredFiles = @(
    "data\cnn_weights.pth",
    "data\rnn_weights.pth",
    "data\lstm_weights.pth",
    "data\gru_weights.pth",
    "data\scaler_bounds.npy"
)

foreach ($File in $RequiredFiles) {
    if (-not (Test-Path (Join-Path $ProjectRoot $File))) {
        Write-Host "[ERROR] Required file missing: $File" -ForegroundColor Red
        exit 1
    }
    Write-Host "[OK] $File" -ForegroundColor Green
}

# 3. Check whether port 8090 is already occupied
$PortInUse = Get-NetTCPConnection -LocalPort 8090 -State Listen -ErrorAction SilentlyContinue

if ($PortInUse) {
    Write-Host "[ERROR] Port 8090 is already in use." -ForegroundColor Red
    Write-Host "Stop the existing server before launching another instance."
    exit 1
}

# 4. Launch FastAPI
Write-Host ""
Write-Host "[STARTING] VisionSeq AI on http://127.0.0.1:8090" -ForegroundColor Green
Write-Host "[INFO] Press Ctrl+C to stop the server." -ForegroundColor Yellow

& $Python -m uvicorn app:app --host 127.0.0.1 --port 8090

if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] FastAPI server exited with an error." -ForegroundColor Red
    exit $LASTEXITCODE
}
