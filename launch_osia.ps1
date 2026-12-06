<#
.SYNOPSIS
    OSIA Windows Launcher (Backend + Flutter Desktop UI + Clean Shutdown)
.DESCRIPTION
    Resolves the local Python virtual environment, starts backend\api.py if not
    already running on port 8000, launches the Flutter Windows release binary
    (or falls back to `flutter run -d windows` in dev mode), and guarantees
    graceful backend + KoboldCpp shutdown when the UI window closes.
#>
param(
    [switch]$Dev,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

# 1. Resolve Python executable
$PythonCandidates = @(
    (Join-Path $RootDir "venv\Scripts\python.exe"),
    (Join-Path $RootDir ".venv\Scripts\python.exe"),
    (Join-Path (Split-Path -Parent $RootDir) "venv\Scripts\python.exe")
)

$PythonBin = $null
foreach ($cand in $PythonCandidates) {
    if (Test-Path $cand) {
        $PythonBin = (Resolve-Path $cand).Path
        break
    }
}
if (-not $PythonBin) {
    $cmdPy = Get-Command python -ErrorAction SilentlyContinue
    if ($cmdPy) { $PythonBin = $cmdPy.Source }
}
if (-not $PythonBin) {
    Write-Host "[ERROR] Python 3 not found. Create a venv or add Python to PATH." -ForegroundColor Red
    exit 1
}
Write-Host "[OSIA] Using Python: $PythonBin" -ForegroundColor Cyan

function Test-OsiaHealth {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/v1/health" -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

# 2. Start OSIA backend if not already running on port 8000
$BackendProc = $null
$BackendLog = Join-Path $RootDir "backend\osia_backend.log"
$BackendErrLog = Join-Path $RootDir "backend\osia_backend.err.log"

if (-not (Test-OsiaHealth)) {
    Write-Host "[OSIA] Starting backend server..." -ForegroundColor Cyan
    $env:PYTHONUNBUFFERED = "1"
    $ApiScript = Join-Path $RootDir "backend\api.py"
    $BackendProc = Start-Process -FilePath $PythonBin `
        -ArgumentList @("`"$ApiScript`"") `
        -WorkingDirectory $RootDir `
        -RedirectStandardOutput $BackendLog `
        -RedirectStandardError $BackendErrLog `
        -WindowStyle Hidden `
        -PassThru

    Write-Host "[OSIA] Backend PID: $($BackendProc.Id) - waiting for health check..." -ForegroundColor DarkGray
    $Ready = $false
    for ($i = 0; $i -lt 40; $i++) {
        if (Test-OsiaHealth) {
            $Ready = $true
            break
        }
        if ($BackendProc.HasExited) {
            Write-Host "[ERROR] Backend crashed during startup (exit $($BackendProc.ExitCode)). Check $BackendLog / $BackendErrLog" -ForegroundColor Red
            exit 1
        }
        Start-Sleep -Milliseconds 500
    }

    if (-not $Ready) {
        Write-Host "[ERROR] Timed out waiting for backend at http://127.0.0.1:8000. Check $BackendLog" -ForegroundColor Red
        try { & taskkill /F /T /PID $BackendProc.Id | Out-Null } catch {}
        exit 1
    }
    Write-Host "[OSIA] Backend is healthy and ready." -ForegroundColor Green
} else {
    Write-Host "[OSIA] Backend is already running on http://127.0.0.1:8000." -ForegroundColor Yellow
}

# 3. Launch Flutter UI inside try/finally for guaranteed cleanup
try {
    $AppCandidates = @(
        (Join-Path $RootDir "release\osia_flutter.exe"),
        (Join-Path $RootDir "flutter_ui\build\windows\x64\runner\Release\osia_flutter.exe")
    )
    $AppBin = $null
    if (-not $Dev) {
        foreach ($cand in $AppCandidates) {
            if (Test-Path $cand) {
                $AppBin = (Resolve-Path $cand).Path
                break
            }
        }
    }

    if ($AppBin) {
        Write-Host "[OSIA] Launching Desktop UI: $AppBin" -ForegroundColor Green
        if ($AppArgs -and $AppArgs.Count -gt 0) {
            & $AppBin @AppArgs
        } else {
            & $AppBin
        }
    } elseif (Get-Command flutter -ErrorAction SilentlyContinue) {
        Write-Host "[OSIA] Release binary not found (or -Dev set); launching via 'flutter run -d windows'..." -ForegroundColor Yellow
        Push-Location (Join-Path $RootDir "flutter_ui")
        try {
            & flutter run -d windows
        } finally {
            Pop-Location
        }
    } else {
        Write-Host "[ERROR] Compiled Windows binary not found and 'flutter' is not on PATH." -ForegroundColor Red
        Write-Host "        Build it first: cd flutter_ui; flutter build windows --release" -ForegroundColor Yellow
        exit 1
    }
} finally {
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Write-Host "[OSIA] Shutting down backend and local KoboldCpp models..." -ForegroundColor Cyan
        try {
            Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/v1/shutdown" -Method Post -TimeoutSec 3 -UseBasicParsing -ErrorAction SilentlyContinue | Out-Null
        } catch {}
        Start-Sleep -Milliseconds 800
        if (-not $BackendProc.HasExited) {
            try { & taskkill /F /T /PID $BackendProc.Id 2>$null | Out-Null } catch {}
        }
    }
}
