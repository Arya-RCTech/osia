@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_osia.ps1" %*
if errorlevel 1 (
    echo.
    echo [OSIA] Launcher exited with error %ERRORLEVEL%.
    pause
)
endlocal
