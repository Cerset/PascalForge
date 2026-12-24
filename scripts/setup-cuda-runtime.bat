@echo off
chcp 65001 >nul
setlocal
echo ============================================================
echo   PascalForge - Windows CUDA 12.6 Runtime Auto Setup
echo ============================================================
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-cuda-runtime.ps1" -TargetDir "%~dp0." %*
echo.
if errorlevel 1 (
    echo [FAILED] Setup encountered an error. See messages above.
) else (
    echo [READY] CUDA 12.6 runtime ready. Run llama-server.exe / llama-cli.exe as usual.
)
pause
