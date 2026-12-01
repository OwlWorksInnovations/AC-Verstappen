@echo off
setlocal
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -NoExit -File "%~dp0tools\cm-mode\start-training.ps1" -Config configs/akina_downhill_cuda.toml %*
if errorlevel 1 pause
