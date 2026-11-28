@echo off
setlocal
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -NoExit -File "%~dp0tools\cm-mode\start-training.ps1" %*
if errorlevel 1 pause
