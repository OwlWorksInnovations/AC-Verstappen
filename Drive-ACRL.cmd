@echo off
setlocal
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -NoExit -File "%~dp0tools\cm-mode\drive.ps1" %*
