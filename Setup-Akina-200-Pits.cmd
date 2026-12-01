@echo off
setlocal
cd /d "%~dp0"

rem Interactive track setup: asks for the track, layout, car, tyre compound and
rem how many AI cars you want, then patches the track's pit boxes and points the
rem trainer/launcher at them. Close Assetto Corsa first. If the AC install is
rem under Program Files, run this file as administrator.
rem
rem Extra arguments override the prompts, e.g.:
rem   Setup-Akina-200-Pits.cmd --dry-run
rem   Setup-Akina-200-Pits.cmd --ac "D:\SteamLibrary\steamapps\common\assettocorsa"
rem   Setup-Akina-200-Pits.cmd --yes --track pk_akina --layout akina_downhill --car ks_toyota_ae86 --tyres Street --cars 199

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

"%PY%" tools\track\setup_akina_pits.py %*
if errorlevel 1 pause
