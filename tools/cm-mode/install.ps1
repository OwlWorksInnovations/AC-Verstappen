param(
  [switch]$Uninstall
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$ac = 'C:\Program Files (x86)\Steam\steamapps\common\assettocorsa'
$cmPreset = Join-Path $env:LOCALAPPDATA 'AcTools Content Manager\Presets\Quick Drive'
$modeSrc = Join-Path $PSScriptRoot 'acrl-akina'
$modeDst = Join-Path $ac 'extension\lua\new-modes\acrl-akina'
$aiSrc = Join-Path $root 'tools\lua\AiLoop'
$aiDst = Join-Path $ac 'apps\lua\AiLoop'

function Ensure-Dir($p) { if (!(Test-Path $p)) { New-Item -ItemType Directory -Force -Path $p | Out-Null } }

if ($Uninstall) {
  foreach ($p in @($modeDst, $aiDst)) { if (Test-Path $p) { Remove-Item -Recurse -Force $p; Write-Host "removed $p" } }
  $preset = Join-Path $cmPreset 'ACRL Akina Training.cmpreset'
  if (Test-Path $preset) { Remove-Item -Force $preset; Write-Host "removed $preset" }
  exit 0
}

if (!(Test-Path $ac)) { throw "Assetto Corsa not found at $ac" }

# Install Lua apps / CM mode
Ensure-Dir (Split-Path -Parent $modeDst)
if (Test-Path $modeDst) { Remove-Item -Recurse -Force $modeDst }
Copy-Item -Recurse -Force $modeSrc $modeDst
Write-Host "installed CM mode -> $modeDst"

# AiLoop is no longer used: the Python env resets cars itself through CSP's
# teleport, and a second reset owner would fight it. Remove old installs.
if (Test-Path $aiDst) { Remove-Item -Recurse -Force $aiDst; Write-Host "removed obsolete AiLoop app -> $aiDst" }

# Quick Drive preset for double-click launcher
Ensure-Dir $cmPreset
$car = 'ks_toyota_ae86'
$cfg = Get-Content (Join-Path $modeSrc 'settings.ini') -Raw
if ($cfg -match '(?m)^CAR_ID=(.+)$') { $car = $Matches[1].Trim() }

$preset = @"
[SETTINGS]
MODE=PRACTICE
TRACK=pk_akina
CONFIG_TRACK=akina_downhill
CARS=$car
AI_LEVEL=95
DRIVABLE=1
PENALTIES=0
JUMP_START=0
RACE_LAPS=0
TIME=46800
__CM_CUSTOM_MODE=acrl-akina

[CAR_0]
CAR_ID=$car
SKIN=
SETUP=
BALLAST=0
RESTRICTOR=0
DRIVER_NAME=
NATIONALITY=
NATION_CODE=

[__CM_EXTENDED]
__CM_RACE_INFINITE=1
__CM_TRACK_STATE_INDEX=0
__CM_WEATHER_TYPE_ID=-1
__CM_WEATHER_CONTROLLER=sol2static
__CM_TEMPERATURE=18
__CM_ROAD_TEMPERATURE=24
__CM_TIME=46800
__CM_TIME_MULT=0
__CM_PENALTIES=0
__CM_AI_LEVEL=95
__CM_AI_AGGRESSION=0
__CM_AI_STRENGTH_RANGE=0
__CM_JUMP_START=0
__CM_CUSTOM_MODE=acrl-akina
"@

$presetPath = Join-Path $cmPreset 'ACRL Akina Training.cmpreset'
$preset | Set-Content -Path $presetPath -Encoding UTF8
Write-Host "wrote Quick Drive preset -> $presetPath"

# Desktop launcher
$desktop = [Environment]::GetFolderPath('Desktop')
# Start-ACRL-Akina.cmd lives in the repo root and finds its own folder (%~dp0).
$launcher = Join-Path $root 'Start-ACRL-Akina.cmd'

$wsh = New-Object -ComObject WScript.Shell
$shortcut = $wsh.CreateShortcut((Join-Path $desktop 'ACRL Akina Training.lnk'))
$shortcut.TargetPath = $launcher
$shortcut.WorkingDirectory = $root
$shortcut.Description = 'Start ACRL Akina training (AC + Python trainer)'
$cmExe = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'Content Manager.exe'
if (Test-Path $cmExe) { $shortcut.IconLocation = "$cmExe,0" }
$shortcut.Save()
Write-Host "created desktop shortcut"

Write-Host ""
Write-Host "Done. Double-click 'ACRL Akina Training' on the desktop, or run Start-ACRL-Akina.cmd"
Write-Host "If CM was open, restart it so it picks up the new custom mode."