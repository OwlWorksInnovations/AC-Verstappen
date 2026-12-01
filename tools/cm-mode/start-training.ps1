param(
  [switch]$NoAC,          # AC is already running in a session: just attach the trainer
  [switch]$NoTrain,       # only launch AC
  [int]$AiCars = 0,       # 0 = settings.ini AI_CARS (default 199), clamped to pit boxes - 1
  [string]$Config = 'configs/akina_downhill.toml',
  [string]$Car = ''
)

# Launches Assetto Corsa straight into a Track Day (practice) session on
# pk_akina/akina_downhill with you in car 0 and N AI AE86s in cars 1..N, then
# attaches the Python trainer to every AI car. Collisions between cars are
# turned off by the trainer through CSP's SimState.v1 shared memory.
#
# It writes Documents\Assetto Corsa\cfg\race.ini (the previous one is backed up
# to race.ini.acrl-backup) and starts acs.exe directly. Steam must be running.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root

trap {
  Write-Host ""
  Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
  Write-Host $_.ScriptStackTrace -ForegroundColor DarkRed
  Write-Host "Launcher stopped. Fix the issue above, then run Start-ACRL-Akina.cmd again."
  exit 1
}

$ac      = 'C:\Program Files (x86)\Steam\steamapps\common\assettocorsa'
$track   = 'pk_akina'
$layout  = 'akina_downhill'
$docsCfg = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'Assetto Corsa\cfg'

# --- settings ---------------------------------------------------------------
$settingsPath = Join-Path $PSScriptRoot 'acrl-akina\settings.ini'
$settings = @{}
if (Test-Path $settingsPath) {
  foreach ($line in Get-Content $settingsPath) {
    if ($line -match '^\s*;') { continue }
    if ($line -match '^([^=]+)=(.*)$') { $settings[$Matches[1].Trim()] = $Matches[2].Trim() }
  }
}
if (-not $Car) { $Car = $settings['CAR_ID'] }
if (-not $Car) { $Car = 'ks_toyota_ae86' }
if ($settings['TRACK']) { $track = $settings['TRACK'] }
if ($settings['LAYOUT']) { $layout = $settings['LAYOUT'] }
if ($settings['AC_PATH']) {
  if (Test-Path $settings['AC_PATH']) { $ac = $settings['AC_PATH'] }
  else { Write-Warning "AC_PATH '$($settings['AC_PATH'])' not found; using $ac" }
}
if ($AiCars -le 0) { $AiCars = [int]($(if ($settings['AI_CARS']) { $settings['AI_CARS'] } else { 199 })) }

# --- training graphics preset -----------------------------------------------
# AC rendering 200 cars at full detail competes with the learner for CPU. While
# training runs, swap in a minimal preset (small window, 30 fps cap, no
# shadows/post/CSP effects). Your files are backed up as *.acrl-user and put
# back by a watcher as soon as acs.exe exits.
$gfxFiles = @(
  (Join-Path $docsCfg 'video.ini'),
  (Join-Path $docsCfg 'extension\extra_fx.ini'),
  (Join-Path $docsCfg 'extension\grass_fx.ini'),
  (Join-Path $docsCfg 'extension\particles_fx.ini'),
  (Join-Path $docsCfg 'extension\reflections_fx.ini'),
  (Join-Path $docsCfg 'extension\skidmarks_fx.ini'),
  (Join-Path $docsCfg 'extension\rain_fx.ini'),
  (Join-Path $docsCfg 'python.ini'),
  (Join-Path $ac 'extension\config\new_behaviour.ini')
)

# In-game apps with a per-frame cost that training does not need. Python apps
# are switched off in python.ini; Lua apps that load at startup are moved out
# of apps\lua into apps\lua-acrl-off. Both come back when AC closes.
$offPythonApps = @('SIDEKICK', 'FFBCLIP', 'GMETER', 'CHAT')
$offLuaApps    = @('ext_controls')
$luaDir = Join-Path $ac 'apps\lua'
$luaOff = Join-Path $ac 'apps\lua-acrl-off'

function Restore-UserGraphics {
  foreach ($f in $gfxFiles) {
    if (Test-Path "$f.acrl-user") { Move-Item -Force "$f.acrl-user" $f }
    elseif (Test-Path "$f.acrl-none") { Remove-Item -Force $f -ErrorAction SilentlyContinue; Remove-Item -Force "$f.acrl-none" }
  }
  foreach ($a in $offLuaApps) {
    if ((Test-Path "$luaOff\$a") -and !(Test-Path "$luaDir\$a")) { Move-Item "$luaOff\$a" "$luaDir\$a" }
  }
}

function Set-IniValues($path, $values) {
  # $values: @{ 'SECTION' = @{ KEY = VALUE } }
  $lines = if (Test-Path $path) { [IO.File]::ReadAllLines($path) } else { @() }
  $out = New-Object System.Collections.Generic.List[string]
  $section = ''; $done = @{}
  $flush = {
    param($sec)
    if ($values.ContainsKey($sec)) {
      foreach ($k in $values[$sec].Keys) {
        if (-not $done.ContainsKey("$sec|$k")) { $out.Add("$k=$($values[$sec][$k])"); $done["$sec|$k"] = 1 }
      }
    }
  }
  foreach ($l in $lines) {
    if ($l -match '^\s*\[([^\]]+)\]') { & $flush $section; $section = $Matches[1] }
    elseif ($l -match '^\s*([^;=\s][^=]*?)\s*=' -and $values.ContainsKey($section) -and $values[$section].ContainsKey($Matches[1])) {
      $k = $Matches[1]; $out.Add("$k=$($values[$section][$k])"); $done["$section|$k"] = 1; continue
    }
    $out.Add($l)
  }
  & $flush $section
  foreach ($sec in $values.Keys) {
    $missing = @($values[$sec].Keys | Where-Object { -not $done.ContainsKey("$sec|$_") })
    if ($missing.Count -gt 0) {
      $out.Add(''); $out.Add("[$sec]")
      foreach ($k in $missing) { $out.Add("$k=$($values[$sec][$k])") }
    }
  }
  [IO.File]::WriteAllLines($path, $out, (New-Object System.Text.UTF8Encoding($false)))
}

function Use-TrainingGraphics {
  foreach ($f in $gfxFiles) {
    if ((Test-Path "$f.acrl-user") -or (Test-Path "$f.acrl-none")) { continue }  # already swapped
    if (Test-Path $f) { Copy-Item $f "$f.acrl-user" } else { New-Item -ItemType File "$f.acrl-none" | Out-Null }
  }
  Set-IniValues $gfxFiles[0] @{
    'VIDEO'        = @{ WIDTH = 960; HEIGHT = 540; FULLSCREEN = 0; VSYNC = 0; FPS_CAP_MS = 33.3333; AASAMPLES = 1; AAQUALITY = 0; ANISOTROPIC = 0; SHADOW_MAP_SIZE = 256 }
    'ASSETTOCORSA' = @{ WORLD_DETAIL = 0 }
    'CUBEMAP'      = @{ FACES_PER_FRAME = 0; SIZE = 0; FARPLANE = 0 }
    'EFFECTS'      = @{ SMOKE = 0; MOTION_BLUR = 0; FXAA = 0; RENDER_SMOKE_IN_MIRROR = 0 }
    'MIRROR'       = @{ HQ = 0; SIZE = 0 }
    'POST_PROCESS' = @{ ENABLED = 0; GLARE = 0; QUALITY = 0; DOF = 0; FXAA = 0; RAYS_OF_GOD = 0; HEAT_SHIMMER = 0 }
  }
  # Only the per-user effect files; new_behaviour.ini also lives under an
  # extension folder and ENABLED=0 there switches off CSP custom AI.
  foreach ($f in ($gfxFiles | Where-Object { $_ -like '*\extension\*_fx.ini' })) { Set-IniValues $f @{ 'BASIC' = @{ ENABLED = 0 } } }

  # CSP custom-AI savers: no audio and no textures for AI cars (the world
  # renders pink). Training only; Drive-ACRL keeps them so runs look normal.
  if (-not $NoTrain) {
    Set-IniValues (Join-Path $ac 'extension\config\new_behaviour.ini') @{ 'CUSTOM_AI' = @{ DISABLE_AUDIO = 1; DISABLE_TEXTURES = 1 } }
  }

  # Apps off for the session.
  $py = @{}; foreach ($a in $offPythonApps) { $py[$a] = @{ ACTIVE = 0 } }
  Set-IniValues (Join-Path $docsCfg 'python.ini') $py
  $movedLua = @()
  foreach ($a in $offLuaApps) {
    if (Test-Path "$luaDir\$a") {
      if (!(Test-Path $luaOff)) { New-Item -ItemType Directory $luaOff | Out-Null }
      Move-Item "$luaDir\$a" "$luaOff\$a"; $movedLua += $a
    }
  }

  # Watcher: restore the user's files the moment AC closes.
  $restore = ($gfxFiles | ForEach-Object {
    "if (Test-Path '$_.acrl-user') { Move-Item -Force '$_.acrl-user' '$_' } elseif (Test-Path '$_.acrl-none') { Remove-Item -Force '$_' -EA 0; Remove-Item -Force '$_.acrl-none' }"
  }) -join '; '
  foreach ($a in $movedLua) { $restore += "; if (!(Test-Path '$luaDir\$a')) { Move-Item '$luaOff\$a' '$luaDir\$a' }" }
  $watch = "Start-Sleep 20; while (Get-Process acs -EA 0) { Start-Sleep 3 }; $restore"
  Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile', '-Command', $watch
  Write-Host "training preset on: 960x540 window, 30 fps, effects off, apps off ($(($offPythonApps + $movedLua) -join ', ')); restores when AC closes" -ForegroundColor Cyan
}

# A previous run that never restored (power loss, killed watcher): fix it now.
if (-not (Get-Process acs -ErrorAction SilentlyContinue)) { Restore-UserGraphics }

# --- install apps (idempotent) ----------------------------------------------
try { & (Join-Path $PSScriptRoot 'install.ps1') | Out-Host }
catch { Write-Warning "Install step failed: $($_.Exception.Message)" }

# --- python -----------------------------------------------------------------
$python = Join-Path $root '.venv\Scripts\python.exe'
if ($settings['PYTHON'] -and (Test-Path $settings['PYTHON'])) { $python = $settings['PYTHON'] }
if (!(Test-Path $python)) { $python = 'python' }
$env:PYTHONPATH = (Join-Path $root 'src') + ';' + $env:PYTHONPATH

if (-not $NoAC) {
  if (!(Test-Path (Join-Path $ac 'acs.exe'))) { throw "acs.exe not found in $ac" }
  if (Get-Process acs -ErrorAction SilentlyContinue) {
    throw "Assetto Corsa is already running. Close it, or re-run with -NoAC to attach to that session."
  }
  if (-not (Get-Process steam -ErrorAction SilentlyContinue)) {
    Write-Warning "Steam does not seem to be running; acs.exe needs it."
  }

  # Pit boxes bound the grid: player + AI <= pitboxes.
  $uiTrack = Join-Path $ac "content\tracks\$track\ui\$layout\ui_track.json"
  $pits = 40
  if (Test-Path $uiTrack) {
    $j = Get-Content $uiTrack -Raw | ConvertFrom-Json
    if ($j.pitboxes) { $pits = [int]$j.pitboxes }
  }
  if ($AiCars -gt $pits - 1) { Write-Warning "Only $pits pit boxes; using $($pits - 1) AI."; $AiCars = $pits - 1 }

  # Force a tyre compound: AI always use the car's default compound, so run a
  # training copy (<car>_acrl) whose default is TYRES. Original car untouched.
  $tyres = $settings['TYRES']
  if ($tyres) {
    & $python -I (Join-Path $root 'tools\acd\make_training_car.py') $ac $Car $tyres
    if ($LASTEXITCODE -ne 0) { throw "could not build training car with tyres '$tyres'" }
    $Car = "${Car}_acrl"
  }

  $skinDir = Join-Path $ac "content\cars\$Car\skins"
  if (!(Test-Path $skinDir)) { throw "Car '$Car' not found in $ac\content\cars" }
  $skins = @(Get-ChildItem $skinDir -Directory | Select-Object -ExpandProperty Name)
  if ($skins.Count -eq 0) { $skins = @('') }

  $sb = New-Object System.Text.StringBuilder
  function L($s) { [void]$sb.AppendLine($s) }
  L "[HEADER]`r`nVERSION=2`r`n"
  L "[RACE]`r`nTRACK=$track`r`nCONFIG_TRACK=$layout`r`nMODEL=$Car`r`nMODEL_CONFIG=`r`nCARS=$($AiCars + 1)`r`nAI_LEVEL=100`r`nFIXED_SETUP=0`r`nPENALTIES=0`r`nSKIN=$($skins[0])`r`nDRIFT_MODE=0`r`nJUMP_START_PENALTY=0`r`nRACE_LAPS=0`r`n"
  L "[SESSION_0]`r`nNAME=Track Day`r`nTYPE=1`r`nDURATION_MINUTES=1440`r`nSPAWN_SET=PIT`r`n"
  L "[CAR_0]`r`nMODEL=-`r`nSKIN=$($skins[0])`r`nSETUP=`r`nMODEL_CONFIG=`r`nBALLAST=0`r`nRESTRICTOR=0`r`nDRIVER_NAME=Player`r`nNATIONALITY=`r`nNATION_CODE=`r`n"
  for ($i = 1; $i -le $AiCars; $i++) {
    $skin = $skins[$i % $skins.Count]
    L ("[CAR_$i]`r`nMODEL=$Car`r`nSKIN=$skin`r`nSETUP=`r`nMODEL_CONFIG=`r`nAI_LEVEL=100`r`nAI_AGGRESSION=0`r`nDRIVER_NAME=ACRL {0:D2}`r`nNATIONALITY=`r`nNATION_CODE=`r`nBALLAST=0`r`nRESTRICTOR=0`r`n" -f $i)
  }
  L "[GHOST_CAR]`r`nRECORDING=0`r`nPLAYING=0`r`nSECONDS_ADVANTAGE=0`r`nLOAD=0`r`nFILE=`r`nENABLED=0`r`n"
  L "[REPLAY]`r`nFILENAME=`r`nACTIVE=0`r`n"
  L "[REMOTE]`r`nACTIVE=0`r`n"
  L "[RESTART]`r`nACTIVE=0`r`n"
  L "[BENCHMARK]`r`nACTIVE=0`r`n"
  L "[__PREVIEW_GENERATION]`r`nACTIVE=0`r`n"
  L "[OPTIONS]`r`nUSE_MPH=0`r`n"
  L "[LIGHTING]`r`nSUN_ANGLE=48`r`nTIME_MULT=0`r`nCLOUD_SPEED=0.200`r`n"
  L "[TEMPERATURE]`r`nAMBIENT=18`r`nROAD=24`r`n"
  L "[WEATHER]`r`nNAME=sol_01_clear`r`n"
  L "[WIND]`r`nSPEED_KMH_MIN=0`r`nSPEED_KMH_MAX=0`r`nDIRECTION_DEG=0`r`n"
  L "[GROOVE]`r`nVIRTUAL_LAPS=10`r`nMAX_LAPS=30`r`nSTARTING_LAPS=0`r`n"
  L "[DYNAMIC_TRACK]`r`nSESSION_START=100`r`nSESSION_TRANSFER=100`r`nRANDOMNESS=0`r`nLAP_GAIN=1`r`n"
  L "[LAP_INVALIDATOR]`r`nALLOWED_TYRES_OUT=-1`r`n"

  $raceIni = Join-Path $docsCfg 'race.ini'
  if ((Test-Path $raceIni) -and !(Test-Path "$raceIni.acrl-backup")) {
    Copy-Item $raceIni "$raceIni.acrl-backup"
    Write-Host "backed up race.ini -> race.ini.acrl-backup"
  }
  [IO.File]::WriteAllText($raceIni, $sb.ToString(), (New-Object System.Text.UTF8Encoding($false)))
  Write-Host "wrote $raceIni : $track/$layout, you + $AiCars AI x $Car (Track Day)" -ForegroundColor Cyan

  if ($settings['LOW_GRAPHICS'] -ne '0') { Use-TrainingGraphics }

  Start-Process -FilePath (Join-Path $ac 'acs.exe') -WorkingDirectory $ac
  Write-Host "Started Assetto Corsa. Loading $($AiCars + 1) cars takes a while..."
}

if ($NoTrain -or $settings['RUN_TRAINER'] -eq '0') { Write-Host "Skipping Python trainer."; exit 0 }

# Car 0 is the player; car 1 is the first AI. Wait until CSP publishes it.
Write-Host "Waiting for CSP Custom AI to publish car 1..."
$probeOk = $false
for ($i = 0; $i -lt 150; $i++) {
  $probeOut = & $python -m acrl probe --cars 1 --config $Config 2>&1
  if ($LASTEXITCODE -eq 0) { $probeOk = $true; $probeOut | Out-Host; break }
  if ($i % 15 -eq 0) { Write-Host "  still waiting... ($i/150)" }
  Start-Sleep -Seconds 2
}
if (-not $probeOk) {
  $probeOut | Select-Object -Last 20 | Out-Host
  throw "CSP never published AI car state. Check the AC log (Documents\Assetto Corsa\logs\log.txt)."
}

$trainArgs = @('-m', 'acrl', 'train', '--config', $Config)
if ($settings['TRAIN_ARGS']) { $trainArgs += $settings['TRAIN_ARGS'] -split '\s+' | Where-Object { $_ } }
Write-Host "Command: $python $($trainArgs -join ' ')"
& $python @trainArgs
exit $LASTEXITCODE
