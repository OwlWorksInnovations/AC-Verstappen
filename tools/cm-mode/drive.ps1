param(
  [int]$Cars = 1,                               # how many AI cars drive the policy
  [string]$Checkpoint = '',                     # default: runs/sac/best.pt, else latest.pt
  [string]$Config = 'configs/akina_downhill.toml',
  [switch]$NoAC                                  # AC is already open in a session
)

# Watch the trained policy do proper runs: every attempt starts on the start
# line at rest, and each finish/crash is printed with its time. Nothing is
# learned or saved. Uses the same launcher as training (Street tyres, low
# graphics, apps off, everything restored when AC closes).

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root

$training = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -match '-m\s+acrl\s+train' }
if ($training) { throw "Training is running. Double-click Stop-ACRL.cmd first, then run Drive-ACRL.cmd." }
if (-not $Checkpoint) {
  $Checkpoint = if (Test-Path 'runs/sac/best.pt') { 'runs/sac/best.pt' } else { 'runs/sac/latest.pt' }
}
if (!(Test-Path $Checkpoint)) { throw "No model at $Checkpoint yet. Train first." }

$python = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path $python)) { $python = 'python' }
$env:PYTHONPATH = (Join-Path $root 'src') + ';' + $env:PYTHONPATH

if (-not $NoAC) {
  & (Join-Path $PSScriptRoot 'start-training.ps1') -NoTrain -AiCars $Cars -Config $Config
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Waiting for the session..."
for ($i = 0; $i -lt 150; $i++) {
  & $python -m acrl probe --cars 1 --config $Config *> $null
  if ($LASTEXITCODE -eq 0) { break }
  Start-Sleep -Seconds 2
}

$carList = 1..$Cars
Write-Host "Driving $Cars car(s) with $Checkpoint. In AC, switch the camera to car 1 (ACRL 01) to watch." -ForegroundColor Cyan
& $python -m acrl drive --config $Config --checkpoint $Checkpoint --cars-list @carList
