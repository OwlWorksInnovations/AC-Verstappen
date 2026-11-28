param(
  [string]$RunDir = 'runs/sac',   # must match [train].run_dir in the config
  [switch]$KeepAC                  # stop training but leave Assetto Corsa open
)

# Pause training safely:
#   1. ask the trainer to stop (STOP file),
#   2. wait while it saves networks, optimizers and the replay buffer,
#   3. close Assetto Corsa (your graphics/apps are restored when it exits).
# Start-ACRL-Akina.cmd resumes from that save.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$run = Join-Path $root $RunDir

function Get-Trainer {
  Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match '-m\s+acrl\s+train' }
}

$trainer = @(Get-Trainer)
if ($trainer.Count -gt 0) {
  New-Item -ItemType Directory -Force $run | Out-Null
  New-Item -ItemType File -Force (Join-Path $run 'STOP') | Out-Null
  Write-Host "Asked the trainer to stop. Saving (the replay buffer can take a minute)..." -ForegroundColor Cyan
  $t0 = Get-Date
  while (@(Get-Trainer).Count -gt 0) {
    if (((Get-Date) - $t0).TotalSeconds -gt 300) {
      Write-Warning "Trainer still running after 5 minutes; leaving it alone. Check its window."
      exit 1
    }
    Start-Sleep -Seconds 2
  }
  Write-Host "Training state saved to $run" -ForegroundColor Green
} else {
  Write-Host "No trainer running."
}

if (-not $KeepAC) {
  $acs = Get-Process acs -ErrorAction SilentlyContinue
  if ($acs) {
    $acs | ForEach-Object { [void]$_.CloseMainWindow() }
    if (-not ($acs | Wait-Process -Timeout 15 -ErrorAction SilentlyContinue)) {
      Get-Process acs -ErrorAction SilentlyContinue | Stop-Process -Force
    }
    Write-Host "Closed Assetto Corsa. Your graphics settings and apps are restored in a few seconds."
  }
}
Write-Host "Paused. Double-click Start-ACRL-Akina.cmd to resume."
