# Lua apps

Two CSP Lua apps for running many AE86 agents on Akina in a single Assetto Corsa
instance.

| Folder | What it is |
|---|---|
| `AiLoop/` | Per-car start/finish loop controller. Teleports **every** car back to the start line when it finishes, gets stuck, or leaves the track. Headless, runs for the whole session. |
| `DynamicReturn/` | Unmodified upstream CSP app by x4fab (v0.8.1). Loops only the **player** car between two spline points. Kept as the reference implementation and for recording human reference laps. |

## Install

Copy a folder into the game's app directory:

```powershell
Copy-Item -Recurse -Force .\tools\lua\AiLoop `
  "C:\Program Files (x86)\Steam\steamapps\common\assettocorsa\apps\lua\AiLoop"
```

Then restart Assetto Corsa. CSP picks the app up from `apps/lua/<name>/`.

## AiLoop

`LAZY = NONE`, so it loads with the game and keeps running with its window
closed. Nothing needs to be clicked during an automated run.

### Modes

- `reset` (default) — deterministic RL episode start:
  `physics.resetCarState()` (repairs damage, refuels), then
  `physics.setAICarPosition()` + zero velocity + gear 1, then the car is pinned
  at zero velocity for `holdSeconds` so it does not roll while the suspension
  settles.
- `loop` — seamless, iRacing-style quick reset: captures the car state at the
  start line with `ac.saveCarStateAsync()` and restores it with
  `ac.loadCarState()`, keeping speed, gear, engine and damage.

### Configuring the start and finish lines

Drive to the top of the downhill, open the app, press **Set start at my car**.
Drive to the bottom, press **Set finish at my car**. Both are saved per track.

Defaults are `startPoint = 0.002`, `finishPoint = 0.995` along `fast_lane.ai`,
which is correct for a point-to-point spline but worth checking on the map.

**Send all to start** queues every car, two per frame, so the physics step does
not take 39 teleports at once.

### Files

Config (per track, persisted):

```
Documents/Assetto Corsa/cfg/extension/state/lua/ac_apps/AiLoop/<track id>.ini
```

Reset counters for the external harness to poll:

```
Documents/Assetto Corsa/cfg/extension/state/lua/ac_apps/AiLoop/<track id>.state.csv
# car,resets,sim_time,reason
```

`reason` is one of `finish`, `finish-loop`, `finish-fallback`, `wrap`, `stuck`,
`offtrack`, `manual`.

### Tuning keys

| Key | Default | Notes |
|---|---|---|
| `startPoint` | `0.002` | Spline position of the start line, 0..1. |
| `finishPoint` | `0.995` | Spline position of the finish line. |
| `mode` | `reset` | `reset` or `loop`. |
| `holdSeconds` | `0.20` | Velocity pin after a teleport. |
| `resetDamage` | `1` | Repair damage and refuel on reset. |
| `offTrackReset` | `0` | Off for RL: the harness should own episode boundaries. |
| `stuckSpeedKmh` | `3.0` | Below this counts as stuck. |
| `stuckSeconds` | `8.0` | Stuck for this long triggers a reset. |
| `writeStateFile` | `1` | Write the reset counter CSV. |

## What still needs checking in game

1. `ac.loadCarState(data, nil, 0, 5, carIndex)` returns `false` when the mode
   does not allow it. `loop` mode falls back to `reset` automatically, but the
   return value should be confirmed with the session's AI cars (199 with the
   200-pit setup) in Practice.
2. `physics.setAICarPosition()` must also move the AI's internal spline
   progress. If a car drives backwards after a teleport, AC kept its old spline
   index and `physics.setAISpline(carIndex, nil)` needs to be called too.
3. AI cars get **120% grip** by default (`physics.setExtraAIGrip`). For training
   against realistic physics, set it to `1.0` per car.
4. `assists.ini` should have `TYRE_WEAR=0` for long runs, otherwise tyres
   degrade across episodes and the environment stops being stationary.
