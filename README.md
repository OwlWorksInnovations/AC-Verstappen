# acrl - GT Sophy-style driver for Assetto Corsa

This repo builds a **reinforcement-learning driver** for Assetto Corsa's Akina
downhill in an AE86. The agent talks to the simulator through Custom Shaders
Patch's Custom AI shared memory - no vJoy, no input injection, no game patches.

The core idea is to run **many independent AE86 agents in one AC session** (39
is the downhill pit-box limit), with car-car collisions and slipstream disabled,
and train a single shared policy from the pooled experience.

## What is here

| Path | Purpose |
|---|---|
| `tools/lua/AiLoop/` | Lua app that teleports each AI car back to the start when it finishes or crashes |
| `src/acrl/protocol.py` | ctypes structs for CSP's `AcTools.CSP.NewBehaviour.CustomAI.*` MMFs |
| `src/acrl/bridge.py` | Windows shared-memory bridge (create controls, read state, write SimState) |
| `src/acrl/mock.py` | Toy bicycle-model simulator with the same MMF interface, for tests |
| `src/acrl/spline.py` | Track centreline from an AiLoop spline dump; lateral/heading/curvature queries |
| `src/acrl/obs.py` | Ego-only observation vector (no other cars) |
| `src/acrl/reward.py` | Progress + smoothness reward, crash/off-track/finish terminals |
| `src/acrl/env.py` | Vectorised N-car environment with async reset detection |
| `src/acrl/models.py` | Tanh-Gaussian actor + twin quantile critics |
| `src/acrl/sac.py` | QR-SAC agent and replay buffer |
| `src/acrl/bc.py` | Behaviour cloning from `ai_recorder` CSVs |
| `src/acrl/trainer.py` | Live training loop, metrics, checkpoints |
| `src/acrl/cli.py` | `probe`, `mock`, `drive`, `train`, `bc`, `record-info` |
| `configs/akina_downhill.toml` | Default run config |

## Prerequisites

- **Assetto Corsa** with **Custom Shaders Patch** >= 0.1.78 (0.3.2+ recommended).
- The track `pk_akina` / layout `akina_downhill`.
- Windows. The MMF bridge uses the Win32 pagefile API; the mock runs anywhere
  Python + NumPy run, but the real bridge is Windows-only.
- Python 3.10+.

## One-time AC / CSP setup

Do these with Assetto Corsa **closed** (AC rewrites some cfg files on exit).

1. **Custom AI enabled** - in
   `assettocorsa/extension/config/new_behaviour.ini`:

   ```ini
   [CUSTOM_AI]
   ENABLED=1
   ```

2. **No slipstream** - in `Documents/Assetto Corsa/cfg/assists.ini`:

   ```ini
   SLIPSTREAM=0
   ```

   If you use Content Manager, also set its Slipstream slider to `0x`.

3. **Track permissions** - in
   `content/tracks/pk_akina/<layout>/data/surfaces.ini` add (once):

   ```ini
   [_EXTRA_PERMISSIONS]
   ALLOW_CUSTOM_AI_MANIPULATION=1
   ```

   and on `SURFACE_0` set:

   ```ini
   WAV_PITCH=extended-0
   ```

4. **Tyre wear off** for long training runs: `TYRE_WEAR=0` in `assists.ini`.
   Wear is non-stationary and `physics.resetCarState` does not reset tyres.

5. **Install the AiLoop app** - copy `tools/lua/AiLoop/` to
   `assettocorsa/apps/lua/AiLoop/` and enable it in the in-game Lua apps list.
   It writes `spline/akina_downhill.csv` on first session start; copy that file
   into this repo's `spline/` directory (or point `spline.dump_path` at it).

## Daily use: start, pause, resume

| Action | How |
|---|---|
| Start or resume | Double-click `Start-ACRL-Akina.cmd`. It launches AC (you + 39 AI on Street tyres, low graphics, unneeded apps off) and the trainer **resumes from `runs/sac/latest.pt`** if it exists. |
| Pause / stop | Double-click `Stop-ACRL.cmd`. The trainer saves networks, optimizer state and the replay buffer, then AC is closed and your graphics/apps are restored. |
| Watch a run | Stop training, then double-click `Drive-ACRL.cmd`. One AI car drives the latest model from the start line, over and over, and each finish time or crash point is printed. Nothing is learned. Options: `-Cars 5`, `-Checkpoint runs/sac/final.pt`. |
| Start over | `python -m acrl train --fresh` (or move `runs/sac` aside). |

Safety nets: full state is also saved every `train.save_every` steps (~7 min), on
Ctrl+C, and automatically if AC closes or crashes (no new physics data for 30 s).
Pausing AC with Esc for more than 30 s also counts, so use Stop instead.
`buffer.npz` grows to ~360 MB when the 1M-transition buffer is full.

## Python setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

PyTorch is required for `bc`, `train` and `drive --checkpoint`. The protocol,
mock and probe commands only need NumPy.

## Verify the stack (no AC required)

```powershell
python -m pytest
python -m acrl mock --cars 8 --steps 20000
```

The mock runs a toy bicycle model over a synthetic spline and exercises the same
env/reward/buffer/SAC code path as the live session.

## Live session workflow

Start AC in a **Practice / Track day** session on `pk_akina/akina_downhill` with
as many AE86s as you want to train (up to 39). Enable the **AI Loop** app.
Collisions/slipstream should already be off via config; the bridge also sets
`SimState.v1.disable_collisions = true`.

```powershell
# 1. Confirm the MMFs are alive.
python -m acrl probe --cars 4 --config configs/akina_downhill.toml

# 2. (Optional) Behaviour-clone from ai_recorder CSV laps.
python -m acrl bc --recordings "C:\Users\<you>\Documents\Assetto Corsa\ai_laps\*.csv" `
                  --config configs/akina_downhill.toml

# 3. Fine-tune with QR-SAC.
python -m acrl train --bc runs/bc/bc.pt --config configs/akina_downhill.toml

# 4. Watch it drive.
python -m acrl drive --checkpoint runs/sac/final.pt --cars 1 --config configs/akina_downhill.toml
```

## How resets work

`AiLoop` owns resets. When a car finishes or crashes it brakes to a stop and
teleports back to the start line; the Python env detects the resulting
`spline_position` jump, emits a terminal transition, marks the car `WAITING`,
and resumes it when the spline normalises. **Do not** also send
`teleport_to`/`teleport_pos` from Python while AiLoop is active.

## Observation / action

Action (3 floats, per car, per control tick):

| name | range | notes |
|---|---:|---|
| `steer` | [-1, 1] | normalised steering input |
| `throttle` | [0, 1] | |
| `brake` | [0, 1] | |

Observation is **ego-only** - no other-car state. See `src/acrl/obs.py` for the
exact 43-dim layout. It includes speed, local velocity, yaw rate, accelerations,
normalised steer angle, gear/rpm, spline progress, lateral offset, heading error,
track width, distance to finish, lookahead curvature at 0/5/15/30/60 m, four
wheel slip/load channels, and the previous action.

`steer` in the observation is the wheel angle divided by
`env.steer_lock_deg` (default 450). Calibrate this against the AE86 by logging
`ac.getCar(0).steer` at full lock.

## Reward

The reward is progress along the centreline in metres (clipped), minus quadratic
lateral/heading penalties, steer-rate/action-change smoothness penalties, and
off-track/reverse/crash/finish terms. It is divided by `reward.scale` (default
1.0, i.e. metres). See `src/acrl/reward.py`.

## Known limitations / risks

- **No live verification in this environment.** The code is unit-tested against
  the mock and the struct layouts are asserted against the CSP spec, but I have
  not driven a real AC session from here. Treat the first `probe` as the real
  integration test.
- **`wheels_valid_surface` is not off-track.** Grass is a valid surface. Off-
  track is computed geometrically from the spline width.
- **AI cars have 120% grip by default.** Call
  `physics.setExtraAIGrip(carIndex, 1.0)` from a Lua app (or the CSP config) for
  realistic grip before trusting lap times.
- **Tyre wear/fuel are non-stationary.** Disable wear; decide whether to refuel
  on reset or treat fuel as part of the episode.
- **BC observation is partial.** `ai_recorder` does not log wheel slip/load, so
  those observation slots are zero during BC. SAC fine-tuning sees the real
  signals.
- **The `.ai` fast lane is not parsed here.** The env uses an AiLoop spline
  CSV dump (`spline_pos,x,y,z,left,right`). If you want to avoid the dump step,
  add a `fast_lane.ai` reader - the file format is not stable enough for me to
  guess confidently from bytes alone.
- **Steer normalisation.** `cai_car_data.steer` is degrees of steering wheel,
  not the -1..1 input. Set `env.steer_lock_deg` to your car's lock.

## Development

```powershell
python -m pytest -q
python -m acrl mock --cars 4 --steps 2000 --print-every 500
```

## License

No license file is included yet. Add one before publishing.

## 80 cars per session (extra pit boxes)

Akina ships with 40 pit boxes, which caps a session at 39 AI. CSP's custom AI
has no 40-car limit, so the training setup adds 40 more pits:

1. `tools/track/make_extra_pits.py <track>/pits_down.kn5 <track>/pits_acrl_extra.kn5 <track>/akina_downhill/ai/fast_lane.ai`
   clones the pits file, renames `AC_PIT_0..39` to `AC_PIT_40..79` and places them along the road.
2. `models_akina_downhill.ini` gets a `[MODEL_11] FILE=pits_acrl_extra.kn5` entry and
   `ui/akina_downhill/ui_track.json` gets `"pitboxes": "80"` (originals backed up as `*.acrl-backup`).

Measured: 79 AI at 59.5 steps/s, CPU ~95%, learner ~22 updates/s with `updates_per_step = 0.4`.
A Steam "verify game files" undoes step 2; re-apply it if the launcher warns about pit boxes.
