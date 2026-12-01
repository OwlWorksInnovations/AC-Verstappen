# ACRL: a GT Sophy-style driver for Assetto Corsa

A reinforcement-learning driver for Assetto Corsa: **pk_akina / akina_downhill in an AE86**.
One AC session can run **up to 199 AI cars** (200 pit boxes, car-to-car collisions
off) and all of them train one shared QR-SAC policy. The shipped config asks for
199; lower `session.cars` / `AI_CARS` if your track still has fewer pits -- the
launcher clamps to the pit boxes it finds. The trained model can then drive **the player car in a
normal practice session** through a mod (`acrl_driver`) injected by our own mod loader.

| Part | What it does | Uses CSP Custom AI? |
|---|---|---|
| Trainer (`src/acrl`, `Start-ACRL-Akina.cmd`) | Trains one shared policy on Akina with 199 AI cars, saves and resumes | **Yes** (shared memory for state, controls, teleports, collisions off) |
| Watch runs (`Drive-ACRL.cmd`) | Python drives AI cars from the start line with the best model | Yes |
| In-game driver (`assettocorsa_mod_loader/mods/acrl_driver`) | The model drives **your** car in a solo practice, no Python | **No** (reads the car from game memory, patches no game code) |

Tested setup: Windows 11, AC 1.16.4 (`acs.exe` build stamp `5A55E7A8`), CSP 0.3.2-preview2,
Python 3.12, AMD Ryzen 5 5500 (12 threads), 16 GB RAM. Training is CPU only.

---

## 1. Repository map

| Path | Purpose |
|---|---|
| `Setup-Akina-200-Pits.cmd` | One-time setup: asks for track/car/tyres/car count, patches the track and configs; see section 8 |
| `Start-ACRL-Akina.cmd` / `Stop-ACRL.cmd` / `Drive-ACRL.cmd` | Daily use: start/resume, stop (saves), watch runs |
| `Start-ACRL-Akina-CUDA.cmd`, `configs/akina_downhill_cuda.toml` | CUDA branch only: RTX 3050 laptop run, separate `runs/sac-cuda/` (see `docs/CUDA.md`) |
| `configs/akina_downhill.toml` | The run config: cars, env, reward, SAC, training |
| `docs/REWARDS.md` | Reward keys, worked examples, and the `python -m acrl reward` preview |
| `src/acrl/protocol.py` | ctypes layouts of CSP's `AcTools.CSP.NewBehaviour.CustomAI.*` shared memory |
| `src/acrl/bridge.py` | Shared-memory bridge: controls, state, SimState (collisions off, time scale), heartbeat |
| `src/acrl/spline.py` | Track centre line read straight from `ai/fast_lane.ai` (widths, curvature, lateral/heading) |
| `src/acrl/obs.py` | 43-feature ego-only observation |
| `src/acrl/reward.py` | Progress reward and penalties (see section 6) |
| `src/acrl/env.py` | Vectorised N-car env: teleport resets, crash/off-track/stuck rules, steering rate limit, crash map |
| `src/acrl/models.py`, `sac.py` | Tanh-Gaussian actor, twin quantile critics, QR-SAC, replay buffer |
| `src/acrl/trainer.py` | Async learner thread, save/resume, backups, best model, centre-line fade |
| `src/acrl/cli.py` | `python -m acrl probe / train / drive / mock / bench / reward / bc` |
| `tools/cm-mode/` | Launcher (`start-training.ps1`), stop, drive, installer, Content Manager mode |
| `tools/acd/` | Unpacks `data.acd`; builds the training car copy `<car>_acrl` with the chosen tyre compound |
| `tools/track/setup_akina_pits.py`, `make_extra_pits.py` | Interactive track/car/tyres/car-count setup; patches any track to enough pit boxes |
| `tools/export_actor.py`, `tools/verify_cmod_obs.py` | Export the model for the in-game driver; check its C++ port against Python |
| `assettocorsa_mod_loader/` | C++ mod loader (injector + loader DLL + SDK) and the `acrl_driver` mod. Source only |
| `docs/ARCHITECTURE.md` | Design notes |
| `docs/mod-loader-requirements.md` | Everything the trainer needs from the game (for a future CSP-free backend) |
| `runs/sac/` (not in git) | `latest.pt`, `buffer.npz`, `best.pt`, `checkpoints/`, `metrics.csv`, `crashes.csv` |

---

## 2. One-time setup on a new PC

Do all of this with **Assetto Corsa closed**.

1. **Python**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   pip install -e .
   python -m pytest -q          # 15 tests, no AC needed
   ```
2. **CSP Custom AI** on: `assettocorsa/extension/config/new_behaviour.ini` → `[CUSTOM_AI] ENABLED=1`.
3. **Track permissions** in `content/tracks/pk_akina/akina_downhill/data/surfaces.ini`:
   ```ini
   [_EXTRA_PERMISSIONS]
   ALLOW_CUSTOM_AI_MANIPULATION=1
   ```
   and on `[SURFACE_0]`: `WAV_PITCH=extended-0`.
4. **Assists** (`Documents/Assetto Corsa/cfg/assists.ini`): `SLIPSTREAM=0`, `DAMAGE=0`, `TYRE_WEAR=0` recommended.
5. **Track and cars**: run `python tools\track\setup_akina_pits.py` (or double-click
   `Setup-Akina-200-Pits.cmd`) and answer track, layout, car, tyres and AI count.
   It patches the pit boxes and updates the configs (section 8). The default is
   Akina downhill / `ks_toyota_ae86` / Street / 199 AI (200 pit boxes).
6. **Launcher install** (optional, adds the CM mode and a desktop shortcut): `powershell -File tools\cm-mode\install.ps1`.
7. **Settings**: `tools/cm-mode/acrl-akina/settings.ini` (`TRACK=pk_akina`,
   `LAYOUT=akina_downhill`, `CAR_ID=ks_toyota_ae86`, `AI_CARS=199`, `TYRES=Street`,
   `LOW_GRAPHICS=1`, `TIME_SCALE=1.0`). The setup script writes these for you.

The training car `<car>_acrl` and the spline CSV `spline/<layout>.csv` are generated
automatically on the first start.

---

## 3. Daily use

| Action | How |
|---|---|
| **Start / resume training** | Double-click `Start-ACRL-Akina.cmd`. AC starts with you + up to 199 AI (clamped to the track's pit boxes); the trainer **resumes from `runs/sac/latest.pt`** if it exists. |
| **Pause / stop** | Double-click `Stop-ACRL.cmd`. The trainer saves networks, optimizers and the replay buffer, then AC closes and your graphics/apps come back. |
| **Watch runs** | Stop training, then `Drive-ACRL.cmd` (uses `runs/sac/best.pt`). Prints each finish time or crash point. `-Cars 5`, `-Checkpoint <file>`. |
| **In-game driver** | Section 9. |
| **Start over** | `python -m acrl train --fresh` (or move `runs/sac` aside). |

What the launcher does: writes `race.ini` (Track Day, you + N AI), rebuilds the training car,
switches to a low-graphics preset and turns unneeded apps off (CSP AI audio/textures too, so the
world renders **pink** during training), probes the shared memory, then runs `python -m acrl train`.
Everything it changed is restored by a hidden watcher when `acs.exe` exits.

Training runs until you stop it (`train.total_steps = 0`).

### Saving, backups and the best model

- `latest.pt` + `buffer.npz`: full state, every 25k steps, on Stop, Ctrl+C, or when AC stops
  updating for 30 s (crash/close). Pausing AC with Esc for 30 s also stops training; use Stop.
- `checkpoints/step_*.pt`: a copy of the model every 100k steps, for rolling back.
- `best.pt`: saved whenever the finish rate (mean of 5 reports) beats the previous best.
- Roll back: stop training, move `latest.pt` and `buffer.npz` aside, copy the backup to
  `latest.pt`, start. Start with an empty buffer after any reward change. The same applies when
  restoring `best.pt` after a collapse: a buffer full of collapsed transitions dragged the 43%
  policy back to ~1% within ~10k steps. Rename `buffer.npz` instead of deleting it.

### Reading progress

`runs/sac/metrics.csv` (one row per 2000 steps). Useful columns: `finished` / `crashed`
(of the last ~512 runs), `ep_return_mean`, `critic_loss`, `q_mean`, `alpha`, `fps` (steps/s),
`centre_line_scale`. `runs/sac/crashes.csv` lists crash spots per 100 m with cumulative
**`crashes`** / **`passes`** (how many runs drove through) and **`rate_pct`**, the *current* failures
per pass — the decayed number the focus sampler acts on. A corner is fixed when `rate_pct` falls
even though the curriculum keeps sending cars at it. `runs/sac/focus.csv` (one row per report)
separates the finish rate on focused vs uniform resets; **`fin_uniform` is the number to compare
over time**, because the overall `finished` count is biased towards hard corners by design.

Healthy: `q_mean` about 8–17 and flat, `critic_loss` about 0.5–2. A steady climb of `q_mean`
past ~20 with rising critic loss and cars coasting at ~15 km/h is the collapse seen earlier
(section 10).

---

## 4. How training works

- **Resets**: Python owns them. A crashed/finished car brakes, is teleported (`teleport_to=2`) to a
  random point between the start and 90% of the track, and starts a new run after settling.
  Initial teleports are staggered 2 cars per tick.
- **Crash-focused resets**: by default 65% of resets start 200–400 m before a stretch that is
  currently crashing (crash rate per pass, not raw count), the other 35% stay uniform. The rate
  stats decay once per finished run, so a fixed corner stops being prioritised on its own and the
  next worst one takes over — that is what stops the "good here, bad there" ping-pong. No single
  100 m spot takes more than 15% of focused resets (`focus_*` in `[env]`). After a (re)start it
  waits until each 100 m stretch has ~20 passes of evidence before focusing, so the first few
  crashes cannot steer it. Focused runs are deliberately harder, so `best.pt` and the fade trigger
  use the uniform resets only.
- **Control**: 60 Hz of simulation time, actions = steer -1..1, throttle 0..1, brake 0..1,
  auto-shift. Steering is **rate-limited** to 6.0 per second (lock to lock ~0.33 s). The replay
  buffer stores the policy's **raw** action; the limit is part of the environment.
- **Learner**: async thread, 4 torch threads, batch 512, capped at `train.updates_per_step = 0.4`
  per env step (~24 updates/s at 60 Hz, independent of car count). Uncapped it diverged.
- **Entropy floor**: `sac.alpha_min = 0.01` stops alpha collapsing.

### Episode end rules (`env.py`)

| Rule | Condition |
|---|---|
| Off track | fewer than 2 wheels on `IS_VALID_TRACK` surfaces (gutters count as track, grass doesn't), or centre beyond AI-line width + 0.8 m, for > 0.25 s |
| Collision | contact deeper than 0.10 m, or contact that costs > 4 m/s within 0.3 s (scrapes on gutter lips don't count) |
| Stuck / crawling | under 3 m/s (~11 km/h) for 4 s; gets the crash penalty |
| Finish | reaches 99.5% of the track |

---

## 5. Observation (43 features, `obs.py`)

Speed, local velocity (x, y, z), yaw rate, lateral/longitudinal g, steering (wheel degrees / 450),
throttle, brake, gear, rpm; spline position, lateral offset, heading error, left/right width,
distance to finish; curvature at 0/5/15/30/60 m ahead; per wheel: slip angle, slip ratio, load,
normalised slip (`nd_slip`, 1.0 = peak grip); valid-surface wheel mask; previous applied action.
Ego only: the agent never sees other cars.

## 6. Reward (`reward.py`, values in the TOML)

The reward is **data, not code**: every weight is a key in `[reward]` in
`configs/akina_downhill.toml` (and `_cuda.toml`). `src/acrl/reward.py` only
implements the formula; no Python edit is needed to tune it.

Per step: `+ progress (metres along the AI line)`
`- lateral (0.02) - heading (0.5)` centre-line pull (kept at full strength; see below)
`- steer_rate (0.2) * |Δ applied steer| - action_change (0.02) * |Δ action|²`
`- steer_excess (0.5) * |requested - applied steer|` (stops "full lock + limiter" zig-zag)
`- understeer (0.02) * min(front nd_slip - 1.2, 2)` only while rear nd_slip < 1.0 (drifts are free)
`- off_track (3)` per step off, `- reverse (2)` per reversing step, `- crash (50)`, `+ finish (100)`.

See **`docs/REWARDS.md`** for the full key table, what to change for common
behaviour (timid, corner cutting, weaving, understeer, reversing) and safety
notes. Preview one step before starting a session:

```powershell
python -m acrl reward --config configs/akina_downhill.toml --ds 0.42 --speed 25 --lateral 1 --heading 0.1
```

After **any** reward change, start a new replay buffer (old transitions carry
the old reward): stop training, move `runs/sac/buffer.npz` aside, or run
`python -m acrl train --fresh`.

Centre-line fade (`train.fade_*`) is **disabled** (`fade_centre_line = false`). It auto-triggered at
two finish-rate peaks (3.4 M: 60% → 38%, 8.74 M: 43% → 6%) and each ramp coincided with a long
collapse; a full fade to 5% had already cut finishes from ~60% to ~15%. The policy keeps full
`lateral`/`heading` guidance — retry fading only deliberately, with a much higher trigger.

---

## 7. Performance notes (what was tried)

- CPU bound: AC ~1/3, learner the rest. Real time caps data at 60 env steps/s.
- More cars in one session multiply data at the same wall-clock speed (section 8).
- Car count does not increase the learner's work: `updates_per_step` caps
  gradient updates at a fraction of *environment* steps, so 199 cars still mean
  ~24 updates/s at 60 Hz. The extra cars cost CPU physics and replay-buffer
  bandwidth; the CUDA learner sees the same cadence at 79 or 199 cars.
- `time_scale` 1.3 runs the sim 1.31x but starves the learner; left at 1.0.
- GPU (RX 5700, DirectML) is slower than the CPU for these small networks; ROCm/ZLUDA don't support RDNA1 on Windows.
- Check a machine's learner headroom with `python -m acrl bench`; see `docs/CUDA.md`
  for the 200-car checks on the CUDA laptop.
- Lock-step stepping via the mod loader works but 200-car physics is CPU bound (~0.3x real time),
  and the loader can't disable collisions under CSP, so the trainer stays on CSP.

---

## 8. Track, car, tyres and car count (pit boxes)

One command asks for the setup and makes the track match it:

```powershell
python tools\track\setup_akina_pits.py
```

(or double-click `Setup-Akina-200-Pits.cmd`). Close AC first. It asks:

```
Track [pk_akina]:
Layout [akina_downhill]:   # lists akina_2way, akina_downhill, akina_uphill
Car [ks_toyota_ae86]:
Tyres [Street]:             # read from the car's tyres.ini
AI cars (player is extra) [199]:
```

Then it:

- patches that layout to a whole number of 40-pit copies -- 199 AI + you =
  200 cars needs 200 boxes; ask for 50 and it rounds up to 80;
- writes `pits_acrl_extra_<layout>.kn5`, `_2`, `_3`, ... and places
  `AC_PIT_40..` along the AI line every 10 m;
- updates `models_<layout>.ini` and `ui/<layout>/ui_track.json`;
- writes `TRACK`, `LAYOUT`, `CAR_ID`, `TYRES`, `AI_CARS` and `AC_PATH` to
  `tools/cm-mode/acrl-akina/settings.ini` (the launcher reads them);
- rewrites `session.cars` and the spline paths in both
  `configs/akina_downhill*.toml` files.

It is idempotent: rerunning with a smaller count removes the extra model entries
and files it no longer needs. Add `--dry-run` to see the plan without writing.
For scripts, pass `--yes` and the flags:

```powershell
python tools\track\setup_akina_pits.py --yes --track pk_akina --layout akina_downhill `
    --car ks_toyota_ae86 --tyres Street --cars 199
```

A Steam "verify game files" undoes the track patch; redo it if the launcher
warns about pit boxes. The stock Akina file has 40 pits, so 200 boxes is four
extra files of 40 (the older `pits_acrl_extra.kn5` layout-less names are
detected and cleaned up automatically).

For a single 40-pit clone the old manual recipe still works:
`python tools\track\make_extra_pits.py "$t\pits_down.kn5" "$t\pits_acrl_extra.kn5" "$t\akina_downhill\ai\fast_lane.ai"`,
then append one `[MODEL_n]` block and set `"pitboxes"` to the new total.

---

## 9. In-game driver (the model drives your car)

Details in `assettocorsa_mod_loader/mods/acrl_driver/README.md`. In short:

1. Build the loader and mods (VS 2022 Build Tools, x64 prompt):
   ```
   cd assettocorsa_mod_loader
   cmake -S . -B out -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
   cmake --build out
   ```
2. Export the model: `python tools\export_actor.py --out "<AC>\cmods\acrl_actor.bin"` (uses `runs/sac/best.pt`).
3. Copy `acrl_driver.dll` into `<AC>\cmods\`. Keep the empty file `<AC>\cmods\acrl_bridge.off`
   so the loader skips its own bridge hooks (they trigger CSP's integrity warning).
4. Run `cmod_injector.exe` (needed before **every** AC start), then start a solo practice on
   pk_akina/akina_downhill in the AE86 with automatic gearbox.
5. **F8** = AI driver on/off, **F9** = back to the start line (or write `on`/`off`/`reset` into
   `cmods\acrl_driver.cmd`). Off track or stuck → back to the start line automatically.

It reads the car straight from game memory and swaps one entry in the player controls object's
function table on the heap, so **no game code is patched and CSP shows no integrity warning**.
It is tied to `acs.exe` build `5A55E7A8` (offsets in `assettocorsa_mod_loader/re/FINDINGS.md`).
Don't replace the DLL while AC is running. Last test (model at 38% finish rate): two runs, off
track at 43.6% and 40.3%; `Drive-ACRL` reached ~50% with the same model, so its inputs may still
differ slightly (spline position is computed by the mod, steer/gear units unchecked).

---

## 10. Troubleshooting and lessons learned

| Symptom | Cause / fix |
|---|---|
| AC crashes while loading (`CarAvatar::CarAvatar` or `DriverModel::DriverModel` in the CSP log) for the training car only | Broken training-car state after driving it as the player. Fix: delete `content/cars/ks_toyota_ae86_acrl` (the launcher rebuilds it) and `Documents/Assetto Corsa/setups/ks_toyota_ae86_acrl`; if it persists, restore the track from `*.acrl-backup` and redo section 8. |
| Trainer never attaches, CSP config shows `[BASIC] ENABLED=0` in `new_behaviour.ini` | Fixed launcher bug (only `*_fx.ini` get the effects switch now). Restore `new_behaviour.ini` from `.acrl-user`. |
| Cars coast at ~15 km/h, `q_mean` climbs past 20, critic loss rises | Critic over-estimation. Causes found: storing the rate-limited action instead of the raw one (fixed), learner uncapped (fixed). Roll back to a backup. |
| 12 Hz steering zig-zag on straights | Policy asks for full lock and lets the limiter smooth it; `steer_excess` penalty added. Still being trained out. |
| Changed the reward but training behaves the same | The trainer resumed a buffer full of old-reward transitions. Stop, move `runs/sac/buffer.npz` aside (or use `python -m acrl train --fresh`), then start. Change both CPU/CUDA configs if you use both. |
| Corner cutting | Off-track uses CSP's per-wheel valid-surface mask (≥ 2 wheels). |
| Collisions with gutter lips end runs | Collision rule needs depth > 0.10 m or a real speed loss. |
| World is pink during training | Expected: CSP AI textures off to save CPU. Restored when AC closes. |

Always say whether training **resumed** (from N steps) or started over; never delete `runs/`.

## License

No license file yet. `third_party/` keeps its own licenses (ImGui MIT, MinHook BSD).
