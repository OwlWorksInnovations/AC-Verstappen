# Architecture

## Goal

Train a single policy that can drive an AE86 down Akina downhill in Assetto
Corsa, GT Sophy style: maximise pace, stay on track, don't be twitchy, recover
from mistakes. The same policy controls every car; the cars run in parallel in
one AC session to generate experience.

## Data flow

```
                    ┌──────────────────────────────────────────────┐
                    │ Assetto Corsa + CSP (one process, one track) │
                    │                                              │
ai_recorder.lua ──► │  car 0..N-1 physics @ 333 Hz                 │
                    │    ▲            │                            │
acrl.env ────────► │    │ teleport   ▼                            │
                    │    │    AcTools.CSP.NewBehaviour.CustomAI.*  │
                    └────┼────────────┼────────────────────────────┘
                         │            │ named shared memory
                         │            ▼
                    ┌────┴────────────────────────────┐
                    │ acrl.bridge.ACBridge             │
                    │  write CarControls<i>.v0         │
                    │  read  Car<i>.v0                 │
                    │  write SimState.v1               │
                    └────┬────────────────────────────┘
                         │ CaiCarData / controls
                         ▼
                    ┌─────────────────────────────────┐
                    │ acrl.env.AcVecEnv                │
                    │  obs extraction (ego-only)       │
                    │  reward                          │
                    │  async episode boundary detect   │
                    └────┬────────────────────────────┘
                         │ (obs, action, reward, next_obs, mask)
                         ▼
                    ┌─────────────────────────────────┐
                    │ acrl.sac / acrl.trainer          │
                    │  replay buffer                   │
                    │  QR-SAC updates                  │
                    │  checkpoints + metrics           │
                    └─────────────────────────────────┘
```

## Why this shape

- **One process, many cars.** 39 cars = 39x transition throughput for the same
  wall clock. All cars share a policy; the replay buffer pools them.
- **MMF, not input injection.** CSP's Custom AI writes controls straight into the
  physics input struct. It is sample-accurate at 333 Hz, per-car, and does not
  fight the Windows input stack.
- **Lua resets, Python learns.** The reset decision needs track knowledge and
  has to run inside the game; it was replaced by Python-side teleports. Python detects the
  resulting spline jump and treats it as a terminal.
- **Ego-only observation.** Car-car collisions and slipstream are disabled, so
  other cars are not part of the task. Keeping them out of the observation makes
  the policy smaller and the problem stationary.
- **QR-SAC, not PPO.** The sim is real-time and expensive; off-policy replay is
  worth a lot. Quantile critics handle the crash-heavy return distribution
  better than a single mean critic.

## Module responsibilities

- `protocol.py` owns the byte layout. If a struct is wrong, everything is wrong,
  so sizes and critical offsets are asserted at import time.
- `bridge.py` owns OS resources (file mappings, views). It never decides what a
  "good" action is.
- `spline.py` owns geometry. The env asks it for lateral error, heading error
  and lookahead curvature; it does not know about rewards or policies.
- `obs.py` is a pure function from `(car state, spline, prev action)` to a
  normalised float32 vector. Keep it deterministic and cheap.
- `reward.py` is a pure function. Tune it by editing numbers, not control flow.
- `env.py` is the only place that knows about episode boundaries. It masks out
  WAITING cars so the trainer never learns "brake forever at the start line".
- `trainer.py` owns the outer loop and run artifacts. It should not know about
  ctypes or MMF names.

## Observation contract

`obs.OBS_DIM` is currently 43. The layout is stable within a run and is saved
implicitly by checkpoints (checkpoints store `obs_dim`). Changing the layout
invalidates old checkpoints and BC datasets.

Wheel slip/load slots are present in the live observation but absent from
`ai_recorder` CSVs. `obs_from_recording` fills them with zeros. That is an
acceptable BC bootstrap, not a substitute for real RL data.

## Reset contract

Python owns resets (the AiLoop Lua app was dropped: it never ran on this CSP
build). When a car crashes, finishes or gets stuck the env emits a terminal,
marks it WAITING (full brake, no transitions stored) and writes a teleport
(`teleport_to=2`, `teleport_pos`, `teleport_dir`, held 3 ticks) to a random
point between the start and 90% of the track. After 0.6 s settled near the
target it starts a new episode; if the car is not there after 3 s the teleport
is resent. Initial teleports are staggered 2 cars per tick.

The random point is not uniform by default: 65% of resets start 1x-2x
`focus_runup_m` before a 100 m stretch whose crashes-per-pass is above the
track median, so experience is spent where the policy is failing. Pass/fail
counts are decayed once per completed episode, which lets a fixed corner drop
out of the focus set by itself, and a uniform floor keeps the rest of the track
(and the `best.pt`/fade statistics) representative. A short warm-up (about 20
passes per 100 m bin) keeps the first few crashes of a session from steering the
curriculum. A failure within `focus_min_dist_m` of the teleport pad is not
credited to the corner: that is a reset artefact, not a corner the policy cannot
take.

The trainer also measures finish rate on uniform resets for `best.pt` and, if
explicitly re-enabled, the centre-line fade. The fade is off by default in
`configs/akina_downhill.toml`: both automatic triggers fired at finish-rate
peaks and the following ramps coincided with long collapses (README §6).

## What to verify on the first real run

1. `python -m acrl probe --cars 4` shows advancing `packet_id` and plausible
   `spline_position`/speed.
2. `steer_lock_deg` matches the AE86: log full-lock wheel angle in-game, set
   the config, confirm the obs steer channel hits ~±1.
3. Crashing a car produces a WAITING->RUNNING cycle (teleport) in the trainer
   log, not a stuck brake. (Verified.)
4. `SimState.v1.disable_collisions` actually prevents car-car contact (CSP
   version / surface permissions / session type can all block it).
5. `physics.setExtraAIGrip(carIndex, 1.0)` is applied if you want realistic
   grip; otherwise the AI has 120% grip and your policy will learn the wrong
   limit.
