# Editing the reward (no code changes)

The reward is **data**: every weight is a key in the `[reward]` block of

- `configs/akina_downhill.toml` (CPU run), and
- `configs/akina_downhill_cuda.toml` (CUDA run).

`src/acrl/reward.py` only implements the formula and holds the defaults. You do
not need to edit Python to tune the driver.

## Before you change anything

1. **Change one key at a time.** The trainer saves every transition with the
   reward it saw at the time, so changing several at once makes it impossible
   to tell which one helped.
2. **Change both configs** if you use both the CPU and CUDA launchers. They are
   separate runs with separate replay buffers.
3. **Start a fresh replay buffer after a reward change.** Old transitions carry
   the old reward. Stop training, then either
   ```powershell
   Move-Item runs\sac\buffer.npz runs\sac\buffer.before-reward.npz
   ```
   or start over with `python -m acrl train --fresh` (this also discards the
   model). Keeping `latest.pt` and dropping only `buffer.npz` is usually what
   you want: you keep the driving skill but collect new-reward data.
4. **Preview the new weights first** with the one-step calculator:
   ```powershell
   python -m acrl reward --config configs/akina_downhill.toml --ds 0.42 --speed 25 --lateral 1 --heading 0.1
   ```
   `--ds` is metres of progress in one 1/60 s step (25 m/s gives ~0.42 m).

## The per-step formula

```
v_tan_ratio = clamp(max(v_tangent, 0) / tangent_speed_ref, 0, tangent_speed_cap)
r =  progress * ds * (tangent_base + tangent_weight * v_tan_ratio)   (if ds > 0, else progress * ds)
   + sector_bonus * clamp((sector_speed_ms - sector_min_speed_ms) / (sector_target_speed_ms - sector_min_speed_ms), 0, 1)
   - time_penalty
   - straight_brake * straightness * brake
   - straight_coast * straightness * max(0, 1 - throttle - brake)
   - lateral * (lateral_m / lateral_scale)^2
   - heading * (heading_rad / heading_scale)^2
   - steer_rate * |steer - prev_steer|
   - steer_excess * |requested_steer - applied_steer|
   - action_change * |action - prev_action|^2
   - understeer * min(front_nd_slip - understeer_threshold, understeer_cap)
        (only while rear_nd_slip < understeer_rear_grip)
   - off_track      (on steps with a wheel off the valid surface)
   - reverse        (while speed < -0.5 m/s)
   - crash          (terminal)
   + finish         (terminal)
r /= scale
```

Where `straightness = max(0, 1 - max_curv_ahead / straight_curv_threshold)`.
`ds` is clipped to `[progress_clip_min, progress_clip_max]` before use. A step
at 25 m/s along the tangent is worth about `+0.42` from progress alone, and
every per-step and terminal term is scaled into a comparable range so no single
term dominates Q targets.

## What each key does

| Key | Default | Increase it to... | Notes |
|---|---:|---|---|
| `progress` | `1.0` | reward speed more | 1 metre = this many reward points at `tangent_speed_ref`. |
| `progress_clip_min` | `-10.0` | tolerate more reversing/wrap glitches | Negative progress per step is bounded here. |
| `progress_clip_max` | `60.0` | allow very fast steps to count fully | At 60 Hz this is 3600 m/s, so it is only a safety cap. |
| `tangent_base` | `0.25` | reward raw progress even at low tangent speed | Floor multiplier on positive `ds` (helps launch from rest). |
| `tangent_weight` | `0.75` | reward aligned corner-exit speed over sliding | Multiplies `v_tan_ratio`; `tangent_base + tangent_weight = 1.0` at `tangent_speed_ref`. |
| `tangent_speed_ref` | `25.0` | shift the 1.0x reference speed higher | Reference tangent velocity in m/s (90 km/h). |
| `tangent_speed_cap` | `1.8` | allow higher straight-line multipliers | Caps `v_tangent / tangent_speed_ref`. |
| `time_penalty` | `0.05` | penalise lingering / slow runs harder | Flat per-step living cost. |
| `straight_brake` | `0.15` | stop braking on straights | Scales with `straightness * brake`; zero when lookahead curvature exceeds threshold. |
| `straight_coast` | `0.08` | stop coasting on straights | Scales with `straightness * max(0, 1 - throttle - brake)`. |
| `straight_curv_threshold` | `0.006` | treat wider bends as straights | Lookahead curvature (1/m) where straightness fades to 0. |
| `sector_bonus` | `3.0` | reward fast sector clears harder | Awarded on crossing sector boundaries (`n_sectors` in `[env]`). |
| `sector_min_speed_ms` | `10.0` | require higher average speed for any bonus | Below ~36 km/h average sector speed, bonus is 0. |
| `sector_target_speed_ms` | `25.0` | require faster pace for full bonus | Average sector speed (m/s) for 100% of `sector_bonus`. |
| `lateral` | `0.10` | keep the car nearer the AI line | Quadratic. 1 m off costs `0.006`, 4 m costs `0.10`. |
| `lateral_scale` | `4.0` | make the lateral penalty kick in later | Penalty is `(lateral_m / scale)^2`; smaller scale = stricter. |
| `heading` | `0.15` | keep the car pointed along the AI line | Quadratic. 0.1 rad off costs `0.006`. |
| `heading_scale` | `0.5` | tolerate more yaw error | Smaller scale = stricter. |
| `steer_rate` | `0.04` | stop steering sawing | Keep light so tight downhill switchbacks don't understeer. |
| `steer_excess` | `0.15` | stop "full lock + rate limiter" weaving | Penalises requested steer the limiter did not apply. |
| `action_change` | `0.01` | smooth throttle/brake too | Quadratic over all three actions. |
| `understeer` | `0.03` | stop ploughing the front | Only applies while the rear still grips. |
| `understeer_threshold` | `1.2` | penalise only severe understeer | `1.0` = peak grip; lower = earlier intervention. |
| `understeer_cap` | `2.0` | cap how large one step's penalty can get | Keeps a single bad tyre state from dominating. |
| `understeer_rear_grip` | `1.0` | allow more rear slip before calling it understeer | Drifts/countersteer stay free while `rear_nd_slip` is below this. |
| `crash` | `10.0` | avoid crashes harder | Terminal. Scaled so Q targets don't spike. |
| `off_track` | `0.5` | stop corner cutting / grass | Per step with a wheel off the valid surface. |
| `reverse` | `0.5` | stop reversing out of trouble | Per step while speed is below -0.5 m/s. |
| `finish` | `15.0` | prioritise finishing | Terminal bonus. |
| `scale` | `1.0` | shrink every reward | Divides the final value. Leave at 1.0; changing it is equivalent to changing the learning rate. |

The `understeer*` keys are not written in the TOML today because they use the
defaults above. Add them under `[reward]` if you want to tune them:

```toml
understeer = 0.05
understeer_threshold = 1.1
understeer_cap = 2.0
understeer_rear_grip = 1.0
```

## Common adjustments

**The car is too timid / finishes too rarely**

```toml
finish = 150.0
```
Keep `crash` at 50 or higher. Do not raise `progress` to fix this: it scales
every term and changes the critic's target range. If the car is slow because it
is afraid of the edge, a small `lateral = 0.01` / `heading = 0.25` reduction is
safer than a big finish bonus.

**It cuts corners or puts wheels on the grass**

```toml
off_track = 6.0
lateral = 0.03
```

**It weaves or saws at the wheel**

```toml
steer_rate = 0.3
steer_excess = 0.8
action_change = 0.05
```
Raise one at a time; very high `steer_rate` makes it miss quick direction
changes.

**It understeers wide out of corners**

```toml
understeer = 0.05
understeer_threshold = 1.1
```

**It reverses instead of turning around**

```toml
reverse = 4.0
```

**It hugs the AI line instead of using the track**

Lower `lateral`/`heading` slightly (for example `0.01` and `0.25`). Do not set
them to zero: some centre-line guidance is what keeps the first million steps
from becoming random wandering. The automatic fade in `[train]` is deliberately
disabled; see README section 6.

## The `[train]` knobs that look like rewards

These are not in `[reward]` but change what the policy optimises over time:

| Key | Default | Meaning |
|---|---:|---|
| `updates_per_step` | `0.4` | Gradient updates per environment step. Not a reward weight; lower it if the critic diverges. |
| `fade_centre_line` | `false` | Ramp `lateral`/`heading` down after a finish-rate trigger. Leave off; both past triggers preceded collapses. |
| `fade_floor` | `0.5` | Final fraction of the centre-line penalty if fading is enabled. |
| `fade_steps` | `600000` | Steps over which the fade happens. |

## Checking a change

```powershell
# One hypothetical step, term by term:
python -m acrl reward --config configs/akina_downhill.toml --ds 0.42 --speed 25 --lateral 1 --heading 0.1 --steer 0.2 --prev-steer 0.0

# Finish bonus vs crash penalty:
python -m acrl reward --config configs/akina_downhill.toml --finished
python -m acrl reward --config configs/akina_downhill.toml --crashed
```

Then run a short session and watch `runs/sac/metrics.csv`: `ep_return_mean`
should move in the direction you expect, and `finished` / `fin_uniform` should
improve without `q_mean` climbing past ~20.
