# What the ACRL driver needs from the game

Everything the trainer (`src/acrl`) reads, writes or assumes today, so a mod
loader can expose it. Today all of this comes from CSP's Custom AI shared
memory (`AcTools.CSP.NewBehaviour.CustomAI.*`) plus track files.

Per-car data is needed for **every** AI car (currently 79), at **≥ 60 Hz**.

## 1. Per-car state (read, every tick)

| Field | Units | Used for |
|---|---|---|
| `packet_id` | counter | heartbeat: detects a frozen/crashed game (30 s stall = stop) |
| `position` (x, y, z) | world m | lateral offset from the AI line, teleport checks |
| `look` (forward vector) | unit vec | heading error vs the AI line |
| `up` vector | unit vec | (logged; rollover detection candidate) |
| `velocity` | world m/s | — (local velocity is what's used) |
| `local_velocity` (x, y, z) | car-frame m/s | sideways slide, vertical, forward speed |
| `local_angular_velocity.y` | rad/s | yaw rate |
| `acc_g` (x, z) | g | lateral / longitudinal acceleration |
| `speed_kmh` | km/h | speed, stuck/crawl rule, reward |
| `steer` | steering-wheel degrees | current applied steering |
| `gas`, `brake` | 0..1 | current applied pedals |
| `gear`, `rpm` | int, rpm | drivetrain state |
| `spline_position` | 0..1 along AI line | progress, reward, finish, crash map |
| `collision_counter` | counter | contact detection |
| `collision_depth` | m | contact depth (scrape vs real impact) |
| `wheels_valid_surface` | 4-bit mask | per wheel: on a surface marked valid track (off-track rule: ≥ 2 wheels) |
| `car_damage[5]` | 0..1 | logged only (damage is off) |

Per wheel (×4, order FL, FR, RL, RR):

| Field | Used for |
|---|---|
| `slip_angle_deg` | observation |
| `slip_ratio` | observation |
| `load` (N) | observation |
| `nd_slip` (normalised, 1.0 = peak grip) | observation + understeer penalty (fronts past 1.2 while rears < 1.0) |

## 2. Per-car controls (write, every tick)

| Field | Range | Notes |
|---|---|---|
| `steer` | -1..1 | normalised; the trainer applies its own rate limit |
| `gas` | 0..1 | |
| `brake` | 0..1 | |
| `handbrake` | 0..1 | sent as 0 today |
| `autoshift_active` | bool | on (the AI does not shift) |
| `autoclutch_on_start` / `on_change`, `autoblip_active` | bool | on |
| teleport: `teleport_to`, `teleport_pos`, `teleport_dir` | mode + world pos + forward | reset a car to any point on the track at rest; held for 3 ticks |

Requirement: a control write must override the built-in AI completely for
that car, and a teleport must zero the car's velocity.

## 3. Session / simulation control

| Need | Today |
|---|---|
| Spawn N identical cars on one track, offline | race.ini Track Day, N ≤ pit boxes (200 with the extra pits) |
| Disable car-to-car collisions | `SimState.disable_collisions` |
| Force tyre compound / setup for every car | training car copy with one compound |
| Pause / time scale | `SimState.pause`, `time_scale` (not used yet) |
| Know which car indices exist and are live | shared-memory slot per car index |

## 4. Static track data (read once)

| Data | Source today |
|---|---|
| AI line: position every ~1 m | `ai/fast_lane.ai` |
| Left/right track width at each point | `fast_lane.ai` extra data [5], [6] |
| Curvature (derived) | computed from the AI line |
| Track length, start and finish point | AI line; finish at 99.5% |
| Which surfaces count as track (`IS_VALID_TRACK`) | `surfaces.ini`, reported live as the wheel mask |

## 5. Timing contract

- Tick: the trainer runs at 60 Hz and the game physics at 333 Hz; the trainer
  reads the latest state, writes controls, sleeps until the next tick.
- All cars must be readable and writable within one tick (~2.7 ms of Python
  work today for 199 cars).

## 6. Would make training much faster (not available today)

1. **Lock-step stepping**: "advance physics by N ms, then wait for my
   controls". Removes the real-time 60 Hz cap; the learner could run faster than real time.
2. **No rendering / headless mode**: AC uses ~16% CPU for 40 cars even at 960x540.
3. **Distance to walls/edges** (ray casts left/right/ahead): a better
   off-track signal than the AI line's widths, which include run-off.
4. **Per-car contact info**: what was hit (wall, kerb, gutter lip) and the
   impulse, instead of only a counter and a depth.
5. **Batch access**: one shared block for all cars instead of one per car.
