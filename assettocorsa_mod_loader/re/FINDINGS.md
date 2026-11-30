# acs.exe physics layout — findings

Target: `acs.exe` SHA-256 `0df569c840f8303f7018f7891085e3a4c22cf93fb19327c6a0b85325cea23fd1` (x64, image base `0x140000000`).
Method: Ghidra 12.1.4 headless in the `acbuild` VM. Scripts: `DumpKeys.java`, `Trace2.java`. Decompiled output is in `out/`, `out2/` and `out3/`.
**Every offset below is only valid for this exact build.** A game update can move them.

Confidence: **Confirmed** = two independent code paths agree. **Static** = read straight from one loader, not checked at runtime. **Inferred** = depends on an assumption noted next to it.

## Getting the player car (Confirmed)
| What | Where | Evidence |
|---|---|---|
| `SharedMemoryWriter` per-step update | `FUN_140186ef0` (RVA `0x186ef0`), `this` in RCX | Called from the `OnPhysicsStepCompleted` lambda vtable at `0x1404d6130` (entry 3 → `FUN_140185f20`); the class name comes from the error string in `FUN_140185430` |
| Player car physics object | `*(void**)(writer + 0x60)` | The writer reads fuel from `car + 0x3db8`, the same field `car.ini [FUEL]` fills in `FUN_140272b30` |
| Car object size | `0x3ea0` bytes | `operator_new(0x3ea0)` in `FUN_1400d7660` |
| Car → owner (car avatar) | `car + 0x110`; owner stores the car at `owner + 0x1168` | `FUN_1400d7660` |

Practical approach: MinHook `base + 0x186ef0`. On every call, read `*(writer+0x60)` to get the player car pointer. This avoids needing a pointer path from a global.

## Car body (`car.ini`, loader `FUN_140272b30`)
| Field | Offset | Type | Confidence |
|---|---|---|---|
| `[BASIC] TOTALMASS` | `car + 0x1e0` | float, kg | Static |
| `[BASIC] INERTIA` (x,y) | `car + 0x3d9c` | float[2] (8-byte copy) | Static |
| `[FUEL]` fuel values | `car + 0x3db8 / 0x3dc0 / 0x3dc8` | double | Confirmed (`+0x3db8` is also read by the writer) |

## Tyres (`tyres.ini`, loader `FUN_140280800`; tyre init `FUN_140280650`)
| Field | Offset | Confidence |
|---|---|---|
| Tyre `i` (0..3) | `car + 0xb28 + i*0x858` | Confirmed (`FUN_140399980(car+0x165*8, 0x858, 4, …)` constructs them; pressure lines up below) |
| Tyre → car pointer | `tyre + 0x3a0` | Static |
| `PRESSURE_STATIC` | `tyre + 0x348` (= `car + 0xe70` for tyre 0) | Confirmed (the writer reads `car + 0xe70 + i*0x858`) |
| Compound list | `std::vector` at `tyre + 0x500`, element size `0x3f0` | Static (`FUN_14027f760`, `FUN_1402834e0`) |
| Active compound model | copied from `compound + 0x48` into `tyre + 0x58` by `FUN_1402834e0` → `FUN_14027d470` | Inferred (assumes `FUN_14027d470` is a plain copy) |
| `DY0` lateral grip | `compound + 0x4c` → live `tyre + 0x5c` | Inferred |
| `DY1` | `compound + 0x50` → live `tyre + 0x60` | Inferred |
| `DX0` longitudinal grip | `compound + 0x54` → live `tyre + 0x64` | Inferred |
| `DX1` | `compound + 0x58` → live `tyre + 0x68` | Inferred |

Newer tyre versions also read `DX_REF`/`DY_REF` and turn them into curves with `FUN_14027f770` (`ref * Fz / Fz^exp`), so grip also depends on load. Scaling `DY0`/`DX0` should still scale peak grip.

## Aero (`aero.ini`, wing loader `FUN_1402b1340`)
| Field | Offset in wing object | Confidence |
|---|---|---|
| `CD_GAIN` | `wing + 0x23c` | Static |
| `CL_GAIN` | `wing + 0x238` | Static |
| `YAW_CL_GAIN` | `wing + 0x244` | Static |
| `ANGLE` | `wing + 0x25c` | Static |
| Where the wings are in the car | **unknown** (not traced yet) | — |

## Engine (`engine.ini`, loader `FUN_140286100`)
| Field | Offset in engine object | Confidence |
|---|---|---|
| `[ENGINE_DATA] LIMITER` | `engine + 0x1ec` (int, rpm) | Static |
| `[ENGINE_DATA] INERTIA` | `engine + 0x1f0` | Static |
| Torque curve (`power.lut`), turbo `MAX_BOOST` | **unknown** (not traced yet) | — |
| Where the engine is in the car | **unknown** | — |

## Per-car state, from the telemetry writer (`FUN_140186ef0`)
The writer fills the official `SPageFilePhysics` page (memset `0x250`) from the player car.
These are fields on the **Car class**, so they apply to every car, AI cars included.
Physics-page field → car-object source. Tyre `i` = `car + 0xb28 + i*0x858`; tyre-relative offsets are given as `t+`.

| Page field | Source | Notes |
|---|---|---|
| gas | `car + 0x164` | float 0..1, applied input |
| brake | `car + 0x168` | float 0..1 |
| clutch | `car + 0x170` | |
| steerAngle | `car + 0x16c` | |
| gear | `car + 0x894` | int (0 = R, 1 = N) |
| rpms | `FUN_140266b80(car + 0x310)` | engine object at `car + 0x310` |
| speedKmh | `FUN_140272160(car) * 3.6` | |
| velocity (world) | `FUN_140272940(car, &out)` | |
| localVelocity | `FUN_140270d20(car, &out)` | |
| localAngularVelocity | `FUN_140270cf0(car, &out)` | |
| accG x,y,z | `car + 0x1e8 / 0x1ec / 0x1f0` | |
| heading / pitch / roll, look, up | `car+0x118` rigid body, vtable `+0x48` → 4x4 world matrix; row 2 (`m[8..10]`) is forward, row 1 (`m[4..6]`) is up | heading = atan2(-m8, m10), pitch = asin(m9) |
| cgHeight | `FUN_1402703b0(car)` | |
| carDamage[0..3] / [4] | `car + 0x3de0 + i*4` / `car + 0x3df0` | |
| turboBoost | `car + 0x530` | |
| pitLimiterOn | byte `car + 0xaa9` | |
| abs | `car + 0x95c` (if `0x958` and `0x959` are set) | |
| isAIControlled | `__RTDynamicCast(FUN_140270650(car), ICarControlsProvider → AIDriver)` | **`FUN_140270650` returns the car's controls provider**: the place to override AI input |
| wheelSlip | `t+0x314` | combined slip |
| wheelLoad | `t+0x2ec` | N |
| wheelsPressure | `t+0x348` | |
| wheelAngularSpeed | `t+0x2fc` | |
| tyreDirtyLevel | `t+0x328` | |
| camber | `t+0x2f0` | |
| tyreCoreTemp | `t+0x45c` | |
| tyre I/M/O temps | `FUN_1402addb0(t+0x420)` | |
| tyreContactPoint | `t+0x3f4` (vec3) | |
| tyreContactNormal | `t+0x400` (vec3) | |
| tyreContactHeading | `t+0x594` (vec3) | |
| brakeTemp | `car + 0x2cb8 + i*0x90` | |
| suspensionTravel | `car+0x2c88` → vector of suspensions, vtable `+0x48` | |
| tyres off track | `*(writer+0x70) + 0x10` | not per car |
| ballast / airDensity | `car + 0x3e30` / `car + 0xae8` | |
| air / road temp | `*(car+0x138) + 0x100 / +0x104` | `car+0x138` = physics world |

This build's physics page stops at `0x250` (right after localVelocity). It has **no** slipAngle, slipRatio or ndSlip. Those have to come from the tyre model itself.

## Still open
- Every car, not only the player's: the list of cars (via the car owner / `OnNewCarLoadedEvent` lambda `bb67a0…`).
- Per-tyre slipAngle, slipRatio and ndSlip (tyre model internals).
- spline position, collision counter/depth, valid-surface mask for each car.
- The controls override: how the car pulls input from `ICarControlsProvider` / `AIDriver`.
- Teleport (set pose and zero velocity), turning off car-to-car collisions, pause and time scale.
- Runtime check of every **Inferred** row. Read the values live and compare them with the car's `tyres.ini`.
- Where the wings and the engine sit inside the car, and the torque curve, for power and downforce mods.
- Whether changes written while driving take effect right away, or are cached elsewhere first.

## Physics loop, surfaces, contacts (2026-11-30)
| What | Where | Confidence |
|---|---|---|
| Physics loop object | `*(sim+0x1b8) + 0x340` (`FUN_140122300` sets `+0x58` pause through it) | Confirmed live |
| Loop fields | `+0x28` double time multiplier, `+0x40` double accumulator (ms), `+0x38` quit, `+0x50` PhysicsEngine*, `+0x58` pause, `+0x80` last now | Confirmed (`FUN_140123150`, live reads) |
| Step | `FUN_140264760(engine, 0.003f, t_ms, now_ms)`, dt constant double 3.0 at `0x1404c80e8`; reset when >1000 ms behind | Static |
| Game clock (ms) | `FUN_140238a30` | Static |
| Tyre surface | `tyre + 0x410` (= `car + 0xf38 + i*0x858`) → surface def; `+0xa0` IS_VALID_TRACK byte, `+0x90` FRICTION, `+0xb0` IS_PITLANE, key wchar[64] at +0 | Confirmed (`FUN_1401afad0`, `FUN_1402c0580`, live) |
| AC ODE contact handler | `FUN_1402ccda0(self, dContactGeom* (stride 0x40, depth +0x20), n, g1, g2)` | Static; **not called when CSP is loaded** |
| ODE accessors | dGeomGetBody `0x3444d0` (+0x18), dGeomGetClass `0x344500` (+8), dGeomGetData `0x344520` (+0x10), dBodyGetData `0x33f4e0` (+0x28), dJointCreateContact `0x33fee0` (dContact 0x90 bytes copied to joint+0x90), dJointAttach `0x33fe20` | Static; the joint functions also get **no calls under CSP** |
| CSP | hooks `0x123150`, `0x123560`, `0x264760`, `0x2ccda0`, writer, AIDriver; pk_akina won't load without CSP | Live |
