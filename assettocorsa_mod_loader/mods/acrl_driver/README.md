# acrl_driver cmod

Drives the player car (car 0) with the trained ACRL actor. No Python, trainer, CSP Custom AI or loader bridge.

Install: copy `bin\acrl_driver.dll` and `bin\acrl_actor.bin` into `<Assetto Corsa>\cmods\`. Run `cmod_injector.exe` before **every** AC start (it exits after one injection). Start a pk_akina / akina_downhill practice in the AE86 with AC's automatic gearbox on, and click Drive.
In-game: **F8** = AI driver on/off, **F9** = teleport to the start line, or write `on` / `off` / `reset` into `cmods\acrl_driver.cmd`. The "ACRL Driver" overlay shows speed, run time, last/best run, finishes and crashes. After going off track (>0.25 s) or getting stuck (<3 m/s for 4 s) the car is put back on the start line, like env.py.

Re-export after training improves (vulkan-game): `python tools/export_actor.py --out <AC>\cmods\acrl_actor.bin`.
Check the port: `python tools/verify_cmod_obs.py <...>\bin\acrl_obs_test.exe <...>\acrl_actor.bin`.

## No code patches (CSP "INTEGRITY FAILURE")
CSP reports any patched acs.exe code. This mod patches none:
- the player car is found by scanning the heap (ReadProcessMemory, never a raw read: CSP's crash handler sees every access violation, even inside `__try`) for `Car::vftable` = acs+0x4f6eb0 (build 5A55E7A8, RTTI `.?AVCar@@`), keeping the one whose controls provider (`car+0x3d80`) isn't an AIDriver;
- the provider (`DICarControl`) gets its vtable pointer swapped for a heap copy with slot 1 (acquireControls, acs+0x7fe70) replaced; only that heap object changes;
- car state is read directly (same fields as the loader bridge); teleport calls the game's setRotation/forcePosition.
The loader's ACRL bridge hooks still patch code. `cmods\acrl_bridge.off` makes the loader skip it (no banner); delete the file when the trainer needs the bridge.

Notes
- Don't replace the DLL while AC is running: hot reload crashed AC.
- spline_position is computed by the cmod (nearest point on the trainer's spline), not CSP's; `steer` and `gear` units come from the car object (the trainer saw CSP's values; not yet checked that they match).
- Control runs at 60 Hz of simulation time (Drive-ACRL timing).
