# cmod loader for Assetto Corsa

Injects a loader DLL into `acs.exe`, draws an ImGui window (INSERT toggles it) listing loaded modules and their logs, and auto-loads any 64-bit `.dll` you drop into `<Assetto Corsa>\cmods\`.

## Use
1. Put `bin\cmod_injector.exe` and `bin\cmod_loader.dll` in the same folder (anywhere).
2. Run `cmod_injector.exe` (as admin if OpenProcess fails), then start Assetto Corsa. It waits for `acs.exe`.
3. Drop mods into `<Assetto Corsa>\cmods\`. They load within ~1s; overwrite a file to hot-reload it, delete it to unload it.
4. Logs are also written to `cmods\loader.log`.

Try `bin\example_mod.dll` first.

## Writing a mod
Include `sdk/cmod.h` and export any of `CModInit`, `CModTick`, `CModShutdown`. See `examples/example_mod.cpp`.

Note: online servers running anti-cheat may kick injected clients. Use offline / on your own servers.

## Build (VS 2022 Build Tools, x64 prompt)
```
cmake -S . -B out -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build out
```
