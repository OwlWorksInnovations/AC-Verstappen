// acrl_driver cmod: drives the PLAYER car (car 0) with the trained ACRL SAC actor, inside AC.
//
// Files (next to this DLL in <AC>\cmods\):  acrl_actor.bin  (vulkan-game/tools/export_actor.py)
//
// How it works (acs.exe build 5A55E7A8 only):
//   * hooks SharedMemoryWriter::update (+0x186ef0, physics thread, once per step) to find the
//     player car (*(writer+0x60)) and its ICarControlsProvider (*(car+0x3d80)); the provider's
//     vtable slot 1 is acquireControls(this, CarControls* out, float dt) (= AIDriver vftable[1]).
//     That slot is hooked; after the original fills `out`, gas/brake/steer are overwritten
//     (out+0x24/+0x28/+0x2c, same layout the loader's AI bridge writes).
//   * car state comes from the loader's ACRL bridge mapping cmod.ACRL.Car0.v0 (published every
//     physics step, same layout as CSP Custom AI's CaiCarData the trainer read).
//   * the policy runs at control_hz of *simulation* time (sum of the acquireControls dt), with
//     the env's steering rate limit, and the action is held between ticks (like the trainer).
// UI: loader overlay window "ACRL Driver"; F8 toggles the AI driver, F9 = reset to start line.
#define NOMINMAX
#include <windows.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>
#include <algorithm>
#include <vector>
#include "cmod.h"
#include "cmod_imgui.h"
#include "acrl_policy.h"

static const CModAPI* g_api;
#define LOG(lv, ...) g_api->Log(g_api->modName, lv, __VA_ARGS__)

namespace off {
    constexpr size_t carProvider = 0x3d80;
    constexpr size_t ctlGearUp = 0x0, ctlGearDn = 0x1, ctlGas = 0x24, ctlBrake = 0x28, ctlSteer = 0x2c;
}
static constexpr uint32_t kStamp = 0x5A55E7A8;

using AcquireFn = void(__fastcall*)(void*, uint8_t*, float);

static uint8_t* g_base;
static acrl::Policy g_pol;
static bool g_loaded = false;
static std::string g_status = "starting";

// shared state (physics thread writes, UI reads)
static std::atomic<bool> g_enabled{ false }, g_resetReq{ false }, g_autoShift{ false };
static std::atomic<void*> g_car{ nullptr }, g_provider{ nullptr };
static volatile float g_speedKmh = 0, g_spl = 0, g_act[3] = {}, g_raw[3] = {}, g_dtSeen = 0;
static volatile double g_runT = 0, g_lastRun = 0, g_bestRun = 0, g_simT = 0;
static volatile int g_runs = 0, g_ticks = 0, g_gear = 0, g_crashes = 0, g_finTicks = 0;
static std::atomic<bool> g_autoReset{ false };
static volatile bool g_running = false, g_finished = false;
static volatile uint32_t g_valid = 0;
static char g_lastEvent[128] = "";

// ------------------------------------------------------------------ game access (no code patches)
namespace rva {
    constexpr uintptr_t setRotation = 0x270040, forcePosition = 0x26fe10;
    constexpr uintptr_t getLocalVel = 0x270d20, getLocalAngVel = 0x270cf0, engineRpm = 0x266b80;
}
namespace off {
    constexpr size_t gas = 0x164, brake = 0x168, steer = 0x16c, accG = 0x1e8, gear = 0x894;
    constexpr size_t body = 0x118, engine = 0x310, speedMs = 0x3e90;
    constexpr size_t tyre0 = 0xb28, tyreStride = 0x858;
    constexpr size_t tLoad = 0x2ec, tSlipAngle = 0x2f4, tSlipRatio = 0x2f8, tNdSlip = 0x314, tSurface = 0x410, surfValid = 0xa0;
}
using Vec3OutFn = void*(__fastcall*)(void*, void*);
using RpmFn = float(__fastcall*)(void*);
using RotFn = void(__fastcall*)(void*, const float*);
using PosFn = void(__fastcall*)(void*, const float*, uint64_t, uint64_t);
using MatFn = float*(__fastcall*)(void*, void*, int);

static bool Readable(const void* p, size_t n) {
    MEMORY_BASIC_INFORMATION mbi;
    if (!p || !VirtualQuery(p, &mbi, sizeof(mbi))) return false;
    if (mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD))) return false;
    return (const uint8_t*)p + n <= (const uint8_t*)mbi.BaseAddress + mbi.RegionSize;
}
template <class T> static T Rd(const void* b, size_t o) { T v{}; SIZE_T got = 0; if (b) ReadProcessMemory(GetCurrentProcess(), (const uint8_t*)b + o, &v, sizeof(T), &got); return got == sizeof(T) ? v : T{}; }

// Same fields the loader bridge publishes (PublishCar), read straight from the car object.
static void ReadCar(uint8_t* car, CaiCarData& c) {
    c = {};
    c.gas = Rd<float>(car, off::gas); c.brake = Rd<float>(car, off::brake); c.steer = Rd<float>(car, off::steer);
    c.gear = Rd<int32_t>(car, off::gear);
    c.rpm = ((RpmFn)(g_base + rva::engineRpm))(car + off::engine);
    c.speed_kmh = Rd<float>(car, off::speedMs) * 3.6f;
    ((Vec3OutFn)(g_base + rva::getLocalVel))(car, &c.local_velocity);
    ((Vec3OutFn)(g_base + rva::getLocalAngVel))(car, &c.local_angular_velocity);
    c.acc_g = Rd<AVec3>(car, off::accG);
    if (void* body = Rd<void*>(car, off::body)) {
        alignas(16) float mbuf[32] = {};
        if (float* m = ((MatFn)(*(void***)body)[0x48 / 8])(body, mbuf, 0)) {
            c.look = { m[8], m[9], m[10] }; c.up = { m[4], m[5], m[6] }; c.position = { m[12], m[13], m[14] };
        }
    }
    for (int w = 0; w < 4; w++) {
        uint8_t* t = car + off::tyre0 + w * off::tyreStride;
        c.wheels[w].slip_ratio = Rd<float>(t, off::tSlipRatio);
        c.wheels[w].load = Rd<float>(t, off::tLoad);
        c.wheels[w].nd_slip = Rd<float>(t, off::tNdSlip);
        c.wheels[w].slip_angle_deg = Rd<float>(t, off::tSlipAngle) * 57.2957795f;
        const uint8_t* surf = Rd<const uint8_t*>(t, off::tSurface);
        if (surf && Rd<uint8_t>(surf, off::surfValid)) c.wheels_valid_surface |= 1u << w;
    }
}

// MSVC x64 RTTI: vtable[-1] -> CompleteObjectLocator {sig, off, cdOff, int tdRva, ...}; TypeDescriptor name at +0x10
static const char* RttiName(const void* obj) {
    static thread_local char buf[64];
    void** vt = Rd<void**>(obj, 0);
    uint8_t* col = vt ? Rd<uint8_t*>(vt, (size_t)-8) : nullptr;   // vt[-1]
    if (!col) return nullptr;
    int32_t td = Rd<int32_t>(col, 12);
    SIZE_T got = 0;
    if (td <= 0 || !ReadProcessMemory(GetCurrentProcess(), g_base + td + 0x10, buf, sizeof buf - 1, &got) || got == 0) return nullptr;
    buf[got] = 0;
    return buf;
}

static int g_tpHold = 0;
static float g_tpPos[3], g_tpDir[3];
static void Teleport(double spl) {
    const double* q = g_pol.P(g_pol.Index(spl));
    g_tpPos[0] = (float)q[0]; g_tpPos[1] = (float)(q[1] + 0.5); g_tpPos[2] = (float)q[2];   // env._send_teleport
    g_tpDir[0] = (float)q[3]; g_tpDir[1] = (float)q[4]; g_tpDir[2] = (float)q[5];
    g_tpHold = 300;   // physics steps (~1 s) holding the car on the start line
}
static void ApplyTeleport(uint8_t* car) {
    // the game's own "back to pits" passes the negated forward vector to setRotation (see loader bridge)
    float neg[3] = { -g_tpDir[0], -g_tpDir[1], -g_tpDir[2] };
    ((RotFn)(g_base + rva::setRotation))(car, neg);
    ((PosFn)(g_base + rva::forcePosition))(car, g_tpPos, 1, 0);
}

// ------------------------------------------------------------------ control loop (physics thread)
static double g_acc = 0;           // sim seconds since the last control tick
static float g_prev[3] = {};       // last applied action (obs prev_action)
static int g_hint = -1;
static bool g_wasEnabled = false;
static double g_prevS = 0;
static CaiCarData g_last{};

static void ControlTick(const CaiCarData& car) {
    float pos[3] = { car.position.x, car.position.y, car.position.z };
    double spl = g_pol.Progress(pos, g_hint);
    double s = spl * g_pol.length, finishS = g_pol.finishPoint * g_pol.length;
    g_spl = (float)spl; g_speedKmh = car.speed_kmh; g_valid = car.wheels_valid_surface; g_gear = car.gear;

    float obs[acrl::kObsDim], a[3];
    g_pol.Obs(car, spl, g_prev, obs);
    g_pol.Act(obs, a);
    g_raw[0] = a[0]; g_raw[1] = a[1]; g_raw[2] = a[2];
    // env.step: clip to the action box, then the steering rate limit against the last applied steer
    a[0] = std::clamp(a[0], -1.f, 1.f); a[1] = std::clamp(a[1], 0.f, 1.f); a[2] = std::clamp(a[2], 0.f, 1.f);
    if (g_pol.maxSteerRate > 0) {
        float d = g_pol.maxSteerRate / g_pol.controlHz;
        a[0] = std::clamp(a[0], g_prev[0] - d, g_prev[0] + d);
    }
    // run timing: starts when the car leaves the start area moving, ends at the finish line
    const double dt = 1.0 / g_pol.controlHz;
    // a run starts only near the start line, once any teleport hold is over
    if (!g_running && !g_finished && g_tpHold == 0 && car.speed_kmh > 1.0f && s < 100) { g_running = true; g_runT = 0; }
    if (g_running) {
        g_runT += dt;
        if (s >= finishS && g_prevS < finishS && g_prevS > finishS - 200) {
            g_running = false; g_finished = true; g_lastRun = g_runT; g_runs++;
            if (g_bestRun <= 0 || g_runT < g_bestRun) g_bestRun = g_runT;
            sprintf_s(g_lastEvent, "FINISHED in %.2f s", g_runT);
            g_api->Log(g_api->modName, CMOD_INFO, "run %d finished: %.3f s (best %.3f s)", g_runs, g_runT, g_bestRun);
        }
    }
    g_prevS = s;
    // env.py episode end: off track (<2 valid wheels or |lateral| > half width + 0.8 m) for
    // > 0.25 s, or below 3 m/s for > 4 s -> count a crash and reset to the start line.
    if (g_running) {
        static double offT = 0, stuckT = 0;
        double lateral = obs[13] * 5.0, half = lateral > 0 ? obs[16] * 5.0 : obs[15] * 5.0;
        int on = __popcnt(car.wheels_valid_surface & 0xF);
        bool off = on < 2 || std::fabs(lateral) > half + 0.8;
        offT = off ? offT + dt : 0; stuckT = car.speed_kmh / 3.6f < 3.0f ? stuckT + dt : 0;
        if (offT > 0.25 || stuckT > 4.0) {
            g_crashes++;
            sprintf_s(g_lastEvent, "%s at %.1f %% after %.1f s", offT > 0.25 ? "OFF TRACK" : "STUCK", spl * 100, g_runT);
            g_api->Log(g_api->modName, CMOD_INFO, "attempt %d: %s -> reset to start", g_runs + g_crashes, g_lastEvent);
            offT = stuckT = 0; g_running = false; g_runT = 0; g_autoReset = true;
            a[0] = 0; a[1] = 0; a[2] = 1;
        }
    }
    if (g_finished) { a[0] = g_prev[0] * 0.9f; a[1] = 0; a[2] = 1; if (++g_finTicks > 180) { g_finTicks = 0; g_autoReset = true; } }  // stop, then next run
    g_prev[0] = a[0]; g_prev[1] = a[1]; g_prev[2] = a[2];
    g_act[0] = a[0]; g_act[1] = a[1]; g_act[2] = a[2];
    g_ticks++;
}

static void OnAcquire(void* self, uint8_t* out, float dt) {
    uint8_t* car = (uint8_t*)g_car.load();
    if (!car || self != g_provider.load() || !g_loaded) return;
    g_dtSeen = dt;
    double dts = dt > 0.5f ? dt / 1000.0 : dt;   // seconds expected (AI uses 0.003); guard against ms
    g_simT += dts;
    if (g_resetReq.exchange(false) | g_autoReset.exchange(false)) {
        Teleport(0.002); g_hint = -1; g_running = false; g_finished = false; g_runT = 0; g_acc = 1e9;
        g_prev[0] = g_prev[1] = g_prev[2] = 0; g_act[0] = 0; g_act[1] = 0; g_act[2] = 1;
    }
    if (g_tpHold > 0) {
        g_tpHold--; ApplyTeleport(car);
        *(float*)(out + off::ctlGas) = 0; *(float*)(out + off::ctlBrake) = 1; *(float*)(out + off::ctlSteer) = 0;
        return;
    }
    bool en = g_enabled.load();
    if (en && !g_wasEnabled) {
        g_acc = 1e9; g_prev[0] = g_prev[1] = g_prev[2] = 0; g_hint = -1;
        g_running = false; g_finished = false; g_runT = 0; g_prevS = 0;
    }
    g_wasEnabled = en;
    if (!en) { ReadCar(car, g_last); g_speedKmh = g_last.speed_kmh; g_gear = g_last.gear; return; }
    g_acc += dts;
    const double period = 1.0 / g_pol.controlHz;
    if (g_acc >= period) {
        g_acc = g_acc > 10 * period ? 0 : g_acc - period;
        ReadCar(car, g_last);
        ControlTick(g_last);
        g_status = "driving";
    }
    *(float*)(out + off::ctlGas) = g_act[1];
    *(float*)(out + off::ctlBrake) = g_act[2];
    *(float*)(out + off::ctlSteer) = g_act[0];
    if (g_autoShift.load()) {   // fallback only for when AC's automatic gearbox assist is off
        static int cool = 0;
        const CaiCarData* c = &g_last;
        out[off::ctlGearUp] = 0; out[off::ctlGearDn] = 0;
        if (cool > 0) cool--;
        else if (c->rpm > 7300 && c->gear >= 2 && c->gear < 6) { out[off::ctlGearUp] = 1; cool = 150; }
        else if (c->rpm < 3800 && c->gear > 2) { out[off::ctlGearDn] = 1; cool = 150; }
        else if (c->gear == 1 && g_act[1] > 0.1f) { out[off::ctlGearUp] = 1; cool = 150; }
    }
}

// ---- player controls override WITHOUT patching acs.exe code: the provider object's vtable
// pointer is pointed at a heap copy of its vtable whose slot 1 (acquireControls) is ours.
// CSP checks acs.exe's code; this changes only a heap object.
static AcquireFn g_origAcq;
static void** g_myVt;            // our vtable (heap block; [-1] = original RTTI locator)
static void** g_provOrigVt;
static void __fastcall DetAcquire(void* self, uint8_t* out, float dt) {
    g_origAcq(self, out, dt);
    __try { OnAcquire(self, out, dt); } __except (EXCEPTION_EXECUTE_HANDLER) {}
}
static bool SwapProviderVtable(void* prov) {
    void** vt = Rd<void**>(prov, 0);
    if (!vt) return false;
    if (vt == g_myVt) return true;
    auto* nt = (IMAGE_NT_HEADERS*)(g_base + ((IMAGE_DOS_HEADER*)g_base)->e_lfanew);
    uint8_t* end = g_base + nt->OptionalHeader.SizeOfImage;
    int n = 0;   // entries that point into acs.exe
    while (n < 128) { uint8_t* f = Rd<uint8_t*>(vt, n * 8); if (f < g_base || f >= end) break; n++; }
    if (n < 2) return false;
    void** blk = (void**)VirtualAlloc(nullptr, (n + 1) * 8, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!blk) return false;
    blk[0] = vt[-1];
    memcpy(blk + 1, vt, n * 8);
    g_origAcq = (AcquireFn)vt[1];
    blk[2] = (void*)&DetAcquire;
    g_myVt = blk + 1; g_provOrigVt = vt;
    InterlockedExchangePointer((void**)prov, g_myVt);
    const char* nm = RttiName(prov);
    LOG(CMOD_INFO, "player controls %s %p: vtable acs+0x%llx (%d entries) swapped for a heap copy; acquireControls acs+0x%llx",
        nm ? nm : "?", prov, (unsigned long long)((uint8_t*)vt - g_base), n, (unsigned long long)((uint8_t*)g_origAcq - g_base));
    return true;
}

// ---- find the player car without hooks: Car objects start with Car's vtable (found by RTTI
// name), so scan the heap for that pointer; the player's car is the one whose controls
// provider is not an AIDriver.
static void** g_carVt;
static void** FindVtable(const char* name) {
    auto* nt = (IMAGE_NT_HEADERS*)(g_base + ((IMAGE_DOS_HEADER*)g_base)->e_lfanew);
    auto* sec = IMAGE_FIRST_SECTION(nt);
    const size_t nl = strlen(name) + 1;
    for (int i = 0; i < nt->FileHeader.NumberOfSections; i++, sec++) {
        if (memcmp(sec->Name, ".rdata", 6)) continue;
        const uintptr_t lo = (uintptr_t)g_base + sec->VirtualAddress;
        std::vector<uint8_t> copy(sec->Misc.VirtualSize);
        SIZE_T have = 0;
        if (!ReadProcessMemory(GetCurrentProcess(), (void*)lo, copy.data(), copy.size(), &have)) continue;
        const size_t n = have;
        for (size_t o = 0; o + 8 <= n; o += 8) {
            uintptr_t col; memcpy(&col, &copy[o], 8);
            if (col < lo || col + 16 > lo + n) continue;
            size_t ci = col - lo;
            int32_t sig, td; memcpy(&sig, &copy[ci], 4); memcpy(&td, &copy[ci + 12], 4);
            if (sig != 1 || td <= 0 || (size_t)td >= nt->OptionalHeader.SizeOfImage) continue;
            char nm[64] = {}; SIZE_T got = 0;
            if (!ReadProcessMemory(GetCurrentProcess(), g_base + td + 0x10, nm, nl, &got) || got != nl) continue;
            if (!memcmp(nm, name, nl)) return (void**)(lo + o + 8);
        }
    }
    return nullptr;
}
static bool IsPlayerCar(uint8_t* c) {
    if (Rd<void**>(c, 0) != g_carVt) return false;
    void* prov = Rd<void*>(c, off::carProvider);
    const char* n = prov ? RttiName(prov) : nullptr;
    return n && !strstr(n, "AIDriver");
}
static uint8_t* ScanRegion(uint8_t* b, size_t size, uintptr_t want) {
    static std::vector<uint8_t> buf(1 << 20);
    for (size_t base = 0; base < size; base += buf.size()) {
        size_t n = std::min(buf.size(), size - base); SIZE_T got = 0;
        if (!ReadProcessMemory(GetCurrentProcess(), b + base, buf.data(), n, &got)) continue;
        for (size_t o = 0; o + 8 <= got; o += 16)
            if (*(uintptr_t*)(buf.data() + o) == want && IsPlayerCar(b + base + o)) return b + base + o;
    }
    return nullptr;
}
static uint8_t* ScanForPlayerCar() {
    uint8_t* a = nullptr; MEMORY_BASIC_INFORMATION mbi;
    while (VirtualQuery(a, &mbi, sizeof mbi)) {
        uint8_t* b = (uint8_t*)mbi.BaseAddress;
        if (mbi.State == MEM_COMMIT && mbi.Type == MEM_PRIVATE && mbi.Protect == PAGE_READWRITE && mbi.RegionSize >= 0x3ea0)
            if (uint8_t* c = ScanRegion(b, mbi.RegionSize, (uintptr_t)g_carVt)) return c;
        a = b + mbi.RegionSize;
    }
    return nullptr;
}
static volatile bool g_quit = false;
static HANDLE g_thread;
static DWORD WINAPI Finder(LPVOID) {
    g_carVt = (void**)(g_base + 0x4f6eb0);   // Car::vftable for build 5A55E7A8 (RTTI ".?AVCar@@", found offline)
    if (Rd<void**>(g_carVt, -8) == nullptr) g_carVt = nullptr;
    if (!g_carVt) { LOG(CMOD_ERROR, "Car vtable not found (RTTI)"); g_status = "Car vtable not found"; return 0; }
    LOG(CMOD_INFO, "Car vtable at acs+0x%llx", (unsigned long long)((uint8_t*)g_carVt - g_base));
    while (!g_quit) {
        uint8_t* car = (uint8_t*)g_car.load();
        if (!car || !IsPlayerCar(car)) {
            if (car) { LOG(CMOD_INFO, "player car %p gone", car); g_car = nullptr; g_provider = nullptr; }
            if (uint8_t* c = ScanForPlayerCar()) {
                void* prov = Rd<void*>(c, off::carProvider);
                g_myVt = nullptr;
                if (SwapProviderVtable(prov)) { g_provider = prov; g_car = c; g_status = "ready (F8 = AI driver on/off, F9 = reset to start)"; LOG(CMOD_INFO, "player car %p", c); }
            } else g_status = "looking for the player car (start a session)";
        } else {
            void* prov = Rd<void*>(car, off::carProvider);   // provider replaced, or vtable put back by someone
            if (prov != g_provider.load() || Rd<void**>(prov, 0) != g_myVt) {
                if (prov != g_provider.load()) g_myVt = nullptr;
                if (SwapProviderVtable(prov)) g_provider = prov;
            }
        }
        for (int i = 0; i < 20 && !g_quit; i++) Sleep(100);
    }
    return 0;
}

// ------------------------------------------------------------------ cmod entry points
static std::wstring ModDir() {
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)&ModDir, &self);
    wchar_t p[MAX_PATH]; GetModuleFileNameW(self, p, MAX_PATH);
    std::wstring s(p); return s.substr(0, s.find_last_of(L"\\/") + 1);
}

CMOD_EXPORT bool CModInit(const CModAPI* api) {
    g_api = api;
    g_base = (uint8_t*)api->gameBase;
    auto* nt = (IMAGE_NT_HEADERS*)(g_base + ((IMAGE_DOS_HEADER*)g_base)->e_lfanew);
    if (nt->FileHeader.TimeDateStamp != kStamp) { LOG(CMOD_ERROR, "acs.exe build %08X not supported (need %08X)", nt->FileHeader.TimeDateStamp, kStamp); return false; }
    // the loader runs a copy from cmods\.cache\, so also look next to it in cmods
    std::wstring path = ModDir() + L"acrl_actor.bin"; std::string err;
    if (GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES) path = ModDir() + L"..\\acrl_actor.bin";
    if (!g_pol.Load(path.c_str(), err)) { LOG(CMOD_ERROR, "%s: %ls", err.c_str(), path.c_str()); return false; }
    g_loaded = true;
    LOG(CMOD_INFO, "model loaded: %d->%d, %zu layers; spline %d pts %.1f m; steer lock %.0f, rate %.1f/s, %.0f Hz, finish %.3f",
        g_pol.obsDim, g_pol.actDim, g_pol.layers.size(), g_pol.n, g_pol.length, g_pol.steerLockDeg, g_pol.maxSteerRate, g_pol.controlHz, g_pol.finishPoint);
    g_thread = CreateThread(nullptr, 0, Finder, nullptr, 0, nullptr);
    g_status = "looking for the player car";
    return true;
}

CMOD_EXPORT void CModTick() {
    static bool f8 = false, f9 = false;
    bool k8 = (GetAsyncKeyState(VK_F8) & 0x8000) != 0, k9 = (GetAsyncKeyState(VK_F9) & 0x8000) != 0;
    if (k8 && !f8) { g_enabled = !g_enabled; LOG(CMOD_INFO, "AI driver %s", g_enabled ? "ON" : "OFF"); }
    if (k9 && !f9) g_resetReq = true;
    f8 = k8; f9 = k9;
    // scripted control: cmods\acrl_driver.cmd containing "on", "off" or "reset" (consumed once)
    static ULONGLONG last = 0;
    if (GetTickCount64() - last > 500) {
        last = GetTickCount64();
        static std::wstring cmdPath = ModDir() + (GetFileAttributesW((ModDir() + L"acrl_actor.bin").c_str()) == INVALID_FILE_ATTRIBUTES ? L"..\\" : L"") + L"acrl_driver.cmd";
        if (FILE* f = _wfopen(cmdPath.c_str(), L"rb")) {
            char buf[64] = {}; fread(buf, 1, 63, f); fclose(f); DeleteFileW(cmdPath.c_str());
            if (strstr(buf, "reset")) g_resetReq = true;
            if (strstr(buf, "off")) g_enabled = false; else if (strstr(buf, "on")) g_enabled = true;
            LOG(CMOD_INFO, "command file: %s -> AI driver %s", buf, g_enabled ? "ON" : "OFF");
        }
    }
}

CMOD_EXPORT void CModDrawUI(bool menuOpen) {
    if (!CModImGuiAttach(g_api)) return;
    ImGui::SetNextWindowPos(ImVec2(20, 300), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.6f);
    ImGuiWindowFlags fl = menuOpen ? 0 : (ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::Begin("ACRL Driver", nullptr, fl | ImGuiWindowFlags_AlwaysAutoResize);
    bool en = g_enabled.load();
    if (ImGui::Checkbox("AI driver (F8)", &en)) g_enabled = en;
    ImGui::SameLine();
    if (ImGui::Button("Reset to start (F9)")) g_resetReq = true;
    bool as = g_autoShift.load();
    if (menuOpen && ImGui::Checkbox("Mod shifts gears (only if AC auto-shift is off)", &as)) g_autoShift = as;
    ImGui::Text("%s", g_status.c_str());
    ImGui::Separator();
    ImGui::Text("Speed %6.1f km/h   gear %d", g_speedKmh, g_gear - 1);
    ImGui::Text("Run   %7.2f s %s", g_runT, g_running ? "(running)" : g_finished ? "(finished)" : "");
    ImGui::Text("Last  %7.2f s   best %7.2f s   finished %d   crashed %d", g_lastRun, g_bestRun, g_runs, g_crashes);
    if (g_lastEvent[0]) ImGui::Text("%s", g_lastEvent);
    ImGui::Text("Progress %5.1f %%  surface %d%d%d%d", g_spl * 100,
                (g_valid >> 0) & 1, (g_valid >> 1) & 1, (g_valid >> 2) & 1, (g_valid >> 3) & 1);
    ImGui::Text("steer %+.2f  gas %.2f  brake %.2f", g_act[0], g_act[1], g_act[2]);
    if (menuOpen) ImGui::Text("ticks %d  sim %.1f s  dt %.4f  provider %p", g_ticks, g_simT, g_dtSeen, g_provider.load());
    ImGui::End();
}

CMOD_EXPORT void CModShutdown() {
    g_enabled = false;
    g_quit = true;
    if (g_thread) { WaitForSingleObject(g_thread, 5000); CloseHandle(g_thread); }
    // put the original vtable back; calls already inside DetAcquire finish within a physics step
    if (void* prov = g_provider.load()) if (g_myVt && Rd<void**>(prov, 0) == g_myVt) InterlockedExchangePointer((void**)prov, g_provOrigVt);
    g_car = nullptr; g_provider = nullptr;
    Sleep(50);
}
