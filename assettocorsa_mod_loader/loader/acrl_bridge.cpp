// ACRL bridge: publishes every car's state and accepts per-car controls through named
// shared memory, using the same layouts as CSP Custom AI (see acrl_protocol.h).
//
//   cmod.ACRL.Car{i}.v0          CaiCarData      loader -> trainer, every physics step
//   cmod.ACRL.CarControls{i}.v0  CaiCarControls  trainer -> loader (created by the trainer)
//   cmod.ACRL.SimState.v1        CaiSimControlV1 trainer -> loader (created by the trainer)
//
// Game hooks (acs.exe build 5A55E7A8 only; offsets in re/FINDINGS.md):
//   SharedMemoryWriter update  +0x186ef0  physics thread, once per step -> publish + teleport
//   AIDriver::acquireControls  +0x29baa0  per AI car per step         -> override gas/brake/steer
//   dJointCreateContact        +0x33fee0  per ODE contact              -> collision depth/counter, drop car-car
//   dJointAttach               +0x33fe20  per joint                    -> leaves dropped car-car contacts unattached
// Lock-step and time_scale run inside the writer hook (see AfterStep).
#define NOMINMAX
#include <windows.h>
#include <intrin.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <filesystem>
#include "MinHook.h"
#include "log.h"
#include "acrl_protocol.h"
#include "acrl_bridge.h"

namespace fs = std::filesystem;
#define BLOG(lv, ...) Log::Write("acrl", lv, __VA_ARGS__)

// ------------------------------------------------------------------ build + offsets
static constexpr uint32_t kStamp = 0x5A55E7A8, kImageSize = 0x015E1000;
namespace rva {
    constexpr uintptr_t writerUpdate = 0x186ef0, aiAcquire = 0x29baa0;
    constexpr uintptr_t jointCreateContact = 0x33fee0, jointAttach = 0x33fe20, clockMs = 0x238a30;
    constexpr uintptr_t stepDtMs = 0x4c80e8;     // double 3.0, added to the accumulator per step
    constexpr uintptr_t setRotation = 0x270040, forcePosition = 0x26fe10, setPause = 0x19e6d0;
    constexpr uintptr_t getVelocity = 0x272940, getLocalVel = 0x270d20, getLocalAngVel = 0x270cf0;
    constexpr uintptr_t engineRpm = 0x266b80;
}
static const uint8_t kPro_writer[]  = { 0x40,0x55,0x53,0x48,0x8D,0xAC,0x24,0x78,0xFD,0xFF,0xFF,0x48,0x81,0xEC,0x88,0x03 };
static const uint8_t kPro_ai[]      = { 0x48,0x8B,0xC4,0x55,0x56,0x41,0x56,0x48,0x8D,0x68,0xC8,0x48,0x81,0xEC,0x20,0x01 };
static const uint8_t kPro_jcreate[] = { 0x40,0x53,0x48,0x83,0xEC,0x20,0x49,0x8B,0xD8,0xE8,0x92,0xE5,0xFF,0xFF,0x0F,0x10 };
static const uint8_t kPro_jattach[] = { 0x48,0x89,0x5C,0x24,0x08,0x48,0x89,0x74,0x24,0x10,0x57,0x48,0x83,0xEC,0x20,0x48 };

namespace off {
    constexpr size_t writerSim = 0x58;
    constexpr size_t simAvBegin = 0x208, simAvEnd = 0x210;
    constexpr size_t avCar = 0x1168;
    // physics loop object (FUN_140123150): sim+0x1b8 -> +0x340
    constexpr size_t simPhysOwner = 0x1b8, physLoop = 0x340;
    constexpr size_t plTimeMul = 0x28, plQuit = 0x38, plAccum = 0x40, plEngine = 0x50;
    // tyre -> current surface (FUN_1402c0580 / FUN_140264760 read car+0xf38+i*0x858); surface+0xa0 = IS_VALID_TRACK
    constexpr size_t tSurface = 0x410, surfValid = 0xa0;
    // ODE 0.13.1 (dGeomGetBody / dBodyGetData accessors at +0x3444d0 / +0x33f4e0)
    constexpr size_t geomBody = 0x18, bodyData = 0x28, contactStride = 0x40, contactDepth = 0x20;
    constexpr size_t aiCar = 0x1a8;
    constexpr size_t ctlGas = 0x24, ctlBrake = 0x28, ctlSteer = 0x2c;
    constexpr size_t gas = 0x164, brake = 0x168, steer = 0x16c, clutch = 0x170;
    constexpr size_t accG = 0x1e8, turbo = 0x530, pitLim = 0xaa9, gear = 0x894;
    constexpr size_t body = 0x118, engine = 0x310, fuel = 0x3db8, damage = 0x3de0, damage4 = 0x3df0;
    constexpr size_t speedMs = 0x3e90;
    constexpr size_t tyre0 = 0xb28, tyreStride = 0x858, discTemp = 0x2cb8, discStride = 0x90;
    // tyre-relative
    constexpr size_t tLoad = 0x2ec, tCamber = 0x2f0, tSlipAngle = 0x2f4, tSlipRatio = 0x2f8, tAngVel = 0x2fc,
                     tNdSlip = 0x314, tDirty = 0x328, tPressure = 0x348, tContact = 0x3f4, tNormal = 0x400,
                     tCoreTemp = 0x45c, tHeading = 0x594;
}

using WriterFn = void(__fastcall*)(void*);
using AcquireFn = void(__fastcall*)(void*, void*, float);
using JointCreateFn = void*(__fastcall*)(void*, void*, const uint8_t*);
using JointAttachFn = void(__fastcall*)(void*, void*, void*);
using Vec3OutFn = void*(__fastcall*)(void*, void*);
using RpmFn = float(__fastcall*)(void*);
using RotFn = void(__fastcall*)(void*, const float*);
using PosFn = void(__fastcall*)(void*, const float*, uint64_t, uint64_t);
using PauseFn = void(__fastcall*)(void*, uint8_t);
using MatFn = float*(__fastcall*)(void*, void*, int);

static uint8_t* g_base;
static WriterFn oWriter; static AcquireFn oAcquire; static JointCreateFn oJointCreate; static JointAttachFn oJointAttach;
static bool g_ok = false;

// ------------------------------------------------------------------ safe memory
static bool Readable(const void* p, size_t n) {
    MEMORY_BASIC_INFORMATION mbi;
    if (!p || !VirtualQuery(p, &mbi, sizeof(mbi))) return false;
    if (mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD))) return false;
    return (const uint8_t*)p + n <= (const uint8_t*)mbi.BaseAddress + mbi.RegionSize;
}
template <class T> static T Rd(const void* b, size_t o, T def = T{}) {
    T v = def;
    if (Readable((const uint8_t*)b + o, sizeof(T))) memcpy(&v, (const uint8_t*)b + o, sizeof(T));
    return v;
}

// ------------------------------------------------------------------ shared memory
struct Shm {
    HANDLE h = nullptr; void* p = nullptr;
    bool Create(const std::wstring& name, size_t size) {
        h = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, (DWORD)size, name.c_str());
        if (!h) return false;
        p = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, size);
        return p != nullptr;
    }
    bool Open(const std::wstring& name, size_t size) {
        h = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, name.c_str());
        if (!h) return false;
        p = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, size);
        if (!p) { CloseHandle(h); h = nullptr; }
        return p != nullptr;
    }
    void Close() { if (p) UnmapViewOfFile(p); if (h) CloseHandle(h); p = nullptr; h = nullptr; }
};

static constexpr int kMaxCars = 128;
struct CarSlot {
    void* avatar = nullptr; void* car = nullptr; void* rigid = nullptr;
    Shm data, controls;
    int32_t packet = 0;
    uint32_t collisions = 0;
    volatile float stepDepth = 0;     // deepest contact since the last publish
    volatile bool stepContact = false;
    float lastDepth = 0;              // held until the next contact (like CSP)
    bool controlled = false, teleporting = false, lookChecked = false;
    int splineIdx = -1;
};
static CarSlot g_slots[kMaxCars];
static volatile int g_nCars = 0;
static void* volatile g_sim = nullptr;
static Shm g_simState;
static bool g_simExt = false;        // the trainer's mapping is 40 bytes (lock-step fields present)
static bool g_paused = false;
static uint8_t* volatile g_phys = nullptr;   // physics loop object
static double g_dtMs = 3.0;
// lock-step / time scale / collisions (all touched from the physics thread only, except flags)
static bool g_lsActive = false, g_lsSuspended = false;
static uint32_t g_lsReq = 0, g_lsBudget = 0;
static uint64_t g_physSteps = 0;
static float g_timeScale = 1.f;
static volatile bool g_noCarColl = false;
static volatile uint64_t g_droppedCarPairs = 0, g_contactPairs = 0;
static HANDLE g_evReq = nullptr, g_evDone = nullptr;
static uint64_t g_holdWaits = 0; static double g_holdMs = 0;
static AcrlSimState* Ext() { return g_simExt ? (AcrlSimState*)g_simState.p : nullptr; }
static int g_lookSign = 1;           // flips if the matrix row turns out to point backwards
static uint64_t g_steps = 0;

// ------------------------------------------------------------------ AI line (for spline position)
struct LinePt { float x, z, wl, wr, s; };
static std::vector<LinePt> g_line;
static float g_lineLen = 1;
static std::wstring g_lineTrack;

static void LoadLine() {
    HANDLE h = OpenFileMappingW(FILE_MAP_READ, FALSE, L"Local\\acpmf_static");
    if (!h) return;
    auto* p = (const uint8_t*)MapViewOfFile(h, FILE_MAP_READ, 0, 0, 0);
    if (!p) { CloseHandle(h); return; }
    // SPageFileStatic: smVersion[15], acVersion[15], numberOfSessions, numCars, carModel[33], track[33]
    std::wstring track((const wchar_t*)(p + 60 + 8 + 66));
    UnmapViewOfFile(p); CloseHandle(h);
    if (track.empty() || track == g_lineTrack) return;
    g_lineTrack = track;

    wchar_t exe[MAX_PATH]; GetModuleFileNameW(nullptr, exe, MAX_PATH);
    fs::path base = fs::path(exe).parent_path() / L"content" / L"tracks" / track;
    std::vector<fs::path> cands; std::error_code ec;
    if (fs::exists(base / L"ai" / L"fast_lane.ai", ec)) cands.push_back(base / L"ai" / L"fast_lane.ai");
    for (auto& d : fs::directory_iterator(base, ec))
        if (d.is_directory() && fs::exists(d.path() / L"ai" / L"fast_lane.ai", ec)) cands.push_back(d.path() / L"ai" / L"fast_lane.ai");

    // pick the layout closest to car 0
    float carX = 0, carZ = 0; bool haveCar = false;
    if (g_nCars > 0 && g_slots[0].data.p) { auto* d = (CaiCarData*)g_slots[0].data.p; carX = d->position.x; carZ = d->position.z; haveCar = true; }
    float best = 1e30f;
    for (auto& c : cands) {
        FILE* f = _wfopen(c.c_str(), L"rb"); if (!f) continue;
        int hdr[4]{}; std::vector<LinePt> pts;
        if (fread(hdr, 4, 4, f) == 4 && hdr[0] == 7 && hdr[1] > 10 && hdr[1] < 200000) {
            int n = hdr[1]; std::vector<float> a((size_t)n * 5), e((size_t)n * 18); int ec2 = 0;
            if (fread(a.data(), 20, n, f) == (size_t)n && fread(&ec2, 4, 1, f) == 1 && ec2 == n && fread(e.data(), 72, n, f) == (size_t)n) {
                pts.resize(n);
                for (int i = 0; i < n; i++) pts[i] = { a[i * 5], a[i * 5 + 2], e[i * 18 + 5], e[i * 18 + 6], 0 };
            }
        }
        fclose(f);
        if (pts.empty()) { BLOG(CMOD_WARN, "Couldn't parse %ls", c.c_str()); continue; }
        float d = 1e30f;
        if (haveCar) for (auto& q : pts) d = std::min(d, (q.x - carX) * (q.x - carX) + (q.z - carZ) * (q.z - carZ));
        if (d < best || g_line.empty()) { best = d; g_line = std::move(pts); BLOG(CMOD_INFO, "AI line: %ls", c.c_str()); }
    }
    float s = 0;
    for (size_t i = 0; i < g_line.size(); i++) { if (i) s += std::hypot(g_line[i].x - g_line[i - 1].x, g_line[i].z - g_line[i - 1].z); g_line[i].s = s; }
    g_lineLen = std::max(1.f, s);
    if (g_line.empty()) BLOG(CMOD_WARN, "No ai/fast_lane.ai for track %ls: spline_position unavailable", track.c_str());
    else BLOG(CMOD_INFO, "AI line loaded: %zu points, %.0f m", g_line.size(), g_lineLen);
}

static int NearestLine(int hint, float x, float z) {
    int n = (int)g_line.size(), best = 0; float bd = 1e30f;
    auto test = [&](int i) { float d = (g_line[i].x - x) * (g_line[i].x - x) + (g_line[i].z - z) * (g_line[i].z - z); if (d < bd) { bd = d; best = i; } };
    if (hint < 0) for (int i = 0; i < n; i++) test(i);
    else for (int j = -40; j <= 160; j++) test(((hint + j) % n + n) % n);
    if (hint >= 0 && bd > 50 * 50) return NearestLine(-1, x, z);  // lost (teleport): full search
    return best;
}

// ------------------------------------------------------------------ publishing
static void PublishCar(int i, CarSlot& s) {
    uint8_t* car = (uint8_t*)s.car;
    auto* d = (CaiCarData*)s.data.p;
    CaiCarData c{};
    c.packet_id = ++s.packet;
    c.gas = Rd<float>(car, off::gas); c.brake = Rd<float>(car, off::brake);
    c.clutch = Rd<float>(car, off::clutch); c.steer = Rd<float>(car, off::steer);
    c.fuel = (float)Rd<double>(car, off::fuel);
    c.gear = Rd<int32_t>(car, off::gear);
    c.rpm = ((RpmFn)(g_base + rva::engineRpm))(car + off::engine);
    c.speed_kmh = Rd<float>(car, off::speedMs) * 3.6f;
    ((Vec3OutFn)(g_base + rva::getVelocity))(car, &c.velocity);
    ((Vec3OutFn)(g_base + rva::getLocalVel))(car, &c.local_velocity);
    ((Vec3OutFn)(g_base + rva::getLocalAngVel))(car, &c.local_angular_velocity);
    c.acc_g = Rd<AVec3>(car, off::accG);

    // world matrix from the rigid body: row 2 = forward, row 1 = up, row 3 = position
    void* body = Rd<void*>(car, off::body);
    alignas(16) float mbuf[32] = {};
    if (body) {
        void** vt = *(void***)body;
        float* m = ((MatFn)vt[0x48 / 8])(body, mbuf, 0);
        if (m) {
            c.look = { m[8] * g_lookSign, m[9] * g_lookSign, m[10] * g_lookSign };
            c.up = { m[4], m[5], m[6] };
            c.position = { m[12], m[13], m[14] };
        }
    }
    for (int k = 0; k < 4; k++) c.car_damage[k] = Rd<float>(car, off::damage + k * 4);
    c.car_damage[4] = Rd<float>(car, off::damage4);
    c.turbo_boost = Rd<float>(car, off::turbo);
    c.pit_limiter = Rd<uint8_t>(car, off::pitLim) != 0;

    uint32_t validMask = 0;
    for (int w = 0; w < 4; w++) {
        uint8_t* t = car + off::tyre0 + w * off::tyreStride;
        CaiWheelData& wd = c.wheels[w];
        wd.contact_point = Rd<AVec3>(t, off::tContact);
        wd.position = wd.contact_point;
        wd.contact_normal = Rd<AVec3>(t, off::tNormal);
        wd.look = Rd<AVec3>(t, off::tHeading);
        wd.slip_ratio = Rd<float>(t, off::tSlipRatio);
        wd.load = Rd<float>(t, off::tLoad);
        wd.pressure = Rd<float>(t, off::tPressure);
        wd.angular_velocity = Rd<float>(t, off::tAngVel);
        wd.dirty_level = Rd<float>(t, off::tDirty);
        wd.core_temperature = Rd<float>(t, off::tCoreTemp);
        wd.camber_rad = Rd<float>(t, off::tCamber);
        wd.disc_temperature = Rd<float>(car, off::discTemp + w * off::discStride);
        wd.nd_slip = Rd<float>(t, off::tNdSlip);
        wd.slip = wd.nd_slip;
        wd.slip_angle_deg = Rd<float>(t, off::tSlipAngle) * 57.2957795f;  // game stores radians (verified live)
        // The surface the tyre's ray last hit; IS_VALID_TRACK from surfaces.ini. No surface
        // (wheel in the air) counts as not valid.
        const uint8_t* surf = Rd<const uint8_t*>(t, off::tSurface);
        if (surf && Rd<uint8_t>(surf, off::surfValid)) validMask |= 1u << w;
    }

    if (!g_line.empty()) {
        s.splineIdx = NearestLine(s.splineIdx, c.position.x, c.position.z);
        c.spline_position = g_line[s.splineIdx].s / g_lineLen;
    }
    c.wheels_valid_surface = validMask;
    // One count per physics step that had a contact between this car's body and anything
    // (track, walls, other cars unless disabled); depth = deepest ODE contact in that step.
    if (s.stepContact) { s.collisions++; s.lastDepth = s.stepDepth; s.stepContact = false; s.stepDepth = 0; }
    c.collision_counter = s.collisions;
    c.collision_depth = s.lastDepth;

    memcpy(d, &c, sizeof(c));

    // one-time sanity check per car: forward vector should point along velocity
    if (!s.lookChecked && c.speed_kmh > 20) {
        float vl = std::sqrt(c.velocity.x * c.velocity.x + c.velocity.y * c.velocity.y + c.velocity.z * c.velocity.z) + 1e-6f;
        float dot = (c.look.x * c.velocity.x + c.look.y * c.velocity.y + c.look.z * c.velocity.z) / vl;
        s.lookChecked = true;
        BLOG(dot > 0.7f ? CMOD_INFO : CMOD_WARN, "car %d: look . velocity = %.2f (%s), speed %.0f km/h, spline %.3f, wheel0 slipAngle %.3f slipRatio %.3f ndSlip %.3f load %.0f",
             i, dot, dot > 0.7f ? "OK" : dot < -0.7f ? "BACKWARDS - flipping look for all cars" : "UNCLEAR",
             c.speed_kmh, c.spline_position, c.wheels[0].slip_angle_deg, c.wheels[0].slip_ratio, c.wheels[0].nd_slip, c.wheels[0].load);
        if (dot < -0.7f) { g_lookSign = -g_lookSign; for (auto& o : g_slots) o.lookChecked = false; }
    }
}

static void ApplyTeleport(int i, CarSlot& s) {
    if (!s.controls.p) return;
    auto* ctl = (const CaiCarControls*)s.controls.p;
    if (ctl->teleport_to != 2) { s.teleporting = false; return; }
    float dir[3] = { ctl->teleport_dir.x, ctl->teleport_dir.y, ctl->teleport_dir.z };
    float pos[3] = { ctl->teleport_pos.x, ctl->teleport_pos.y, ctl->teleport_pos.z };
    // The game's own "back to pits" passes the negated forward vector to setRotation.
    float neg[3] = { -dir[0] * g_lookSign, -dir[1] * g_lookSign, -dir[2] * g_lookSign };
    ((RotFn)(g_base + rva::setRotation))(s.car, neg);
    ((PosFn)(g_base + rva::forcePosition))(s.car, pos, 1, 0);
    if (!s.teleporting) BLOG(CMOD_INFO, "car %d teleported to (%.1f, %.1f, %.1f) dir (%.2f, %.2f, %.2f)", i, pos[0], pos[1], pos[2], dir[0], dir[1], dir[2]);
    s.teleporting = true;
}

// Re-open trainer-owned mappings every 2 s. Closing first means a mapping the trainer
// has dropped really disappears, so control returns to the built-in AI.
static void RefreshTrainerMappings(int n) {
    static ULONGLONG last = 0;
    ULONGLONG now = GetTickCount64();
    if (now - last < 2000) return;
    last = now;
    for (int i = 0; i < n; i++) {
        CarSlot& s = g_slots[i];
        s.controls.Close();
        bool have = s.controls.Open(ACRL_PREFIX L"CarControls" + std::to_wstring(i) + L".v0", sizeof(CaiCarControls));
        if (have != s.controlled) BLOG(CMOD_INFO, "car %d: trainer controls %s", i, have ? "ATTACHED (built-in AI overridden)" : "detached (built-in AI drives)");
        s.controlled = have;
    }
    // Never swap the mapping while lock-step is running: the trainer keeps it open anyway,
    // and the hold loop reads it.
    if (g_lsActive && g_simState.p) return;
    bool hadSim = g_simState.p != nullptr, hadExt = g_simExt;
    g_simState.Close();
    g_simExt = g_simState.Open(ACRL_PREFIX L"SimState.v1", sizeof(AcrlSimState));
    bool haveSim = g_simExt || g_simState.Open(ACRL_PREFIX L"SimState.v1", sizeof(CaiSimControlV1));
    if (haveSim != hadSim || g_simExt != hadExt)
        BLOG(CMOD_INFO, "SimState.v1 %s%s", haveSim ? "attached" : "detached",
             haveSim ? (g_simExt ? " (40 bytes: lock-step fields available)" : " (8 bytes: no lock-step)") : "");
    if (g_line.empty() || g_steps % 20000 == 0) LoadLine();
}

static void SimControls() {
    if (!g_simState.p || !g_sim) return;
    auto* sc = (const CaiSimControlV1*)g_simState.p;
    if (sc->pause != g_paused) {
        g_paused = sc->pause;
        ((PauseFn)(g_base + rva::setPause))(g_sim, g_paused ? 1 : 0);
        BLOG(CMOD_INFO, "pause -> %d", (int)g_paused);
    }
    if (sc->disable_collisions != g_noCarColl) {
        g_noCarColl = sc->disable_collisions;
        BLOG(CMOD_INFO, "car-to-car collisions %s", g_noCarColl ? "DISABLED" : "enabled");
    }
    float ts = (sc->time_scale > 0.01f && sc->time_scale < 100.f) ? sc->time_scale : 1.f;
    if (ts != g_timeScale) {
        BLOG(CMOD_INFO, "time_scale %.3f -> %.3f%s", g_timeScale, ts, g_lsActive ? " (ignored while lock-step is on)" : "");
        g_timeScale = ts;
    }
}

// ------------------------------------------------------------------ hooks
static int SehStep(void* writer);
static void AfterStep();
static void __fastcall HkWriter(void* writer) {
    oWriter(writer);
    SehStep(writer);
    __try { AfterStep(); } __except (EXCEPTION_EXECUTE_HANDLER) {}
}

static void Step(void* writer) {
    void* sim = Rd<void*>(writer, off::writerSim);
    if (!sim) return;
    g_sim = sim;
    if (uint8_t* owner = Rd<uint8_t*>(sim, off::simPhysOwner)) {
        uint8_t* pl = owner + off::physLoop;
        double mul = Rd<double>(pl, off::plTimeMul);
        if (pl != g_phys && mul > 0 && mul <= 100) {
            g_phys = pl;
            BLOG(CMOD_INFO, "physics loop %p: time multiplier %.2f, accumulator %.0f ms, engine %p, threaded %d",
                 pl, mul, Rd<double>(pl, off::plAccum), Rd<void*>(pl, off::plEngine), (int)Rd<uint8_t>(pl, 0));
        }
    }
    void** b =Rd<void**>(sim, off::simAvBegin); void** e = Rd<void**>(sim, off::simAvEnd);
    int n = (b && e > b) ? (int)std::min<ptrdiff_t>(e - b, kMaxCars) : 0;
    if (n != g_nCars) BLOG(CMOD_INFO, "cars in session: %d (was %d)", n, (int)g_nCars);
    g_steps++;

    for (int i = 0; i < n; i++) {
        CarSlot& s = g_slots[i];
        void* av = Rd<void*>(b, i * sizeof(void*));
        void* car = av ? Rd<void*>(av, off::avCar) : nullptr;
        if (car != s.car) {
            s.car = car; s.avatar = av; s.splineIdx = -1; s.lookChecked = false; s.collisions = 0;
            s.rigid = car ? Rd<void*>(car, off::body) : nullptr;
            if (car) BLOG(CMOD_INFO, "car %d: avatar %p car %p", i, av, car);
        }
        if (!car) continue;
        if (!s.data.p && !s.data.Create(ACRL_PREFIX L"Car" + std::to_wstring(i) + L".v0", sizeof(CaiCarData)))
            { BLOG(CMOD_ERROR, "car %d: couldn't create shared memory (%lu)", i, GetLastError()); continue; }
        PublishCar(i, s);
        ApplyTeleport(i, s);
    }
    g_nCars = n;
    RefreshTrainerMappings(n);
    SimControls();
}

static int SehStep(void* writer) {
    __try { Step(writer); return 0; }
    __except (EXCEPTION_EXECUTE_HANDLER) {
        static int n = 0;
        if (n++ < 5) BLOG(CMOD_ERROR, "exception 0x%08X in physics-step bridge (step %llu)", GetExceptionCode(), g_steps);
        return 1;
    }
}

static int IndexOfCar(void* car) {
    for (int i = 0; i < g_nCars; i++) if (g_slots[i].car == car) return i;
    return -1;
}

static void __fastcall HkAcquire(void* ai, void* out, float dt) {
    oAcquire(ai, out, dt);  // let the AI run (gearbox, clutch, retire logic)
    __try {
        int i = IndexOfCar(Rd<void*>(ai, off::aiCar));
        if (i < 0 || !g_slots[i].controlled || !g_slots[i].controls.p) return;
        auto* ctl = (const CaiCarControls*)g_slots[i].controls.p;
        uint8_t* o = (uint8_t*)out;
        *(float*)(o + off::ctlGas)   = std::clamp(ctl->gas, 0.f, 1.f);
        *(float*)(o + off::ctlBrake) = std::clamp(ctl->brake, 0.f, 1.f);
        *(float*)(o + off::ctlSteer) = std::clamp(ctl->steer, -1.f, 1.f);
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
}

// ---- contacts. CSP replaces AC's own near-callback (FUN_1402ccda0), so contacts are taken
// from ODE itself, which both AC and CSP go through (ODE 0.13.1 is linked into acs.exe):
//   dJointCreateContact(world, group, const dContact*)  +0x33fee0   dContact: surface 0x40, geom 0x40 (depth +0x20, g1 +0x28, g2 +0x30), fdir 0x10
//   dJointAttach(joint, body1, body2)                   +0x33fe20
// A car-vs-car contact joint is still created (the caller needs a joint) but attached to no
// body, so it has no effect.
static int CarOfBody(void* body) {
    if (!body) return -1;
    void* data = Rd<void*>(body, off::bodyData);
    if (!data) return -1;
    static thread_local int cache = 0;          // contacts come in runs for the same car
    int n = g_nCars;
    for (int k = 0; k < n; k++) {
        int i = (cache + k) % n;
        const CarSlot& s = g_slots[i];
        if (data == s.car || data == s.rigid || data == s.avatar) { cache = i; return i; }
    }
    return -1;
}

static volatile uint64_t g_jointCreates = 0, g_attaches = 0;

// Every contact joint carries its dContact at joint+0x90 (dJointCreateContact copies 0x90
// bytes there), so the geoms are at +0xf8 / +0x100 and the depth at +0xf0. Any ODE joint
// passes through dJointAttach; it is treated as a contact only if those geoms' bodies are
// exactly the bodies being attached. Returns true to drop the joint.
static bool OnContactJoint(const uint8_t* joint, void* b1, void* b2) {
    void* g1 = Rd<void*>(joint, 0xf8);
    void* g2 = Rd<void*>(joint, 0x100);
    if (!g1 || !g2 || !Readable(g1, 0x20) || !Readable(g2, 0x20)) return false;
    void* gb1 = Rd<void*>(g1, off::geomBody); void* gb2 = Rd<void*>(g2, off::geomBody);
    if (!((gb1 == b1 && gb2 == b2) || (gb1 == b2 && gb2 == b1))) return false;
    g_contactPairs++;
    int c1 = CarOfBody(b1), c2 = CarOfBody(b2);
    if (c1 < 0 && c2 < 0) return false;
    float depth = Rd<float>(joint, 0xf0);
    static bool logged = false;
    if (!logged) {
        logged = true;
        int ci = c1 >= 0 ? c1 : c2;
        void* d = Rd<void*>(c1 >= 0 ? b1 : b2, off::bodyData);
        BLOG(CMOD_INFO, "first car contact: car %d (body data = %s) vs %s, depth %.4f",
             ci, d == g_slots[ci].car ? "car" : d == g_slots[ci].rigid ? "rigid body" : "avatar",
             (c1 >= 0 && c2 >= 0) ? "car" : "world", depth);
    }
    if (g_noCarColl && c1 >= 0 && c2 >= 0 && c1 != c2) { g_droppedCarPairs++; return true; }
    for (int ci : { c1, c2 }) if (ci >= 0) {
        CarSlot& s = g_slots[ci];
        if (depth > s.stepDepth) s.stepDepth = depth;
        s.stepContact = true;
    }
    return false;
}

static void* __fastcall HkJointCreate(void* world, void* group, const uint8_t* contact) {
    g_jointCreates++;
    return oJointCreate(world, group, contact);
}

static void __fastcall HkJointAttach(void* joint, void* b1, void* b2) {
    g_attaches++;
    bool drop = false;
    __try { drop = joint && (b1 || b2) && OnContactJoint((const uint8_t*)joint, b1, b2); }
    __except (EXCEPTION_EXECUTE_HANDLER) {}
    if (drop) oJointAttach(joint, nullptr, nullptr);   // contact joint with no bodies: no effect
    else oJointAttach(joint, b1, b2);
}

// ---- lock-step / time scale. Runs in the SharedMemoryWriter hook, i.e. on the physics thread
// once per 3 ms step, right after every car was published. (CSP replaces AC's physics loop and
// step entry points, but keeps the loop object and calls the step-completed callbacks.)
// The loop is `while (accum < now) { accum += 3; step(); callbacks }`: lock-step blocks here
// until the trainer asks for the next batch, then rewinds the accumulator so the loop keeps
// stepping as fast as the CPU allows instead of waiting for the wall clock. Time scale: each
// step only consumes 3/scale ms of the accumulator.
using ClockFn = double(__fastcall*)();

static void Ack(AcrlSimState* x) {
    x->done_seq = g_lsReq;
    x->physics_steps = g_physSteps;
    if (g_evDone) SetEvent(g_evDone);
}

static bool HoldForRequest(AcrlSimState* x) {
    uint32_t timeout = x->hold_timeout_ms ? x->hold_timeout_ms : 10000;
    ULONGLONG t0 = GetTickCount64();
    LARGE_INTEGER q0, q1, f; QueryPerformanceCounter(&q0);
    _InterlockedOr((volatile long*)&x->loader_flags, ACRL_FLAG_HOLDING);
    bool ok = false;
    for (int spin = 0;; spin++) {
        uint32_t r = *(volatile uint32_t*)&x->request_seq;
        if (r != g_lsReq) { g_lsReq = r; ok = true; break; }
        if (x->magic != ACRL_LOCKSTEP_MAGIC || Rd<uint8_t>(g_phys, off::plQuit)) break;
        if (GetTickCount64() - t0 > timeout) {
            BLOG(CMOD_WARN, "lock-step: no request for %u ms, releasing the game to real time until the next request", timeout);
            g_lsSuspended = true;
            _InterlockedOr((volatile long*)&x->loader_flags, ACRL_FLAG_TIMED_OUT);
            break;
        }
        if (spin < 4000) _mm_pause();
        else if (g_evReq) WaitForSingleObject(g_evReq, 1);
        else Sleep(0);
    }
    _InterlockedAnd((volatile long*)&x->loader_flags, ~(long)ACRL_FLAG_HOLDING);
    QueryPerformanceCounter(&q1); QueryPerformanceFrequency(&f);
    g_holdWaits++; g_holdMs += (q1.QuadPart - q0.QuadPart) * 1000.0 / f.QuadPart;
    return ok;
}

static void LockstepOff(AcrlSimState* x, const char* why) {
    g_lsActive = false;
    if (x) _InterlockedAnd((volatile long*)&x->loader_flags, ~(long)(ACRL_FLAG_LOCKSTEP | ACRL_FLAG_HOLDING));
    BLOG(CMOD_INFO, "lock-step OFF (%s) after %llu physics steps: game back to real time", why, g_physSteps);
}

static void AfterStep() {
    g_physSteps++;
    uint8_t* pl = g_phys;
    AcrlSimState* x = Ext();
    if (!pl) return;
    bool want = x && x->magic == ACRL_LOCKSTEP_MAGIC;

    if (want && g_lsSuspended && *(volatile uint32_t*)&x->request_seq != g_lsReq) g_lsSuspended = false;
    if (want && !g_lsSuspended && !g_lsActive) {
        g_lsActive = true; g_lsBudget = 0; g_lsReq = x->request_seq;
        _InterlockedOr((volatile long*)&x->loader_flags, ACRL_FLAG_LOCKSTEP);
        _InterlockedAnd((volatile long*)&x->loader_flags, ~(long)ACRL_FLAG_TIMED_OUT);
        BLOG(CMOD_INFO, "lock-step ON: %u steps per request, request_seq %u", x->steps_per_request, g_lsReq);
    } else if (g_lsActive && (!want || g_lsSuspended)) {
        LockstepOff(x, !want ? "trainer cleared magic" : "hold timeout");
    }

    if (g_lsActive) {
        if (g_lsBudget > 0) g_lsBudget--;
        if (g_lsBudget == 0) {
            Ack(x);                              // this step is published: hand the batch over
            if (HoldForRequest(x)) g_lsBudget = std::max<uint32_t>(1, x->steps_per_request);
            else { LockstepOff(x, "released while holding"); return; }
        }
        // keep the step loop going regardless of the wall clock
        double now = ((ClockFn)(g_base + rva::clockMs))() * Rd<double>(pl, off::plTimeMul);
        *(double*)(pl + off::plAccum) = now - 2 * g_dtMs;
    } else if (g_timeScale != 1.f) {
        *(double*)(pl + off::plAccum) -= g_dtMs - g_dtMs / g_timeScale;
    }
    if (x) {
        uint32_t f = x->loader_flags;
        f = g_noCarColl ? (f | ACRL_FLAG_NO_CAR_COLL) : (f & ~ACRL_FLAG_NO_CAR_COLL);
        f = (!g_lsActive && g_timeScale != 1.f) ? (f | ACRL_FLAG_TIME_SCALE) : (f & ~ACRL_FLAG_TIME_SCALE);
        x->loader_flags = f;
        if (!g_lsActive) x->physics_steps = g_physSteps;
    }
}

// ------------------------------------------------------------------ install
static bool TargetOk(const char* name, uintptr_t r, const uint8_t* expect) {
    const uint8_t* p = g_base + r;
    if (memcmp(p, expect, 16) == 0) return true;
    char hex[64] = ""; for (int i = 0; i < 16; i++) sprintf_s(hex + i * 3, 4, "%02X ", p[i]);
    bool jump = p[0] == 0xE9 || (p[0] == 0xFF && p[1] == 0x25) || (p[0] == 0x48 && p[1] == 0xB8);
    BLOG(jump ? CMOD_WARN : CMOD_ERROR, "%s (+0x%llx) bytes %s- %s", name, (unsigned long long)r, hex,
         jump ? "already hooked by another tool (probably CSP), chaining on top" : "unexpected, NOT hooking");
    return jump;
}

static bool Hook(const char* name, uintptr_t r, const uint8_t* pro, void* det, void** orig) {
    if (!TargetOk(name, r, pro)) return false;
    MH_STATUS s = MH_CreateHook(g_base + r, det, orig);
    if (s == MH_OK) s = MH_EnableHook(g_base + r);
    BLOG(s == MH_OK ? CMOD_INFO : CMOD_ERROR, "hook %s at %p: %s", name, g_base + r, MH_StatusToString(s));
    return s == MH_OK;
}

void AcrlBridge::Install() {
    g_base = (uint8_t*)GetModuleHandleW(nullptr);
    auto nt = (IMAGE_NT_HEADERS64*)(g_base + ((IMAGE_DOS_HEADER*)g_base)->e_lfanew);
    BLOG(CMOD_INFO, "acs.exe stamp %08X size %08X (bridge built for %08X / %08X)",
         nt->FileHeader.TimeDateStamp, nt->OptionalHeader.SizeOfImage, kStamp, kImageSize);
    if (nt->FileHeader.TimeDateStamp != kStamp || nt->OptionalHeader.SizeOfImage != kImageSize) {
        BLOG(CMOD_ERROR, "Different acs.exe build - ACRL bridge disabled (offsets would be wrong)");
        return;
    }
    MH_STATUS st = MH_Initialize();
    if (st != MH_OK && st != MH_ERROR_ALREADY_INITIALIZED) { BLOG(CMOD_ERROR, "MinHook init failed"); return; }
    bool w = Hook("SharedMemoryWriter::update", rva::writerUpdate, kPro_writer, (void*)&HkWriter, (void**)&oWriter);
    bool a = Hook("AIDriver::acquireControls", rva::aiAcquire, kPro_ai, (void*)&HkAcquire, (void**)&oAcquire);
    bool c = Hook("dJointCreateContact", rva::jointCreateContact, kPro_jcreate, (void*)&HkJointCreate, (void**)&oJointCreate)
          && Hook("dJointAttach", rva::jointAttach, kPro_jattach, (void*)&HkJointAttach, (void**)&oJointAttach);
    bool s = w;
    g_dtMs = *(const double*)(g_base + rva::stepDtMs);
    g_evReq = CreateEventW(nullptr, FALSE, FALSE, ACRL_PREFIX L"StepRequest");
    g_evDone = CreateEventW(nullptr, FALSE, FALSE, ACRL_PREFIX L"StepDone");
    g_ok = w;
    BLOG(g_ok ? CMOD_INFO : CMOD_ERROR, "ACRL bridge %s: state %s, controls %s, contacts %s, lock-step/time_scale %s (step %.1f ms). Shared memory prefix: cmod.ACRL.",
         g_ok ? "running" : "NOT running", w ? "yes" : "no", a ? "yes" : "no", c ? "yes" : "no", s ? "yes" : "no", g_dtMs);
}

void AcrlBridge::Heartbeat() {
    static ULONGLONG last = 0; static uint64_t lastSteps = 0;
    ULONGLONG now = GetTickCount64();
    if (!g_ok || now - last < 30000) return;
    double hz = last ? (g_steps - lastSteps) * 1000.0 / (now - last) : 0;
    int ctl = 0; for (int i = 0; i < g_nCars; i++) ctl += g_slots[i].controlled;
    static uint64_t lastHoldN = 0; static double lastHoldMs = 0;
    uint64_t hn = g_holdWaits - lastHoldN; double hms = g_holdMs - lastHoldMs;
    BLOG(CMOD_INFO, "status: %d cars, %d trainer-controlled, physics %.0f Hz, sim state %s, AI line %s, lock-step %s (%llu holds, avg %.2f ms), car-car %s (%llu dropped of %llu car/world contacts; ODE joints: %llu contact-created, %llu attached)",
         (int)g_nCars, ctl, hz, g_simState.p ? (g_simExt ? "attached+ext" : "attached") : "none", g_line.empty() ? "missing" : "ok",
         g_lsActive ? "on" : "off", hn, hn ? hms / hn : 0.0, g_noCarColl ? "off" : "on",
         (unsigned long long)g_droppedCarPairs, (unsigned long long)g_contactPairs,
         (unsigned long long)g_jointCreates, (unsigned long long)g_attaches);
    last = now; lastSteps = g_steps; lastHoldN = g_holdWaits; lastHoldMs = g_holdMs;
}
