// Byte-exact copies of the structs in vulkan-game/src/acrl/protocol.py (CSP Custom AI layout).
// The loader publishes these under its own name prefix so the trainer only changes NAME_PREFIX.
#pragma once
#include <cstdint>
#include <cstddef>

#define ACRL_PREFIX L"cmod.ACRL."

#pragma pack(push, 4)
struct AVec3 { float x, y, z; };

struct CaiWheelData {           // 120 bytes
    AVec3 position, contact_point, contact_normal, look, side, velocity;
    float slip_ratio, load, pressure, angular_velocity, wear, dirty_level, core_temperature,
          camber_rad, disc_temperature, slip, slip_angle_deg, nd_slip;
};

struct CaiCarData {             // 672 bytes, published at physics rate
    int32_t packet_id;
    float gas, brake, clutch, steer, handbrake, fuel;
    int32_t gear;
    float rpm, speed_kmh;
    AVec3 velocity, acc_g, look, up, position, local_velocity, local_angular_velocity;
    float cg_height;
    float car_damage[5];
    CaiWheelData wheels[4];
    float turbo_boost, final_ff, final_pure_ff;
    bool pit_limiter, abs_in_action, traction_control_in_action;
    uint32_t lap_time_ms, best_lap_time_ms;
    float drivetrain_torque, spline_position, collision_depth;
    uint32_t collision_counter, wheels_valid_surface;
};

struct CaiCarControls {         // 72 bytes, written by the trainer
    float gas, brake, clutch, steer, handbrake;
    bool gear_up, gear_dn, drs, kers, brake_balance_up, brake_balance_dn, abs_up, abs_dn,
         tc_up, tc_dn, turbo_up, turbo_dn, engine_brake_up, engine_brake_dn,
         mguk_delivery_up, mguk_delivery_dn, mguk_recovery_up, mguk_recovery_dn;
    uint8_t mguh_mode;
    bool headlights;
    uint8_t teleport_to;
    bool autoclutch_on_start, autoclutch_on_change, autoblip_active;
    AVec3 teleport_pos, teleport_dir;
    bool autoshift_active;
};

struct CaiSimControlV1 {        // 8 bytes, written by the trainer
    bool pause, restart_session, disable_collisions;
    uint8_t extra_sleep_ms;
    float time_scale;
};

// Optional lock-step extension, appended to SimState.v1 (bytes 8..39). A trainer that
// creates the old 8-byte mapping never sees it: the loader maps 40 bytes when it can and
// falls back to 8. Lock-step is off until `magic` == ACRL_LOCKSTEP_MAGIC.
//
// Trainer, per control tick:
//   1. write every car's CarControls
//   2. request_seq += 1            (optionally SetEvent("cmod.ACRL.StepRequest"))
//   3. wait until done_seq == request_seq (optionally wait on "cmod.ACRL.StepDone")
//   4. read the cars: they now show the state after exactly steps_per_request physics steps
// The loader holds the physics thread between requests (no catch-up afterwards). If no
// request arrives for hold_timeout_ms (0 = 10 s) it releases the game to real time and
// re-enters lock-step on the next request_seq change.
#define ACRL_LOCKSTEP_MAGIC 0x534C4341u   // "ACLS"
struct AcrlSimState {           // 40 bytes
    CaiSimControlV1 v1;         // 0
    uint32_t magic;             // 8   trainer: ACRL_LOCKSTEP_MAGIC = lock-step on
    uint32_t steps_per_request; // 12  trainer: physics steps (3 ms each) per request, >= 1
    uint32_t request_seq;       // 16  trainer: increment to release the next batch
    uint32_t done_seq;          // 20  loader: = request_seq once the batch ran and all cars were published
    uint64_t physics_steps;     // 24  loader: physics steps since the loader started
    uint32_t hold_timeout_ms;   // 32  trainer: 0 = 10000
    uint32_t loader_flags;      // 36  loader: ACRL_FLAG_*
};
#define ACRL_FLAG_LOCKSTEP      1u   // lock-step active
#define ACRL_FLAG_HOLDING       2u   // physics thread is waiting for a request
#define ACRL_FLAG_NO_CAR_COLL   4u   // car-to-car contacts are being dropped
#define ACRL_FLAG_TIME_SCALE    8u   // time_scale != 1 applied (real-time mode only)
#define ACRL_FLAG_TIMED_OUT    16u   // last hold hit hold_timeout_ms
#pragma pack(pop)

static_assert(sizeof(AVec3) == 12);
static_assert(sizeof(CaiWheelData) == 120);
static_assert(sizeof(CaiCarData) == 672);
static_assert(sizeof(CaiCarControls) == 72);
static_assert(sizeof(CaiSimControlV1) == 8);
static_assert(sizeof(AcrlSimState) == 40);
static_assert(offsetof(AcrlSimState, request_seq) == 16);
static_assert(offsetof(AcrlSimState, physics_steps) == 24);
static_assert(offsetof(CaiCarData, gear) == 28);
static_assert(offsetof(CaiCarData, speed_kmh) == 36);
static_assert(offsetof(CaiCarData, look) == 64);
static_assert(offsetof(CaiCarData, position) == 88);
static_assert(offsetof(CaiCarData, local_velocity) == 100);
static_assert(offsetof(CaiCarData, local_angular_velocity) == 112);
static_assert(offsetof(CaiCarData, cg_height) == 124);
static_assert(offsetof(CaiCarData, wheels) == 148);
static_assert(offsetof(CaiCarData, turbo_boost) == 628);
static_assert(offsetof(CaiCarData, lap_time_ms) == 644);
static_assert(offsetof(CaiCarData, spline_position) == 656);
static_assert(offsetof(CaiCarData, collision_depth) == 660);
static_assert(offsetof(CaiCarData, collision_counter) == 664);
static_assert(offsetof(CaiCarData, wheels_valid_surface) == 668);
static_assert(offsetof(CaiCarControls, steer) == 12);
static_assert(offsetof(CaiCarControls, teleport_to) == 40);
static_assert(offsetof(CaiCarControls, teleport_pos) == 44);
static_assert(offsetof(CaiCarControls, teleport_dir) == 56);
static_assert(offsetof(CaiCarControls, autoshift_active) == 68);
