"""Live test of the loader's lock-step, collision, surface and time-scale features.

Run with AC (loader injected) in a session. It creates cmod.ACRL.SimState.v1 with the
40-byte layout from loader/acrl_protocol.h (AcrlSimState), so do NOT run it while the
trainer is attached to the loader.

  python tools/acrl_lockstep_test.py realtime            # physics rate without lock-step
  python tools/acrl_lockstep_test.py lockstep [--steps 6 --seconds 20 --cars 79]
  python tools/acrl_lockstep_test.py hold                # holds 3 s, checks no catch-up burst
  python tools/acrl_lockstep_test.py timescale --scale 2
  python tools/acrl_lockstep_test.py collide             # car-car overlap with collisions on/off
  python tools/acrl_lockstep_test.py crash               # drives car 1 into the scenery: depth + counter + surface mask
"""
import argparse
import ctypes
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vulkan-game" / "src"))
from acrl import protocol as P  # noqa: E402

PREFIX = "cmod.ACRL."
MAGIC = 0x534C4341
F_LOCKSTEP, F_HOLDING, F_NOCOLL, F_TSCALE, F_TIMEDOUT = 1, 2, 4, 8, 16


class AcrlSimState(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ("pause", ctypes.c_bool), ("restart_session", ctypes.c_bool), ("disable_collisions", ctypes.c_bool),
        ("extra_sleep_ms", ctypes.c_uint8), ("time_scale", ctypes.c_float),
        ("magic", ctypes.c_uint32), ("steps_per_request", ctypes.c_uint32),
        ("request_seq", ctypes.c_uint32), ("done_seq", ctypes.c_uint32),
        ("physics_steps", ctypes.c_uint64), ("hold_timeout_ms", ctypes.c_uint32),
        ("loader_flags", ctypes.c_uint32),
    ]


assert ctypes.sizeof(AcrlSimState) == 40

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.OpenEventW.restype = ctypes.c_void_p
k32.OpenEventW.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_wchar_p]
k32.SetEvent.argtypes = [ctypes.c_void_p]
k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
EVENT_ALL = 0x1F0003


def open_cars(limit=128):
    cars = {}
    for i in range(limit):
        try:
            cars[i] = P.SharedMemory(f"{PREFIX}Car{i}.v0", P.CAR_DATA_SIZE, P.CaiCarData, create=False)
        except FileNotFoundError:
            pass
    return cars


def sim_state():
    m = P.SharedMemory(f"{PREFIX}SimState.v1", ctypes.sizeof(AcrlSimState), AcrlSimState, create=True)
    s = m.struct
    s.time_scale = 1.0
    return m, s


def wait_attached(s, what, cond, timeout=5.0):
    t0 = time.perf_counter()
    while not cond():
        if time.perf_counter() - t0 > timeout:
            raise SystemExit(f"timed out waiting for {what} (loader_flags={s.loader_flags:#x})")
        time.sleep(0.01)


class Stepper:
    """The trainer side of the lock-step protocol."""

    def __init__(self, s, steps):
        self.s = s
        self.ev_req = k32.OpenEventW(EVENT_ALL, False, PREFIX + "StepRequest")
        self.ev_done = k32.OpenEventW(EVENT_ALL, False, PREFIX + "StepDone")
        s.steps_per_request = steps
        s.hold_timeout_ms = 10000
        s.magic = MAGIC
        # the loader re-opens SimState every 2 s, then acks the current seq
        wait_attached(s, "lock-step", lambda: s.loader_flags & F_LOCKSTEP, timeout=6)

    def step(self):
        s = self.s
        s.request_seq = (s.request_seq + 1) & 0xFFFFFFFF
        if self.ev_req:
            k32.SetEvent(self.ev_req)
        target = s.request_seq
        spins = 0
        while s.done_seq != target:
            spins += 1
            if spins > 200 and self.ev_done:
                k32.WaitForSingleObject(self.ev_done, 1)
            if spins > 200000:
                raise SystemExit(f"no ack for seq {target} (done {s.done_seq}, flags {s.loader_flags:#x})")

    def close(self):
        self.s.magic = 0


def speed(c):
    return c.speed_kmh


def cmd_realtime(a):
    cars = open_cars()
    m, s = sim_state()
    c0 = cars[min(cars)].struct
    p0, t0 = c0.packet_id, time.perf_counter()
    time.sleep(a.seconds)
    p1, t1 = c0.packet_id, time.perf_counter()
    hz = (p1 - p0) / (t1 - t0)
    print(f"{len(cars)} cars, real-time mode: {hz:.1f} physics steps/s = {hz * 0.003:.2f}x real time "
          f"= {hz / 5.55:.1f} equivalent 60 Hz control ticks/s")


def cmd_lockstep(a):
    cars = open_cars()
    m, s = sim_state()
    ids = sorted(cars)[: a.cars]
    st = Stepper(s, a.steps)
    c0 = cars[ids[0]].struct
    bad = 0
    n = 0
    t0 = time.perf_counter()
    ps0 = s.physics_steps
    pk = c0.packet_id
    while time.perf_counter() - t0 < a.seconds:
        # trainer-like work: read every car (copy the struct), as the env does
        for i in ids:
            _ = bytes(cars[i].struct)
        before = s.physics_steps
        st.step()
        n += 1
        d = s.physics_steps - before
        pd = c0.packet_id - pk
        pk = c0.packet_id
        if d != a.steps or pd != a.steps:
            bad += 1
            if bad <= 5:
                print(f"  request {n}: physics_steps +{d}, car packet +{pd} (expected {a.steps})")
    dt = time.perf_counter() - t0
    steps = s.physics_steps - ps0
    st.close()
    print(f"lock-step, {len(ids)} cars read per tick, {a.steps} physics steps per request:")
    print(f"  {n / dt:.1f} requests/s (env ticks/s), {steps / dt:.0f} physics steps/s = {steps * 0.003 / dt:.2f}x real time; "
          f"{bad} requests with a wrong step count")


def cmd_hold(a):
    cars = open_cars()
    m, s = sim_state()
    st = Stepper(s, 6)
    c0 = cars[min(cars)].struct
    for _ in range(50):
        st.step()
    p = c0.packet_id
    ps = s.physics_steps
    print(f"holding 3 s ... (flags {s.loader_flags:#x})")
    time.sleep(3)
    print(f"  during hold: car packet +{c0.packet_id - p}, physics_steps +{s.physics_steps - ps} (expected 0), holding={bool(s.loader_flags & F_HOLDING)}")
    st.step()
    print(f"  first request after hold: physics_steps +{s.physics_steps - ps} (expected 6, no catch-up)")
    time.sleep(0.5)
    print(f"  0.5 s later without requests: physics_steps +{s.physics_steps - ps} (expected 6)")
    st.close()
    time.sleep(0.5)
    p = c0.packet_id
    time.sleep(1)
    print(f"  lock-step released: car packet +{c0.packet_id - p} in 1 s (real time again), flags {s.loader_flags:#x}")


def cmd_timescale(a):
    cars = open_cars()
    m, s = sim_state()
    c0 = cars[min(cars)].struct
    rates = {}
    for ts in (1.0, a.scale, 1.0):
        s.time_scale = ts
        time.sleep(2.5)  # loader picks the mapping up within 2 s
        p0, t0 = c0.packet_id, time.perf_counter()
        time.sleep(a.seconds)
        hz = (c0.packet_id - p0) / (time.perf_counter() - t0)
        print(f"time_scale {ts:.2f}: {hz:.0f} physics steps/s = {hz * 0.003:.2f}x real time (flags {s.loader_flags:#x})")
        rates[ts] = hz


def controls(i, create=True):
    return P.SharedMemory(f"{PREFIX}CarControls{i}.v0", P.CAR_CONTROLS_SIZE if hasattr(P, "CAR_CONTROLS_SIZE") else 72,
                          P.CaiCarControls, create=create)


def teleport(ctl, pos, look):
    ctl.teleport_pos.x, ctl.teleport_pos.y, ctl.teleport_pos.z = pos
    ctl.teleport_dir.x, ctl.teleport_dir.y, ctl.teleport_dir.z = look
    ctl.teleport_to = 2


def drive_setup(ctl):
    ctl.autoshift_active = True
    ctl.autoclutch_on_start = True
    ctl.autoclutch_on_change = True
    ctl.autoblip_active = True


def cmd_collide(a):
    cars = open_cars()
    m, s = sim_state()
    ia, ib = 1, 2
    ca, cb = controls(ia), controls(ib)
    for c in (ca, cb):
        drive_setup(c.struct)
        c.struct.gas = 0; c.struct.brake = 1; c.struct.steer = 0
    time.sleep(2.5)  # loader attaches controls every 2 s
    A = cars[ia].struct
    base = (A.position.x, A.position.y + 0.5, A.position.z)
    look = (A.look.x, A.look.y, A.look.z)
    for disable in (False, True):
        s.disable_collisions = disable
        time.sleep(2.5)
        # car B 1.0 m ahead of car A along its heading: the bodies overlap by ~3 m
        pb = (base[0] + look[0] * 1.0, base[1], base[2] + look[2] * 1.0)
        teleport(ca.struct, base, look); teleport(cb.struct, pb, look)
        time.sleep(0.15)
        ca.struct.teleport_to = 0; cb.struct.teleport_to = 0
        c0a, c0b = A.collision_counter, cars[ib].struct.collision_counter
        t0 = time.perf_counter()
        sep = vmax = 0.0
        while time.perf_counter() - t0 < 2.0:
            B = cars[ib].struct
            d = math.dist((A.position.x, A.position.z), (B.position.x, B.position.z))
            sep = max(sep, d)
            vmax = max(vmax, A.speed_kmh, B.speed_kmh)
            time.sleep(0.01)
        print(f"disable_collisions={disable}: overlap start 1.0 m apart -> max separation {sep:.2f} m, max speed {vmax:.1f} km/h, "
              f"collision_counter +{A.collision_counter - c0a}/+{cars[ib].struct.collision_counter - c0b}, "
              f"depth {A.collision_depth:.3f}/{cars[ib].struct.collision_depth:.3f}, flags {s.loader_flags:#x}")
    ca.close(); cb.close()


def cmd_crash(a):
    cars = open_cars()
    m, s = sim_state()
    s.disable_collisions = True
    i = 1
    c = controls(i)
    drive_setup(c.struct)
    time.sleep(2.5)
    C = cars[i].struct
    look = (C.look.x, C.look.y, C.look.z)
    # turn 90 degrees right off the AI line and floor it: it leaves the road and hits whatever is there
    side = (-look[2], 0.0, look[0])
    c.struct.gas = 1.0; c.struct.brake = 0; c.struct.steer = 0
    pos = (C.position.x, C.position.y + 0.3, C.position.z)
    teleport(c.struct, pos, side)
    time.sleep(0.1)
    c.struct.teleport_to = 0
    cnt0 = C.collision_counter
    t0 = time.perf_counter()
    last = None
    masks = {}
    while time.perf_counter() - t0 < a.seconds:
        row = (C.wheels_valid_surface, C.collision_counter - cnt0, round(C.collision_depth, 3))
        masks[C.wheels_valid_surface] = masks.get(C.wheels_valid_surface, 0) + 1
        if row != last:
            print(f"  t={time.perf_counter() - t0:5.2f}s {C.speed_kmh:6.1f} km/h valid_mask={C.wheels_valid_surface:04b} "
                  f"contacts={row[1]} depth={C.collision_depth:.3f} pos=({C.position.x:.1f},{C.position.z:.1f})")
            last = row
        time.sleep(0.005)
    others = [cars[j].struct.wheels_valid_surface for j in cars if j != i]
    print(f"mask histogram for car {i}: { {f'{k:04b}': v for k, v in masks.items()} }")
    print(f"other cars (AI on the road): {sum(m == 15 for m in others)}/{len(others)} have all 4 wheels valid")
    c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["realtime", "lockstep", "hold", "timescale", "collide", "crash"])
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--cars", type=int, default=128)
    ap.add_argument("--scale", type=float, default=2.0)
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
