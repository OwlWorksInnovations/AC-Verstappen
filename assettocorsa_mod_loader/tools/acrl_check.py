"""Check the loader's ACRL bridge from outside the game, using the trainer's own protocol.py.

  python tools/acrl_check.py                 # read-only: list cars, sanity-check fields
  python tools/acrl_check.py --control 1     # also drive car 1 for a few seconds, then teleport it
"""
import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vulkan-game" / "src"))
from acrl import protocol as P  # noqa: E402

PREFIX = "cmod.ACRL."


def open_car(i):
    try:
        return P.SharedMemory(f"{PREFIX}Car{i}.v0", P.CAR_DATA_SIZE, P.CaiCarData, create=False)
    except FileNotFoundError:
        return None


def vlen(v):
    return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)


def check(cars):
    problems = 0
    for i, m in cars.items():
        c = m.struct
        p0 = c.packet_id
        time.sleep(0.05)
        moving = c.packet_id != p0
        look_ok = 0.9 < vlen(c.look) < 1.1
        up_ok = 0.9 < vlen(c.up) < 1.1
        dot = 0.0
        if c.speed_kmh > 20:
            vl = vlen(c.velocity) or 1
            dot = (c.look.x * c.velocity.x + c.look.y * c.velocity.y + c.look.z * c.velocity.z) / vl
        w = c.wheels[0]
        flags = []
        if not moving: flags.append("packet_id STUCK")
        if not look_ok: flags.append(f"|look|={vlen(c.look):.2f}")
        if not up_ok: flags.append(f"|up|={vlen(c.up):.2f}")
        if c.speed_kmh > 20 and dot < 0.7: flags.append(f"look.vel={dot:.2f}")
        if abs(c.speed_kmh / 3.6 - vlen(c.velocity)) > 2: flags.append("speed!=|velocity|")
        if not (0 <= c.spline_position <= 1): flags.append("spline out of range")
        if w.load <= 0 and c.speed_kmh > 1: flags.append("wheel load <= 0")
        problems += bool(flags)
        print(f"car {i:2d} pkt {c.packet_id:7d} {c.speed_kmh:6.1f} km/h gear {c.gear} rpm {c.rpm:6.0f} "
              f"pos ({c.position.x:7.1f},{c.position.y:6.1f},{c.position.z:7.1f}) spline {c.spline_position:.3f} "
              f"yaw {c.local_angular_velocity.y:+.2f} accG ({c.acc_g.x:+.2f},{c.acc_g.z:+.2f}) "
              f"w0 SA {w.slip_angle_deg:+.2f} SR {w.slip_ratio:+.3f} nd {w.nd_slip:.2f} load {w.load:5.0f} "
              f"valid {c.wheels_valid_surface:04b} coll {c.collision_counter}"
              + (f"   <-- {', '.join(flags)}" if flags else ""))
    return problems


def control_test(i):
    car = open_car(i)
    if not car:
        print(f"car {i} not published"); return
    ctl = P.SharedMemory(f"{PREFIX}CarControls{i}.v0", P.CONTROLS_SIZE, P.CaiCarControls, create=True)
    ctl.zero()
    c = ctl.struct
    c.autoshift_active = c.autoclutch_on_start = c.autoclutch_on_change = c.autoblip_active = True
    print(f"\n-- control test on car {i}: waiting up to 3 s for the bridge to attach (check loader.log)")
    start_pos = (car.struct.position.x, car.struct.position.y, car.struct.position.z)
    look = (car.struct.look.x, car.struct.look.y, car.struct.look.z)

    def phase(name, gas, brake, steer, secs):
        c.gas, c.brake, c.steer = gas, brake, steer
        t0 = time.time()
        while time.time() - t0 < secs:
            time.sleep(0.25)
        s = car.struct
        print(f"   {name:18s} -> applied gas {s.gas:.2f} brake {s.brake:.2f} steer {s.steer:+.1f}  "
              f"speed {s.speed_kmh:6.1f} km/h  yaw {s.local_angular_velocity.y:+.2f}")

    phase("attach + full brake", 0, 1, 0, 3.0)
    phase("gas 0.6", 0.6, 0, 0, 3.0)
    phase("brake", 0, 1, 0, 2.0)
    phase("gas 0.3 steer +0.5", 0.3, 0, 0.5, 2.0)
    phase("gas 0.3 steer -0.5", 0.3, 0, -0.5, 2.0)
    phase("brake", 0, 1, 0, 2.0)

    print("   teleport back to start, held 3 ticks")
    c.teleport_pos.x, c.teleport_pos.y, c.teleport_pos.z = start_pos
    c.teleport_dir.x, c.teleport_dir.y, c.teleport_dir.z = look
    c.teleport_to = 2
    time.sleep(3 / 60)
    c.teleport_to = 0
    time.sleep(0.5)
    s = car.struct
    d = math.dist(start_pos, (s.position.x, s.position.y, s.position.z))
    dot = s.look.x * look[0] + s.look.y * look[1] + s.look.z * look[2]
    print(f"   after teleport: {d:.1f} m from target, heading match {dot:+.2f}, speed {s.speed_kmh:.1f} km/h")
    ctl.close()
    print("   controls released (built-in AI takes over within ~2 s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", type=int, default=None, help="car index to drive briefly")
    a = ap.parse_args()
    cars = {i: m for i in range(128) if (m := open_car(i))}
    if not cars:
        print("No cmod.ACRL.Car* shared memory found. Is a session running with the new loader injected?")
        sys.exit(1)
    print(f"{len(cars)} cars published\n")
    bad = check(cars)
    print(f"\n{len(cars) - bad}/{len(cars)} cars passed the sanity checks")
    if a.control is not None:
        control_test(a.control)


if __name__ == "__main__":
    main()
