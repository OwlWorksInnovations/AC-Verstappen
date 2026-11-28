"""A fake Assetto Corsa.

Publishes the same memory-mapped files as CSP and integrates a crude bicycle
model along a spline. This exists so the whole pipeline -- protocol, bridge,
environment, reward, trainer -- can be exercised and regression-tested without
launching the game.

It is not a fidelity model. It is a plumbing test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import protocol as p
from .spline import Spline

SUBSTEP_HZ = 200.0


@dataclass
class _Car:
    s: float = 0.0
    v: float = 0.0
    lat: float = 0.0
    heading: float = 0.0
    yaw_rate: float = 0.0
    acc_long: float = 0.0
    collision_counter: int = 0
    collision_depth: float = 0.0
    packet_id: int = 0
    # Time the car has been stationary; used to emulate AiLoop's teleport.
    stopped_t: float = 0.0
    # per-car character so the batch is not degenerate
    power: float = 6.0
    grip: float = 1.0


class MockAC:
    """Drop-in replacement for `ACBridge` backed by a toy simulator."""

    real_time = False

    def __init__(
        self,
        cars: Sequence[int],
        spline: Spline,
        *,
        start_fraction: float = 0.002,
        seed: int = 0,
        verbose: bool = True,
        reset_after_stopped_s: float = 1.5,
    ):
        self.cars = list(cars)
        self.spline = spline
        self.verbose = verbose
        self.start_fraction = float(start_fraction)
        self.reset_after_stopped_s = float(reset_after_stopped_s)
        rng = np.random.default_rng(seed)

        self._controls: dict[int, p.SharedMemory] = {}
        self._states: dict[int, p.SharedMemory] = {}
        self._model: dict[int, _Car] = {}
        self._grid: dict[int, float] = {}
        self._time = 0.0
        self._paused = False
        self._time_scale = 1.0

        self.sim = p.SharedMemory(p.SIM_STATE_V1, p.SIM_CONTROL_V1_SIZE, p.CaiSimControlV1)
        self.sim.struct.disable_collisions = True

        # Stagger the grid slightly so all agents do not finish on one frame.
        s0 = self.start_fraction * spline.length
        for k, car in enumerate(self.cars):
            self._grid[car] = (s0 + k * 8.0) % spline.length
            self._controls[car] = p.SharedMemory(
                p.controls_name(car), p.CONTROLS_SIZE, p.CaiCarControls
            )
            self._controls[car].struct.autoshift_active = True
            self._controls[car].struct.brake = 1.0
            self._states[car] = p.SharedMemory(
                p.car_name(car), p.CAR_DATA_SIZE, p.CaiCarData
            )
            self._model[car] = _Car(
                s=self._grid[car],
                v=0.0,
                lat=float(rng.normal(0.0, 0.2)),
                power=6.0 + float(rng.normal(0.0, 0.4)),
                grip=1.0 + float(rng.normal(0.0, 0.03)),
            )
            self._write_state(car, 0.0)

        if verbose:
            print(f"[acrl.mock] {len(self.cars)} cars on {spline.length:.0f} m", flush=True)

    # -- Backend API --------------------------------------------------------

    def read(self, car: int) -> p.CaiCarData:
        return self._states[car].struct

    def write_controls(self, car, steer, throttle, brake, handbrake=0.0, autoshift=True):
        c = self._controls[car].struct
        c.steer = float(steer)
        c.gas = float(throttle)
        c.brake = float(brake)
        c.handbrake = float(handbrake)
        c.autoshift_active = bool(autoshift)

    def advance(self, dt: float) -> None:
        self.set_sim_from_mmf()
        if self._paused:
            return
        dt = dt * self._time_scale
        n = max(1, int(round(dt * SUBSTEP_HZ)))
        h = dt / n
        for _ in range(n):
            for car in self.cars:
                self._step(car, h)
        self._time += dt

    def set_sim(self, *, pause=None, disable_collisions=None, time_scale=None):
        s = self.sim.struct
        if pause is not None:
            s.pause = bool(pause)
            self._paused = bool(pause)
        if disable_collisions is not None:
            s.disable_collisions = bool(disable_collisions)
        if time_scale is not None:
            s.time_scale = float(time_scale)
            self._time_scale = float(time_scale)

    def set_sim_from_mmf(self) -> None:
        s = self.sim.struct
        self._paused = bool(s.pause)
        if s.time_scale > 0:
            self._time_scale = float(s.time_scale)

    def close(self) -> None:
        for shm in list(self._states.values()) + list(self._controls.values()) + [self.sim]:
            try:
                shm.close()
            except Exception:
                pass
        self._states.clear()
        self._controls.clear()

    # -- physics ------------------------------------------------------------

    def _step(self, car: int, h: float) -> None:
        m = self._model[car]
        c = self._controls[car].struct
        gas = max(0.0, min(1.0, c.gas))
        brake = max(0.0, min(1.0, c.brake))
        steer = max(-1.0, min(1.0, c.steer))

        sp = (m.s / self.spline.length) % 1.0
        wl, wr = self.spline.width_at(sp)
        curv = self.spline.curvature_at(sp)
        limit = min(wl, wr)

        off = abs(m.lat) > limit
        grip = m.grip * (0.55 if off else 1.0)

        # Longitudinal: power curve, brakes, drag.
        drag = 0.35 + 0.0022 * m.v * m.v
        drive = m.power * gas * max(0.0, 1.0 - m.v / 62.0)
        a = drive - 9.5 * brake - drag
        if m.v < 0.2 and gas < 0.05:
            a = min(a, 0.0)
        m.v = max(0.0, m.v + a * h)
        m.acc_long = a / 9.81

        # Lateral: steering authority, plus understeer drift when the corner
        # demands more lateral grip than the tyres can supply.
        steer_eff = steer * 0.30 * grip
        lat_rate = m.v * math.sin(steer_eff)

        alat_needed = abs(curv) * m.v * m.v
        alat_max = 8.0 * grip
        over = max(0.0, alat_needed - alat_max)
        lat_drift = -math.copysign(over * 0.06, curv) if curv != 0.0 else 0.0

        m.lat += (lat_rate + lat_drift) * h
        m.heading += (steer_eff - m.heading) * min(1.0, 10.0 * h)
        m.yaw_rate = m.v * curv + (steer_eff - m.heading) * 10.0

        m.s += m.v * math.cos(m.heading) * h

        # Walls.
        if abs(m.lat) > limit + 0.9:
            m.collision_counter += 1
            m.collision_depth = abs(m.lat) - limit
            m.lat = math.copysign(limit + 0.85, m.lat)
            m.v *= 0.35
            m.heading *= 0.2
        else:
            m.collision_depth = 0.0

        m.lat = max(-(limit + 3.0), min(limit + 3.0, m.lat))

        # Emulate AiLoop: once the car has been parked (the env holds the
        # brakes while it waits for a reset), teleport it to the start line.
        if m.v < 0.5:
            m.stopped_t += h
        else:
            m.stopped_t = 0.0
        if m.stopped_t > self.reset_after_stopped_s:
            self.reset_car(car)
            return

        # Loop the mock track the way AiLoop loops the real one.
        if m.s >= self.spline.length:
            self.reset_car(car)
            return

        self._write_state(car, h)

    def reset_car(self, car: int) -> None:
        """Teleport a car back to the start, like AiLoop does."""
        m = self._model[car]
        m.s = self._grid[car]
        m.v = 0.0
        m.lat = 0.0
        m.heading = 0.0
        m.yaw_rate = 0.0
        m.acc_long = 0.0
        m.stopped_t = 0.0
        self._write_state(car, 0.0)

    def _write_state(self, car: int, h: float) -> None:
        m = self._model[car]
        sp = (m.s / self.spline.length) % 1.0
        pos_c, tan = self.spline.sample_world(sp)
        i = self.spline._index(sp)
        right = self.spline.right_vec[i]
        up = np.cross(tan, right)
        pos = pos_c + right * m.lat

        ca, sa = math.cos(m.heading), math.sin(m.heading)
        look = tan * ca + right * sa
        look /= max(np.linalg.norm(look), 1e-6)

        vel = look * m.v
        local_v = np.array([np.dot(vel, right), 0.0, np.dot(vel, look)])

        s = self._states[car].struct
        m.packet_id += 1
        s.packet_id = m.packet_id
        s.gas = float(self._controls[car].struct.gas)
        s.brake = float(self._controls[car].struct.brake)
        s.steer = math.degrees(m.heading)
        s.gear = int(np.clip(round(1 + m.v / 9.0), 1, 5))
        s.rpm = 900.0 + (m.v % 9.0) / 9.0 * 6800.0
        s.speed_kmh = m.v * 3.6
        s.velocity.x, s.velocity.y, s.velocity.z = vel
        s.acc_g.x = m.v * m.yaw_rate / 9.81
        s.acc_g.z = m.acc_long
        s.look.x, s.look.y, s.look.z = look
        s.up.x, s.up.y, s.up.z = up
        s.position.x, s.position.y, s.position.z = pos
        s.local_velocity.x, s.local_velocity.y, s.local_velocity.z = local_v
        s.local_angular_velocity.x = 0.0
        s.local_angular_velocity.y = m.yaw_rate
        s.local_angular_velocity.z = 0.0
        s.cg_height = 0.45
        s.fuel = 40.0
        s.turbo_boost = 0.0

        wl, wr = self.spline.width_at(sp)
        limit = min(wl, wr)
        valid = 0
        for w in range(4):
            wheel = s.wheels[w]
            side = -1.0 if w in (0, 1) else 1.0
            along = -1.0 if w in (0, 2) else 1.0
            wheel.load = 1500.0 + 400.0 * math.sin(m.s / 7.0 + w)
            wheel.slip_ratio = 0.02 * (s.gas - s.brake)
            wheel.slip_angle_deg = math.degrees(m.heading) * 0.4
            wheel.nd_slip = abs(wheel.slip_ratio) + abs(wheel.slip_angle_deg) / 45.0
            wheel.wear = 0.0
            wheel.pressure = 220.0
            on = abs(m.lat + side * 0.8) <= limit
            if on:
                valid |= 1 << w
            wheel.position.x = pos[0] + right[0] * side * 0.8 + look[0] * along * 1.2
            wheel.position.y = pos[1]
            wheel.position.z = pos[2] + right[2] * side * 0.8 + look[2] * along * 1.2
            wheel.contact_point.x = wheel.position.x
            wheel.contact_point.y = pos[1]
            wheel.contact_point.z = wheel.position.z
            wheel.contact_normal.x, wheel.contact_normal.y, wheel.contact_normal.z = up

        s.wheels_valid_surface = valid
        s.spline_position = sp
        s.collision_counter = m.collision_counter
        s.collision_depth = m.collision_depth
        s.lap_time_ms = int(self._time * 1000.0)
        s.best_lap_time_ms = 0
