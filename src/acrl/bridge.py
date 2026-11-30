"""Connection to a running Assetto Corsa session.

The bridge owns the `CarControls<N>.v0` files (created by us, read by CSP) and
attaches to the `Car<N>.v0` files (created by CSP, read by us).

It also owns `SimState.v1`, which is how collisions between cars are disabled.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, Sequence

from . import protocol as p


class Backend(Protocol):
    """What the environment needs from a simulator."""

    real_time: bool

    def read(self, car: int) -> p.CaiCarData: ...
    def write_controls(
        self,
        car: int,
        steer: float,
        throttle: float,
        brake: float,
        handbrake: float = 0.0,
        autoshift: bool = True,
    ) -> None: ...
    def advance(self, dt: float) -> None: ...
    def set_sim(
        self,
        *,
        pause: bool | None = None,
        disable_collisions: bool | None = None,
        time_scale: float | None = None,
    ) -> None: ...
    def close(self) -> None: ...


@dataclass
class BridgeStatus:
    car: int
    ready: bool
    packet_id: int
    spline_position: float
    speed_kmh: float


class ACBridge:
    """Live connection to CSP's custom-AI shared memory."""

    real_time = True

    def __init__(
        self,
        cars: Sequence[int],
        *,
        timeout: float = 60.0,
        wait: bool = True,
        disable_collisions: bool = True,
        time_scale: float = 1.0,
        verbose: bool = True,
        allow_partial: bool = False,
        settle_s: float = 10.0,
    ):
        self.cars = list(cars)
        self.allow_partial = allow_partial
        self.settle_s = settle_s
        self.verbose = verbose
        self._controls: dict[int, p.SharedMemory] = {}
        self._tp_hold: dict[int, int] = {}
        # Heartbeat: if CSP stops publishing (AC closed, crashed or paused),
        # raise so the trainer can save and exit instead of learning garbage.
        self.stall_s = 30.0
        self._hb_packet = None
        self._hb_time = time.perf_counter()
        self._states: dict[int, p.SharedMemory] = {}
        self._deadline = time.perf_counter()
        self._closed = False

        self.sim = p.SharedMemory(p.SIM_STATE_V1, p.SIM_CONTROL_V1_SIZE, p.CaiSimControlV1)
        self.sim.struct.time_scale = float(time_scale)
        self._time_scale = max(float(time_scale), 1e-3)
        self.sim.struct.extra_sleep_ms = 0
        self.sim.struct.pause = False
        self.sim.struct.disable_collisions = bool(disable_collisions)

        self._open_controls()
        if wait:
            self.wait_ready(timeout)

    # -- setup --------------------------------------------------------------

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[acrl.bridge] {msg}", flush=True)

    def _open_controls(self) -> None:
        for car in self.cars:
            shm = p.SharedMemory(p.controls_name(car), p.CONTROLS_SIZE, p.CaiCarControls)
            if shm.created:
                # Fresh mapping: start from a safe, fully-released state.
                shm.struct.autoshift_active = True
                shm.struct.autoclutch_on_start = True
                shm.struct.autoclutch_on_change = True
                shm.struct.brake = 1.0
                self._log(f"created controls for car {car}")
            self._controls[car] = shm

    def wait_ready(self, timeout: float) -> None:
        """Block until CSP publishes state for every requested car."""
        start = time.perf_counter()
        last_new = start
        pending = set(self.cars)
        while pending:
            for car in list(pending):
                if self._try_open_state(car):
                    pending.discard(car)
                    last_new = time.perf_counter()
            if not pending:
                break
            now = time.perf_counter()
            # Partial mode: car 0 is the human player and has no Custom AI
            # state, and the session may have fewer AI than requested. Once
            # some cars are live and no new ones appear for settle_s, go.
            if self.allow_partial and self._states and (
                now - last_new > self.settle_s or now - start > timeout
            ):
                skipped = sorted(pending)
                self._log(f"no Custom AI state for cars {skipped}; training without them")
                for car in skipped:
                    shm = self._controls.pop(car, None)
                    if shm is not None and hasattr(shm, "close"):
                        shm.close()
                self.cars = [c for c in self.cars if c in self._states]
                break
            if now - start > timeout:
                missing = ", ".join(str(c) for c in sorted(pending))
                raise TimeoutError(
                    f"CSP did not publish state for cars [{missing}] within {timeout:.0f}s.\n"
                    "Checklist:\n"
                    "  * CSP >= 0.1.78 with [CUSTOM_AI] ENABLED=1 in new_behaviour.ini\n"
                    "  * track surfaces.ini has [_EXTRA_PERMISSIONS] ALLOW_CUSTOM_AI_MANIPULATION=1\n"
                    "  * extended physics enabled (WAV_PITCH=extended-0 on SURFACE_0)\n"
                    "  * you are in an offline session (practice / track day), not online\n"
                    "  * the car index exists in this session"
                )
            time.sleep(0.25)
        self._log(f"attached to {len(self.cars)} cars")

    def _try_open_state(self, car: int) -> bool:
        if car in self._states:
            return True
        try:
            self._states[car] = p.SharedMemory(
                p.car_name(car), p.CAR_DATA_SIZE, p.CaiCarData, create=False
            )
        except FileNotFoundError:
            return False
        return True

    # -- data path ----------------------------------------------------------

    def read(self, car: int) -> p.CaiCarData:
        return self._states[car].struct

    def write_controls(
        self,
        car: int,
        steer: float,
        throttle: float,
        brake: float,
        handbrake: float = 0.0,
        autoshift: bool = True,
    ) -> None:
        c = self._controls[car].struct
        hold = self._tp_hold.get(car, 0)
        if hold > 0:
            self._tp_hold[car] = hold - 1
            if hold == 1:
                c.teleport_to = 0
        c.steer = float(steer)
        c.gas = float(throttle)
        c.brake = float(brake)
        c.handbrake = float(handbrake)
        c.autoshift_active = bool(autoshift)

    def teleport(self, car: int, pos, direction, hold_ticks: int = 3) -> None:
        """Move a car with CSP Custom AI's own teleport (teleport_to=2 means
        "to teleport_pos facing teleport_dir"). The flag is held for a few
        control ticks so CSP sees it, then cleared."""
        c = self._controls[car].struct
        c.teleport_pos.x, c.teleport_pos.y, c.teleport_pos.z = (float(v) for v in pos)
        c.teleport_dir.x, c.teleport_dir.y, c.teleport_dir.z = (float(v) for v in direction)
        c.teleport_to = 2
        self._tp_hold[car] = hold_ticks

    def advance(self, dt: float) -> None:
        """Sleep until the next control tick."""
        if self._states:
            now = time.perf_counter()
            pkt = int(self.read(self.cars[0]).packet_id)
            if pkt != self._hb_packet:
                self._hb_packet, self._hb_time = pkt, now
            elif now - self._hb_time > self.stall_s:
                raise ConnectionError(
                    f"Assetto Corsa stopped updating for {self.stall_s:.0f}s (closed, crashed or paused)"
                )
        # dt is simulation time; with time_scale > 1 the game runs faster than
        # the wall clock, so one control tick is dt / time_scale real seconds.
        self._deadline += dt / getattr(self, "_time_scale", 1.0)
        now = time.perf_counter()
        delay = self._deadline - now
        if delay > 0:
            time.sleep(delay)
        else:
            # We are behind. Resynchronise instead of accumulating a backlog.
            self._deadline = now

    def set_sim(
        self,
        *,
        pause: bool | None = None,
        disable_collisions: bool | None = None,
        time_scale: float | None = None,
    ) -> None:
        s = self.sim.struct
        if pause is not None:
            s.pause = bool(pause)
        if disable_collisions is not None:
            s.disable_collisions = bool(disable_collisions)
        if time_scale is not None:
            s.time_scale = float(time_scale)
            self._time_scale = max(float(time_scale), 1e-3)

    # -- diagnostics --------------------------------------------------------

    def status(self) -> list[BridgeStatus]:
        out = []
        for car in self.cars:
            if car not in self._states:
                out.append(BridgeStatus(car, False, -1, 0.0, 0.0))
                continue
            s = self.read(car)
            out.append(
                BridgeStatus(
                    car=car,
                    ready=True,
                    packet_id=int(s.packet_id),
                    spline_position=float(s.spline_position),
                    speed_kmh=float(s.speed_kmh),
                )
            )
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for shm in self._controls.values():
            try:
                shm.struct.gas = 0.0
                shm.struct.brake = 1.0
                shm.struct.steer = 0.0
            except Exception:
                pass
        for shm in list(self._states.values()) + list(self._controls.values()) + [self.sim]:
            try:
                shm.close()
            except Exception:
                pass
        self._states.clear()
        self._controls.clear()

    def __enter__(self) -> "ACBridge":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
