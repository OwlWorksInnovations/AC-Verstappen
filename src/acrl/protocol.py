"""Wire protocol for CSP's Custom AI memory-mapped files.

Layouts are transcribed from the CSP docs and cross-checked against the
reference C# example (gist gro-ove/11489f32b3eb3c9e3df1e7819bb3008e), which
hardcodes 72 bytes for controls and 672 for car state.

Everything here is byte-exact. The module asserts the offsets at import time so
a wrong layout fails immediately instead of silently producing garbage.

Docs: https://docs.assetto.cn/en/custom-ai
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

import numpy as np

NAME_PREFIX = "AcTools.CSP.NewBehaviour.CustomAI."

CONTROLS_SIZE = 72
CAR_DATA_SIZE = 672
CAR_PUBLIC_SIZE = 104
SIM_CONTROL_V0_SIZE = 4
SIM_CONTROL_V1_SIZE = 8


def controls_name(car: int) -> str:
    return f"{NAME_PREFIX}CarControls{car}.v0"


def car_name(car: int) -> str:
    return f"{NAME_PREFIX}Car{car}.v0"


def public_name(car: int) -> str:
    return f"{NAME_PREFIX}CarPublic{car}.v0"


SIM_STATE_V0 = f"{NAME_PREFIX}SimState.v0"
SIM_STATE_V1 = f"{NAME_PREFIX}SimState.v1"
DEBUG_LINES = f"{NAME_PREFIX}DebugLines.v0"


class Vec3(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
    ]

    def to_numpy(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float32)

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"Vec3({self.x:.3f}, {self.y:.3f}, {self.z:.3f})"


class CaiWheelData(ctypes.Structure):
    """120 bytes: six vec3 (72) + twelve floats (48)."""

    _fields_ = [
        ("position", Vec3),
        ("contact_point", Vec3),
        ("contact_normal", Vec3),
        ("look", Vec3),
        ("side", Vec3),
        ("velocity", Vec3),
        ("slip_ratio", ctypes.c_float),
        ("load", ctypes.c_float),
        ("pressure", ctypes.c_float),
        ("angular_velocity", ctypes.c_float),
        ("wear", ctypes.c_float),
        ("dirty_level", ctypes.c_float),
        ("core_temperature", ctypes.c_float),
        ("camber_rad", ctypes.c_float),
        ("disc_temperature", ctypes.c_float),
        ("slip", ctypes.c_float),
        ("slip_angle_deg", ctypes.c_float),
        ("nd_slip", ctypes.c_float),
    ]


class CaiCarData(ctypes.Structure):
    """672 bytes. Published by CSP at physics rate (333 Hz)."""

    _fields_ = [
        ("packet_id", ctypes.c_int32),
        ("gas", ctypes.c_float),
        ("brake", ctypes.c_float),
        ("clutch", ctypes.c_float),
        ("steer", ctypes.c_float),  # degrees
        ("handbrake", ctypes.c_float),
        ("fuel", ctypes.c_float),
        ("gear", ctypes.c_int32),
        ("rpm", ctypes.c_float),
        ("speed_kmh", ctypes.c_float),
        ("velocity", Vec3),
        ("acc_g", Vec3),  # z = longitudinal, x = lateral
        ("look", Vec3),
        ("up", Vec3),
        ("position", Vec3),
        ("local_velocity", Vec3),
        ("local_angular_velocity", Vec3),
        ("cg_height", ctypes.c_float),
        ("car_damage", ctypes.c_float * 5),
        ("wheels", CaiWheelData * 4),
        ("turbo_boost", ctypes.c_float),
        ("final_ff", ctypes.c_float),
        ("final_pure_ff", ctypes.c_float),
        ("pit_limiter", ctypes.c_bool),
        ("abs_in_action", ctypes.c_bool),
        ("traction_control_in_action", ctypes.c_bool),
        ("lap_time_ms", ctypes.c_uint32),
        ("best_lap_time_ms", ctypes.c_uint32),
        ("drivetrain_torque", ctypes.c_float),
        ("spline_position", ctypes.c_float),
        ("collision_depth", ctypes.c_float),
        ("collision_counter", ctypes.c_uint32),
        ("wheels_valid_surface", ctypes.c_uint32),
    ]


class CaiCarControls(ctypes.Structure):
    """72 bytes. Written by us, read by CSP at 333 Hz."""

    _fields_ = [
        ("gas", ctypes.c_float),
        ("brake", ctypes.c_float),
        ("clutch", ctypes.c_float),
        ("steer", ctypes.c_float),  # -1..1
        ("handbrake", ctypes.c_float),
        ("gear_up", ctypes.c_bool),
        ("gear_dn", ctypes.c_bool),
        ("drs", ctypes.c_bool),
        ("kers", ctypes.c_bool),
        ("brake_balance_up", ctypes.c_bool),
        ("brake_balance_dn", ctypes.c_bool),
        ("abs_up", ctypes.c_bool),
        ("abs_dn", ctypes.c_bool),
        ("tc_up", ctypes.c_bool),
        ("tc_dn", ctypes.c_bool),
        ("turbo_up", ctypes.c_bool),
        ("turbo_dn", ctypes.c_bool),
        ("engine_brake_up", ctypes.c_bool),
        ("engine_brake_dn", ctypes.c_bool),
        ("mguk_delivery_up", ctypes.c_bool),
        ("mguk_delivery_dn", ctypes.c_bool),
        ("mguk_recovery_up", ctypes.c_bool),
        ("mguk_recovery_dn", ctypes.c_bool),
        ("mguh_mode", ctypes.c_uint8),
        ("headlights", ctypes.c_bool),
        ("teleport_to", ctypes.c_uint8),
        ("autoclutch_on_start", ctypes.c_bool),
        ("autoclutch_on_change", ctypes.c_bool),
        ("autoblip_active", ctypes.c_bool),
        ("teleport_pos", Vec3),
        ("teleport_dir", Vec3),
        ("autoshift_active", ctypes.c_bool),
    ]


class CaiCarPublicData(ctypes.Structure):
    """104 bytes. Published at render rate (~60 Hz)."""

    _fields_ = [
        ("packet_id", ctypes.c_int32),
        ("steer", ctypes.c_float),
        ("rpm", ctypes.c_float),
        ("spline_position", ctypes.c_float),
        ("speed_kmh", ctypes.c_float),
        ("velocity", Vec3),
        ("acc_g", Vec3),
        ("look", Vec3),
        ("up", Vec3),
        ("position", Vec3),
        ("car_damage", ctypes.c_float * 5),
        ("is_braking", ctypes.c_bool),
    ]


class CaiSimControlV0(ctypes.Structure):
    _fields_ = [
        ("pause", ctypes.c_bool),
        ("restart_session", ctypes.c_bool),
        ("disable_collisions", ctypes.c_bool),
        ("extra_sleep_ms", ctypes.c_uint8),
    ]


class CaiSimControlV1(ctypes.Structure):
    _fields_ = [
        ("pause", ctypes.c_bool),
        ("restart_session", ctypes.c_bool),
        ("disable_collisions", ctypes.c_bool),
        ("extra_sleep_ms", ctypes.c_uint8),
        ("time_scale", ctypes.c_float),
    ]


def _check_layout() -> None:
    assert ctypes.sizeof(Vec3) == 12
    assert ctypes.sizeof(CaiWheelData) == 120
    assert ctypes.sizeof(CaiCarData) == CAR_DATA_SIZE
    assert ctypes.sizeof(CaiCarControls) == CONTROLS_SIZE
    assert ctypes.sizeof(CaiCarPublicData) == CAR_PUBLIC_SIZE
    assert ctypes.sizeof(CaiSimControlV0) == SIM_CONTROL_V0_SIZE
    assert ctypes.sizeof(CaiSimControlV1) == SIM_CONTROL_V1_SIZE

    assert CaiCarData.packet_id.offset == 0
    assert CaiCarData.gear.offset == 28
    assert CaiCarData.speed_kmh.offset == 36
    assert CaiCarData.look.offset == 64
    assert CaiCarData.position.offset == 88
    assert CaiCarData.local_velocity.offset == 100
    assert CaiCarData.local_angular_velocity.offset == 112
    assert CaiCarData.cg_height.offset == 124
    assert CaiCarData.wheels.offset == 148
    assert CaiCarData.turbo_boost.offset == 628
    assert CaiCarData.lap_time_ms.offset == 644
    assert CaiCarData.spline_position.offset == 656
    assert CaiCarData.collision_depth.offset == 660
    assert CaiCarData.collision_counter.offset == 664
    assert CaiCarData.wheels_valid_surface.offset == 668

    assert CaiCarControls.steer.offset == 12
    assert CaiCarControls.teleport_to.offset == 40
    assert CaiCarControls.teleport_pos.offset == 44
    assert CaiCarControls.teleport_dir.offset == 56
    assert CaiCarControls.autoshift_active.offset == 68

    assert CaiCarPublicData.is_braking.offset == 100


_check_layout()


# ---------------------------------------------------------------------------
# Windows named shared memory
# ---------------------------------------------------------------------------

if sys.platform == "win32":
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _k32.CreateFileMappingW.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPCWSTR,
    ]
    _k32.CreateFileMappingW.restype = wintypes.HANDLE
    _k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    _k32.OpenFileMappingW.restype = wintypes.HANDLE
    _k32.MapViewOfFile.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_size_t,
    ]
    _k32.MapViewOfFile.restype = wintypes.LPVOID
    _k32.UnmapViewOfFile.argtypes = [wintypes.LPVOID]
    _k32.UnmapViewOfFile.restype = wintypes.BOOL
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.CloseHandle.restype = wintypes.BOOL

    _INVALID_HANDLE = ctypes.c_void_p(-1).value
    _PAGE_READWRITE = 0x04
    _FILE_MAP_ALL_ACCESS = 0xF001F
    _ERROR_ALREADY_EXISTS = 183


class SharedMemory:
    """A named Windows pagefile-backed mapping with typed struct access.

    `create=True` creates it if absent and opens it if present, so the owner and
    the reader can use the same code path.
    """

    def __init__(self, name: str, size: int, struct_type=None, create: bool = True):
        if sys.platform != "win32":
            raise OSError("CSP shared memory is Windows-only")

        self.name = name
        self.size = size
        self._struct_type = struct_type
        self._handle = None
        self._addr = None
        self._buf = None
        self.struct = None
        self.created = False

        if create:
            handle = _k32.CreateFileMappingW(
                _INVALID_HANDLE, None, _PAGE_READWRITE, 0, size, name
            )
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            self.created = ctypes.get_last_error() != _ERROR_ALREADY_EXISTS
        else:
            handle = _k32.OpenFileMappingW(_FILE_MAP_ALL_ACCESS, False, name)
            if not handle:
                raise FileNotFoundError(f"shared memory not found: {name}")

        addr = _k32.MapViewOfFile(handle, _FILE_MAP_ALL_ACCESS, 0, 0, size)
        if not addr:
            err = ctypes.get_last_error()
            _k32.CloseHandle(handle)
            raise ctypes.WinError(err)

        self._handle = handle
        self._addr = addr
        self._buf = (ctypes.c_char * size).from_address(addr)
        if struct_type is not None:
            self.struct = struct_type.from_buffer(self._buf)

    # -- raw access ---------------------------------------------------------

    def zero(self) -> None:
        ctypes.memset(self._addr, 0, self.size)

    def memoryview(self) -> memoryview:
        return memoryview(self._buf)

    def as_array(self, dtype="f4") -> np.ndarray:
        return np.frombuffer(self._buf, dtype=dtype)

    def write_bytes(self, offset: int, data: bytes) -> None:
        ctypes.memmove(self._addr + offset, data, len(data))

    # -- lifetime -----------------------------------------------------------

    def close(self) -> None:
        if self._addr:
            _k32.UnmapViewOfFile(self._addr)
            self._addr = None
            self._buf = None
            self.struct = None
        if self._handle:
            _k32.CloseHandle(self._handle)
            self._handle = None

    def __enter__(self) -> "SharedMemory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"<SharedMemory {self.name} {self.size}B created={self.created}>"


# ---------------------------------------------------------------------------
# Convenience: numpy extraction
# ---------------------------------------------------------------------------

WHEEL_FIELDS = ("slip_ratio", "load", "pressure", "angular_velocity", "wear",
                "slip", "slip_angle_deg", "nd_slip")


def car_scalars(car: CaiCarData) -> dict[str, float]:
    """Flatten the subset of car state the policy consumes into plain floats."""
    return {
        "speed_kmh": car.speed_kmh,
        "speed_ms": car.speed_kmh / 3.6,
        "gear": float(car.gear),
        "rpm": car.rpm,
        "steer_deg": car.steer,
        "throttle": car.gas,
        "brake": car.brake,
        "spline_position": car.spline_position,
        "collision_depth": car.collision_depth,
        "collision_counter": float(car.collision_counter),
        "wheels_valid_surface": float(car.wheels_valid_surface),
        "yaw_rate": car.local_angular_velocity.y,
        "local_vx": car.local_velocity.x,
        "local_vy": car.local_velocity.y,
        "local_vz": car.local_velocity.z,
        "acc_x": car.acc_g.x,
        "acc_z": car.acc_g.z,
    }
