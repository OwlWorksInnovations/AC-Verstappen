"""Observation vector.

Deliberately **ego-only**: the agent never sees another car. Collisions and
slipstream are disabled by config, so other cars are irrelevant and their
presence in the observation would only add noise.

All features are normalised to roughly [-1, 1] so the policy network does not
need input normalisation running statistics.
"""

from __future__ import annotations

import numpy as np

from .protocol import CaiCarData
from .spline import Spline

LOOKAHEAD_M = (0.0, 5.0, 15.0, 30.0, 60.0)

# `cai_car_data.steer` and `ac.StateCar.steer` are both *steering wheel* angles
# in degrees, while the control input is normalised to -1..1. Dividing by the
# car's lock converts between them. The AE86 is ~3.4 turns lock-to-lock, so a
# half-turn each way is ~610 deg; 450 keeps typical inputs inside [-1, 1] and
# the clip stops outliers from dominating the observation.
DEFAULT_STEER_LOCK_DEG = 450.0

# name -> divisor (value / divisor)
_NORM = {
    "speed_ms": 30.0,
    "local_vx": 8.0,
    "local_vy": 4.0,
    "local_vz": 30.0,
    "yaw_rate": 2.0,
    "acc_x": 10.0,
    "acc_z": 10.0,
    "rpm": 9000.0,
    "gear": 6.0,
    "lateral_m": 5.0,
    "heading_rad": 0.5,
    "width_left": 5.0,
    "width_right": 5.0,
    "distance_to_finish_m": 1000.0,
    "curvature": 0.02,
    "slip_angle_deg": 15.0,
    "slip_ratio": 1.0,
    "load": 6000.0,
    "nd_slip": 2.0,
}

_EGO = (
    "speed_ms",
    "local_vx",
    "local_vy",
    "local_vz",
    "yaw_rate",
    "acc_x",
    "acc_z",
    "steer_deg",
    "throttle",
    "brake",
    "gear",
    "rpm",
)

_TRACK = ("spline_position", "lateral_m", "heading_rad", "width_left", "width_right", "distance_to_finish_m")

OBS_NAMES: list[str] = (
    list(_EGO)
    + list(_TRACK)
    + [f"curv_{int(d)}m" for d in LOOKAHEAD_M]
    + [f"slip_angle_{w}" for w in range(4)]
    + [f"slip_ratio_{w}" for w in range(4)]
    + [f"load_{w}" for w in range(4)]
    + [f"nd_slip_{w}" for w in range(4)]
    + ["wheels_valid"]
    + ["prev_steer", "prev_throttle", "prev_brake"]
)

OBS_DIM = len(OBS_NAMES)


def _safe(v: float) -> float:
    if v != v or v in (float("inf"), float("-inf")):
        return 0.0
    return float(v)


def extract(
    car: CaiCarData,
    spline: Spline,
    prev_action: np.ndarray,
    finish_s: float,
    geom: tuple[float, float] | None = None,
    steer_lock_deg: float = DEFAULT_STEER_LOCK_DEG,
) -> np.ndarray:
    """Build one observation vector. Returns float32 of shape (OBS_DIM,)."""
    sp = float(car.spline_position)
    s = sp * spline.length
    if geom is None:
        lateral, heading = spline.project(car.position.to_numpy(), car.look.to_numpy(), sp)
    else:
        lateral, heading = geom
    wl, wr = spline.width_at(sp)
    curv = spline.curvature_ahead(sp, LOOKAHEAD_M)

    out = np.empty(OBS_DIM, dtype=np.float32)
    i = 0

    out[i] = car.speed_kmh / 3.6 / _NORM["speed_ms"]; i += 1
    out[i] = car.local_velocity.x / _NORM["local_vx"]; i += 1
    out[i] = car.local_velocity.y / _NORM["local_vy"]; i += 1
    out[i] = car.local_velocity.z / _NORM["local_vz"]; i += 1
    out[i] = car.local_angular_velocity.y / _NORM["yaw_rate"]; i += 1
    out[i] = car.acc_g.x / _NORM["acc_x"]; i += 1
    out[i] = car.acc_g.z / _NORM["acc_z"]; i += 1
    out[i] = float(np.clip(car.steer / max(steer_lock_deg, 1.0), -2.0, 2.0)); i += 1
    out[i] = car.gas; i += 1
    out[i] = car.brake; i += 1
    out[i] = car.gear / _NORM["gear"]; i += 1
    out[i] = car.rpm / _NORM["rpm"]; i += 1

    out[i] = sp; i += 1
    out[i] = lateral / _NORM["lateral_m"]; i += 1
    out[i] = heading / _NORM["heading_rad"]; i += 1
    out[i] = wl / _NORM["width_left"]; i += 1
    out[i] = wr / _NORM["width_right"]; i += 1
    out[i] = (finish_s - s) / _NORM["distance_to_finish_m"]; i += 1

    for k in range(len(LOOKAHEAD_M)):
        out[i] = curv[k] / _NORM["curvature"]; i += 1

    for w in range(4):
        out[i] = car.wheels[w].slip_angle_deg / _NORM["slip_angle_deg"]; i += 1
    for w in range(4):
        out[i] = car.wheels[w].slip_ratio / _NORM["slip_ratio"]; i += 1
    for w in range(4):
        out[i] = car.wheels[w].load / _NORM["load"]; i += 1
    for w in range(4):
        out[i] = car.wheels[w].nd_slip / _NORM["nd_slip"]; i += 1

    out[i] = float(car.wheels_valid_surface) / 15.0; i += 1

    out[i] = float(prev_action[0]); i += 1
    out[i] = float(prev_action[1]); i += 1
    out[i] = float(prev_action[2]); i += 1

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def obs_from_recording(
    row: dict,
    spline: Spline,
    prev_action: np.ndarray,
    finish_s: float,
    next_row: dict | None = None,
    steer_lock_deg: float = DEFAULT_STEER_LOCK_DEG,
) -> np.ndarray:
    """Build an observation from an `ai_recorder` CSV row.

    The recorder logs position, velocity, speed, steer, gas, brake, gear and rpm
    but not wheel loads or slip, so those slots are zero-filled. Behaviour
    cloning therefore learns from a subset of the observation; PPO fine-tuning
    then fills in the rest. See docs/ARCHITECTURE.md.
    """
    out = np.zeros(OBS_DIM, dtype=np.float32)
    idx = {n: k for k, n in enumerate(OBS_NAMES)}

    sp = float(row["spline"])
    s = sp * spline.length
    pos = np.array([row["x"], row["y"], row["z"]], dtype=np.float64)
    vel = np.array([row["vx"], row["vy"], row["vz"]], dtype=np.float64)
    speed = float(row["speed"]) / 3.6

    if next_row is not None:
        npos = np.array([next_row["x"], next_row["y"], next_row["z"]], dtype=np.float64)
        look = npos - pos
    else:
        look = vel
    if np.linalg.norm(look) < 1e-6:
        look = spline.tangent_at(sp)

    lateral, heading = spline.project(pos, look, sp)
    wl, wr = spline.width_at(sp)
    curv = spline.curvature_ahead(sp, LOOKAHEAD_M)

    # Local velocity: project world velocity onto the car frame.
    fwd = look / max(np.linalg.norm(look), 1e-6)
    right = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    right /= max(np.linalg.norm(right), 1e-6)
    up = np.cross(fwd, right)
    local_v = np.array([np.dot(vel, right), np.dot(vel, up), np.dot(vel, fwd)])

    out[idx["speed_ms"]] = speed / _NORM["speed_ms"]
    out[idx["local_vx"]] = local_v[0] / _NORM["local_vx"]
    out[idx["local_vy"]] = local_v[1] / _NORM["local_vy"]
    out[idx["local_vz"]] = local_v[2] / _NORM["local_vz"]
    out[idx["yaw_rate"]] = 0.0
    out[idx["acc_x"]] = 0.0
    out[idx["acc_z"]] = 0.0
    out[idx["steer_deg"]] = float(
        np.clip(float(row["steer"]) / max(steer_lock_deg, 1.0), -2.0, 2.0)
    )
    out[idx["throttle"]] = float(row["gas"])
    out[idx["brake"]] = float(row["brake"])
    out[idx["gear"]] = float(row["gear"]) / _NORM["gear"]
    out[idx["rpm"]] = float(row["rpm"]) / _NORM["rpm"]

    out[idx["spline_position"]] = sp
    out[idx["lateral_m"]] = lateral / _NORM["lateral_m"]
    out[idx["heading_rad"]] = heading / _NORM["heading_rad"]
    out[idx["width_left"]] = wl / _NORM["width_left"]
    out[idx["width_right"]] = wr / _NORM["width_right"]
    out[idx["distance_to_finish_m"]] = (finish_s - s) / _NORM["distance_to_finish_m"]

    for k, d in enumerate(LOOKAHEAD_M):
        out[idx[f"curv_{int(d)}m"]] = curv[k] / _NORM["curvature"]

    out[idx["wheels_valid"]] = 1.0

    out[idx["prev_steer"]] = float(prev_action[0])
    out[idx["prev_throttle"]] = float(prev_action[1])
    out[idx["prev_brake"]] = float(prev_action[2])

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
