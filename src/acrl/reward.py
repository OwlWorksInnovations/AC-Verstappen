"""Reward function.

GT Sophy style: reward forward progress along the centreline shaped by velocity
along the track tangent, speed-gated sector bonuses, light smoothness and
straight-line anti-coasting/anti-braking terms, and balanced terminal bonuses.

The progress term is computed in metres, so the scale does not depend on the
control rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class RewardConfig:
    # Metres of centreline progress -> reward, shaped by velocity along the
    # track tangent so sliding sideways or spinning does not inflate progress.
    progress: float = 1.0
    progress_clip_min: float = -10.0
    progress_clip_max: float = 60.0
    tangent_base: float = 0.25
    tangent_weight: float = 0.75
    tangent_speed_ref: float = 25.0
    tangent_speed_cap: float = 1.8

    # Per-step living cost and straight-line anti-idling/anti-braking terms.
    time_penalty: float = 0.05
    straight_brake: float = 0.15
    straight_coast: float = 0.08
    straight_curv_threshold: float = 0.006

    # Speed-gated checkpoint / sector bonus.
    sector_bonus: float = 3.0
    sector_min_speed_ms: float = 10.0
    sector_target_speed_ms: float = 25.0

    # Deviation penalties, quadratic, normalised by the stated scale.
    lateral: float = 0.10  # per (lateral_m / lateral_scale)^2
    lateral_scale: float = 4.0
    heading: float = 0.15  # per (heading_rad / heading_scale)^2
    heading_scale: float = 0.5

    # Smoothness penalties (kept light so tight downhill switchbacks don't understeer).
    steer_rate: float = 0.04  # per |d steer|
    action_change: float = 0.01  # per ||d action||^2
    # Steering asked for beyond what the rate limiter lets through.
    steer_excess: float = 0.15  # per unit of |requested - applied| steer

    # Understeer: front tyres past peak grip (normalised slip > threshold)
    # while the rear still grips. Steering lock the fronts cannot use only
    # scrubs speed. Rear sliding (drift, countersteer) is never penalised, so
    # a drifting line stays open if it turns out faster.
    understeer: float = 0.03
    understeer_threshold: float = 1.2
    understeer_cap: float = 2.0
    understeer_rear_grip: float = 1.0

    # Terminal / event terms (scaled to stay balanced with per-step progress).
    crash: float = 10.0
    off_track: float = 0.5  # per step with a wheel off valid surface
    reverse: float = 0.5  # per step with negative longitudinal speed
    finish: float = 15.0

    # Reward is divided by this before being handed to the optimiser.
    scale: float = 1.0


@dataclass
class RewardInfo:
    progress_m: float = 0.0
    lateral_m: float = 0.0
    heading_rad: float = 0.0
    crashed: bool = False
    finished: bool = False
    off_track: bool = False


def terms(
    cfg: RewardConfig,
    *,
    ds: float,
    lateral: float,
    heading: float,
    action: np.ndarray,
    prev_action: np.ndarray,
    off_track: bool,
    speed_ms: float,
    crashed: bool,
    finished: bool,
    steer_excess: float = 0.0,
    front_nd_slip: float = 0.0,
    rear_nd_slip: float = 0.0,
    v_tangent: float | None = None,
    max_curv_ahead: float | None = None,
    sector_speed_ms: float | None = None,
) -> dict[str, float]:
    """Signed contribution of each reward term for one control step.

    Sum the values and divide by ``cfg.scale`` to get the scalar reward. This
    is also what ``python -m acrl reward`` prints, so a config change can be
    checked without starting a session.
    """
    ds = min(max(float(ds), cfg.progress_clip_min), cfg.progress_clip_max)
    v_tan = float(speed_ms) * math.cos(float(heading)) if v_tangent is None else float(v_tangent)
    if ds > 0.0:
        v_tan_ratio = min(
            max(v_tan, 0.0) / max(cfg.tangent_speed_ref, 1e-6),
            cfg.tangent_speed_cap,
        )
        progress_val = cfg.progress * ds * (cfg.tangent_base + cfg.tangent_weight * v_tan_ratio)
    else:
        progress_val = cfg.progress * ds

    brake = max(0.0, float(action[2]))
    throttle = max(0.0, float(action[1]))
    if max_curv_ahead is not None and cfg.straight_curv_threshold > 0.0:
        straightness = max(
            0.0, 1.0 - abs(float(max_curv_ahead)) / cfg.straight_curv_threshold
        )
        straight_brake_val = -(cfg.straight_brake * straightness * brake)
        straight_coast_val = -(cfg.straight_coast * straightness * max(0.0, 1.0 - throttle - brake))
    else:
        straight_brake_val = 0.0
        straight_coast_val = 0.0

    if sector_speed_ms is not None and cfg.sector_bonus > 0.0:
        denom = max(cfg.sector_target_speed_ms - cfg.sector_min_speed_ms, 1e-6)
        frac = min(max((float(sector_speed_ms) - cfg.sector_min_speed_ms) / denom, 0.0), 1.0)
        sector_val = cfg.sector_bonus * frac
    else:
        sector_val = 0.0

    out = {
        "progress": progress_val,
        "sector_bonus": sector_val,
        "time_penalty": -cfg.time_penalty,
        "straight_brake": straight_brake_val,
        "straight_coast": straight_coast_val,
        "lateral": -(cfg.lateral * (lateral / cfg.lateral_scale) ** 2),
        "heading": -(cfg.heading * (heading / cfg.heading_scale) ** 2),
        "steer_rate": -(cfg.steer_rate * abs(float(action[0]) - float(prev_action[0]))),
        "steer_excess": -(cfg.steer_excess * steer_excess),
        "understeer": 0.0,
        "off_track": -(cfg.off_track if off_track else 0.0),
        "reverse": -(cfg.reverse if speed_ms < -0.5 else 0.0),
        "crash": -(cfg.crash if crashed else 0.0),
        "finish": cfg.finish if finished else 0.0,
    }

    d0, d1, d2 = (float(a) - float(b) for a, b in zip(action, prev_action))
    out["action_change"] = -(cfg.action_change * (d0 * d0 + d1 * d1 + d2 * d2))

    if rear_nd_slip < cfg.understeer_rear_grip:
        over = front_nd_slip - cfg.understeer_threshold
        if over > 0.0:
            out["understeer"] = -(cfg.understeer * min(over, cfg.understeer_cap))
    return out


def compute(
    cfg: RewardConfig,
    *,
    ds: float,
    lateral: float,
    heading: float,
    action: np.ndarray,
    prev_action: np.ndarray,
    off_track: bool,
    speed_ms: float,
    crashed: bool,
    finished: bool,
    steer_excess: float = 0.0,
    front_nd_slip: float = 0.0,
    rear_nd_slip: float = 0.0,
    v_tangent: float | None = None,
    max_curv_ahead: float | None = None,
    sector_speed_ms: float | None = None,
) -> tuple[float, RewardInfo]:
    """Reward for one control step.

    `ds` is centreline progress in metres over the step (already wrap-corrected
    by the env). Positive is forward.
    """
    values = terms(
        cfg,
        ds=ds,
        lateral=lateral,
        heading=heading,
        action=action,
        prev_action=prev_action,
        off_track=off_track,
        speed_ms=speed_ms,
        crashed=crashed,
        finished=finished,
        steer_excess=steer_excess,
        front_nd_slip=front_nd_slip,
        rear_nd_slip=rear_nd_slip,
        v_tangent=v_tangent,
        max_curv_ahead=max_curv_ahead,
        sector_speed_ms=sector_speed_ms,
    )
    info = RewardInfo(
        progress_m=min(max(float(ds), cfg.progress_clip_min), cfg.progress_clip_max),
        lateral_m=lateral,
        heading_rad=heading,
        crashed=crashed,
        finished=finished,
        off_track=off_track,
    )
    return sum(values.values()) / cfg.scale, info
