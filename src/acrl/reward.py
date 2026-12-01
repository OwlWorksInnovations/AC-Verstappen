"""Reward function.

GT Sophy style: reward forward progress along the centreline, penalise
deviation and twitchy inputs, and give a terminal bonus for finishing. Progress
per timestep *is* speed, so there is no separate speed term and no incentive to
drive slowly.

The progress term is computed in metres, so the scale does not depend on the
control rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RewardConfig:
    # Metres of centreline progress -> reward. 1.0 means 1 metre = 1 reward.
    progress: float = 1.0
    progress_clip_min: float = -10.0
    progress_clip_max: float = 60.0

    # Deviation penalties, quadratic, normalised by the stated scale.
    lateral: float = 0.02  # per (lateral_m / 5)^2
    lateral_scale: float = 5.0
    heading: float = 0.5  # per (heading_rad / 0.5)^2
    heading_scale: float = 0.5

    # Smoothness penalties.
    steer_rate: float = 0.05  # per |d steer|
    action_change: float = 0.02  # per ||d action||^2
    # Steering asked for beyond what the rate limiter lets through. Without
    # this the policy learned to command near-lock left/right and let the
    # limiter turn it into a 12 Hz zig-zag on straights, since only the
    # (small) applied change was penalised. Steering inside the limit is free.
    steer_excess: float = 0.1  # per unit of |requested - applied| steer

    # Understeer: front tyres past peak grip (normalised slip > threshold)
    # while the rear still grips. Steering lock the fronts cannot use only
    # scrubs speed. Rear sliding (drift, countersteer) is never penalised, so
    # a drifting line stays open if it turns out faster. Per step:
    #   understeer * min(front_nd - threshold, cap), only if rear_nd < rear_grip
    understeer: float = 0.02
    understeer_threshold: float = 1.2
    understeer_cap: float = 2.0
    understeer_rear_grip: float = 1.0

    # Terminal / event terms.
    crash: float = 50.0
    off_track: float = 3.0  # per step with a wheel off valid surface
    reverse: float = 2.0  # per step with negative longitudinal speed
    finish: float = 100.0

    # Reward is divided by this before being handed to the optimiser. 1.0 keeps
    # rewards in metres, so a step at 25 m/s is worth ~0.4.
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
) -> dict[str, float]:
    """Signed contribution of each reward term for one control step.

    Sum the values and divide by ``cfg.scale`` to get the scalar reward. This
    is also what ``python -m acrl reward`` prints, so a config change can be
    checked without starting a session.
    """
    ds = min(max(float(ds), cfg.progress_clip_min), cfg.progress_clip_max)
    out = {
        "progress": cfg.progress * ds,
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
