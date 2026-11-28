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
) -> tuple[float, RewardInfo]:
    """Reward for one control step.

    `ds` is centreline progress in metres over the step (already wrap-corrected
    by the env). Positive is forward.
    """
    ds = float(np.clip(ds, cfg.progress_clip_min, cfg.progress_clip_max))
    r = cfg.progress * ds

    r -= cfg.lateral * (lateral / cfg.lateral_scale) ** 2
    r -= cfg.heading * (heading / cfg.heading_scale) ** 2

    d_steer = abs(float(action[0]) - float(prev_action[0]))
    r -= cfg.steer_rate * d_steer

    d_act = np.asarray(action, dtype=np.float64) - np.asarray(prev_action, dtype=np.float64)
    r -= cfg.action_change * float(np.dot(d_act, d_act))

    if off_track:
        r -= cfg.off_track

    if speed_ms < -0.5:
        r -= cfg.reverse

    if crashed:
        r -= cfg.crash
    if finished:
        r += cfg.finish

    info = RewardInfo(
        progress_m=ds,
        lateral_m=lateral,
        heading_rad=heading,
        crashed=crashed,
        finished=finished,
        off_track=off_track,
    )
    return r / cfg.scale, info
