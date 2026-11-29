"""Vectorised environment over N cars in one Assetto Corsa session.

Every car is an independent agent sharing one policy. Episodes start and end
asynchronously because AiLoop resets each car when it finishes or crashes, so
the environment is a state machine per agent:

    RUNNING --(finish|crashed|stuck)--> WAITING --(spline jump)--> RUNNING
    RUNNING --(timeout)-------------> RUNNING  (truncated, no reset needed)

While an agent is WAITING the car is held on the brakes and its transitions are
marked invalid, so the trainer simply skips them.

Episode boundaries are detected from `spline_position` alone; no IPC with the
Lua app is required.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import obs as obs_mod
from .bridge import Backend
from .reward import RewardConfig, compute as compute_reward
from .spline import Spline

ACTION_NAMES = ("steer", "throttle", "brake")
ACTION_DIM = 3


@dataclass
class EnvConfig:
    control_hz: float = 60.0
    finish_point: float = 0.995
    start_point: float = 0.002

    max_episode_s: float = 300.0

    # Crawling counts as stuck: below ~11 km/h for 4 s ends the run with the
    # crash penalty (a collapsed policy once learned to coast at ~12 km/h,
    # which avoided every penalty). Akina's tightest hairpins are ~35 km/h.
    stuck_speed_ms: float = 3.0
    stuck_seconds: float = 4.0

    # A wheel dipping onto a kerb for one frame is not a crash.
    crash_grace_s: float = 0.25

    # Collision rule. CSP bumps collision_counter for any contact, including
    # scraping a gutter lip or a seam in the road (measured on Akina: a fixed
    # 0.044 m lip at ~3678 m ended runs of cars driving straight at 95 km/h).
    # A contact only counts as a crash if it is deep, or if within
    # `collision_window_s` it costs more speed than braking alone could.
    # Steering rate limit, in normalised units (-1..1) per second. 6.0 means
    # centre to full lock in ~0.17 s and lock to lock in ~0.33 s: fast enough
    # to catch a slide, too slow for the 60 Hz left-right flicking. 0 = off.
    max_steer_rate: float = 6.0

    collision_min_depth_m: float = 0.02
    collision_hard_depth_m: float = 0.10
    collision_window_s: float = 0.3
    collision_speed_loss_ms: float = 4.0

    # Off-track rule: at least this many wheels must be on a surface the track
    # marks IS_VALID_TRACK=1 (CSP's per-wheel `wheels_valid_surface` bits; on
    # Akina grass is 0, road and gutters are 1). 2 = "two wheels on at all
    # times": using the gutter is fine, all four off is not.
    min_wheels_on_track: int = 2
    # Backstop for tracks without surface flags: car centre beyond the AI-line
    # side width plus this margin. The fast_lane widths include run-off in
    # places (up to ~20 m on Akina), so this alone does not stop cutting.
    off_track_margin_m: float = 0.8

    # Steering wheel lock in degrees; converts the simulator's wheel angle to
    # the normalised control input. Calibrate with `python -m acrl probe`.
    steer_lock_deg: float = 450.0

    # Python-owned resets via CSP teleport (used when the backend supports
    # it). AiLoop's Lua resets are not needed then. Each episode starts at a
    # random point in the first `random_start_max` of the track, at rest.
    python_resets: bool = True
    random_start_max: float = 0.9
    teleport_settle_s: float = 0.6
    # Give AiLoop this long to teleport a finished/crashed car back.
    wait_timeout_s: float = 20.0

    reward: RewardConfig = field(default_factory=RewardConfig)


@dataclass
class StepResult:
    obs: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    valid: np.ndarray
    info: dict


class AcVecEnv:
    def __init__(self, backend: Backend, spline: Spline, cfg: EnvConfig, cars):
        self.backend = backend
        self.spline = spline
        self.cfg = cfg
        self.cars = list(cars)
        self.n = len(self.cars)
        self.dt = 1.0 / float(cfg.control_hz)
        self.finish_s = float(cfg.finish_point) * spline.length

        n = self.n
        self.obs = np.zeros((n, obs_mod.OBS_DIM), dtype=np.float32)
        # Action applied on the previous step, used by the reward penalty and
        # by the `prev_*` observation features.
        self.prev_action = np.zeros((n, ACTION_DIM), dtype=np.float32)

        self._prev_s = np.zeros(n, dtype=np.float64)
        self._prev_coll = np.zeros(n, dtype=np.int64)
        self._hit_t = np.full(n, -1.0)       # time since contact began (-1 = none)
        self._hit_speed = np.zeros(n)        # speed when the contact began
        self._episode_t = np.zeros(n, dtype=np.float64)
        self._off_t = np.zeros(n, dtype=np.float64)
        self._stuck_t = np.zeros(n, dtype=np.float64)
        self._waiting = np.zeros(n, dtype=bool)
        self._wait_t = np.zeros(n, dtype=np.float64)

        self._episodes = np.zeros(n, dtype=np.int64)
        self._ep_return = np.zeros(n, dtype=np.float64)
        self._ep_len = np.zeros(n, dtype=np.int64)
        self._completed: deque[dict] = deque(maxlen=512)

        self.steps = 0
        self.total_transitions = 0
        self._can_teleport = bool(cfg.python_resets) and hasattr(backend, "teleport")
        self._target_s = np.zeros(n, dtype=np.float64)
        # Ticks to wait before sending a car's teleport. Used to stagger the
        # initial reset so CSP never moves all cars in one physics step.
        self._tp_delay = np.zeros(n, dtype=np.int64)
        self._rng = np.random.default_rng()
        # 100 m bin index -> {"offtrack": n, "collision": n, "stuck": n}
        self.crash_bins: dict[int, dict[str, int]] = {}

    # -- helpers ------------------------------------------------------------

    def _read(self, i: int):
        car = self.backend.read(self.cars[i])
        sp = float(car.spline_position)
        return car, sp, sp * self.spline.length

    def _build_obs(self, car, sp: float, geom, prev_action) -> np.ndarray:
        return obs_mod.extract(
            car,
            self.spline,
            prev_action,
            self.finish_s,
            geom=geom,
            steer_lock_deg=self.cfg.steer_lock_deg,
        )

    # -- API ----------------------------------------------------------------

    def reset(self) -> np.ndarray:
        for i in range(self.n):
            car, sp, s = self._read(i)
            lateral, heading = self.spline.project(
                car.position.to_numpy(), car.look.to_numpy(), sp
            )
            self.obs[i] = self._build_obs(car, sp, (lateral, heading), np.zeros(3))
            self._prev_s[i] = s
            self._prev_coll[i] = int(car.collision_counter)
            self._episode_t[i] = 0.0
            self._off_t[i] = 0.0
            self._stuck_t[i] = 0.0
            self._waiting[i] = False
            self._wait_t[i] = 0.0
            self._ep_return[i] = 0.0
            self._ep_len[i] = 0
            if self._can_teleport:
                # Cars spawn in the pits; put every one on the road first,
                # two cars per control tick.
                self._tp_delay[i] = i // 2
                self._enter_wait(i, s, int(car.collision_counter))
        self.prev_action[:] = 0.0
        self.steps = 0
        return self.obs.copy()

    def step(self, actions: np.ndarray) -> StepResult:
        actions = np.asarray(actions, dtype=np.float32).reshape(self.n, ACTION_DIM)
        actions = np.clip(actions, [-1.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        requested_steer = actions[:, 0].copy()
        if self.cfg.max_steer_rate > 0.0:
            # What the car actually gets: steering can only move so far per
            # tick. The applied action is what is penalised and observed next
            # step; the trainer stores the policy's raw action for learning.
            d = self.cfg.max_steer_rate * self.dt
            prev = self.prev_action[:, 0]
            actions[:, 0] = np.clip(actions[:, 0], prev - d, prev + d)

        valid = ~self._waiting.copy()

        for i in range(self.n):
            if self._waiting[i]:
                self.backend.write_controls(self.cars[i], 0.0, 0.0, 1.0)
            else:
                self.backend.write_controls(
                    self.cars[i],
                    float(actions[i, 0]),
                    float(actions[i, 1]),
                    float(actions[i, 2]),
                )

        self.backend.advance(self.dt)
        self.steps += 1
        self.total_transitions += int(valid.sum())

        n = self.n
        new_obs = np.empty((n, obs_mod.OBS_DIM), dtype=np.float32)
        reward = np.zeros(n, dtype=np.float64)
        terminated = np.zeros(n, dtype=bool)
        truncated = np.zeros(n, dtype=bool)
        started = np.zeros(n, dtype=bool)

        info = {
            "progress_m": np.zeros(n),
            "lateral_m": np.zeros(n),
            "speed_ms": np.zeros(n),
            "finished": np.zeros(n, dtype=bool),
            "crashed": np.zeros(n, dtype=bool),
            "off_track": np.zeros(n, dtype=bool),
        }

        for i in range(n):
            car, sp, s = self._read(i)
            lateral, heading = self.spline.project(
                car.position.to_numpy(), car.look.to_numpy(), sp
            )
            geom = (lateral, heading)

            speed_ms = float(car.speed_kmh) / 3.6
            coll = int(car.collision_counter)
            cdepth = float(car.collision_depth)
            length = self.spline.length

            # ---- WAITING: hold the brakes until AiLoop teleports the car ----
            if self._waiting[i] and self._can_teleport:
                if self._tp_delay[i] > 0:
                    self._tp_delay[i] -= 1
                    if self._tp_delay[i] == 0:
                        self._send_teleport(i)
                    self._prev_s[i] = s
                    new_obs[i] = self._build_obs(car, sp, geom, self.prev_action[i])
                    continue
                self._wait_t[i] += self.dt
                near = abs(s - self._target_s[i]) < 30.0
                if self._wait_t[i] >= self.cfg.teleport_settle_s and near:
                    self._waiting[i] = False
                    self._wait_t[i] = 0.0
                    self._begin_episode(i, s, coll)
                    started[i] = True
                elif self._wait_t[i] > 3.0:
                    self._send_teleport(i)  # CSP missed it; try again
                    self._wait_t[i] = 0.0
                self._prev_s[i] = s
                new_obs[i] = self._build_obs(car, sp, geom, self.prev_action[i])
                continue
            if self._waiting[i]:
                self._wait_t[i] += self.dt
                back = s < self._prev_s[i] - 0.25 * length
                if back or self._wait_t[i] > self.cfg.wait_timeout_s:
                    if not back:
                        print(
                            f"[acrl.env] car {self.cars[i]}: no reset after "
                            f"{self.cfg.wait_timeout_s:.0f}s, resuming anyway",
                            flush=True,
                        )
                    self._waiting[i] = False
                    self._wait_t[i] = 0.0
                    self._begin_episode(i, s, coll)
                    started[i] = True
                self._prev_s[i] = s
                new_obs[i] = self._build_obs(car, sp, geom, self.prev_action[i])
                continue

            # ---- Teleport detected between samples -------------------------
            if s < self._prev_s[i] - 0.25 * length:
                finished = self._prev_s[i] >= self.finish_s - 10.0
                reward[i], _ = compute_reward(
                    self.cfg.reward,
                    ds=0.0,
                    lateral=lateral,
                    heading=heading,
                    action=actions[i],
                    prev_action=self.prev_action[i],
                    off_track=False,
                    speed_ms=speed_ms,
                    crashed=not finished,
                    finished=finished,
                )
                terminated[i] = True
                info["finished"][i] = finished
                info["crashed"][i] = not finished
                self._accumulate(i, reward[i])
                self._record_episode(i, finished)
                self._enter_wait(i, s, coll)
                new_obs[i] = self._build_obs(car, sp, geom, self.prev_action[i])
                continue

            ds = s - self._prev_s[i]

            # Off-track: fewer than min_wheels_on_track wheels on valid track
            # surface (verified live: the bits drop to 0 on Akina's grass).
            wl, wr = self.spline.width_at(sp)
            half = wr if lateral > 0.0 else wl
            wheels_on = bin(int(car.wheels_valid_surface) & 0xF).count("1")
            off = (wheels_on < self.cfg.min_wheels_on_track
                   or abs(lateral) > half + self.cfg.off_track_margin_m)
            self._off_t[i] = self._off_t[i] + self.dt if off else 0.0
            collided = self._collision(i, coll, cdepth, speed_ms)
            crashed = collided or self._off_t[i] > self.cfg.crash_grace_s

            finished = s >= self.finish_s and self._prev_s[i] < self.finish_s

            if speed_ms < self.cfg.stuck_speed_ms:
                self._stuck_t[i] += self.dt
            else:
                self._stuck_t[i] = 0.0
            stuck = self._stuck_t[i] > self.cfg.stuck_seconds
            self._episode_t[i] += self.dt
            timeout = self._episode_t[i] > self.cfg.max_episode_s

            reward[i], _ = compute_reward(
                self.cfg.reward,
                ds=ds,
                lateral=lateral,
                heading=heading,
                action=actions[i],
                prev_action=self.prev_action[i],
                off_track=off,
                speed_ms=speed_ms,
                crashed=crashed,
                finished=finished,
                steer_excess=abs(float(requested_steer[i]) - float(actions[i, 0])),
                front_nd_slip=max(float(car.wheels[0].nd_slip), float(car.wheels[1].nd_slip)),
                rear_nd_slip=max(float(car.wheels[2].nd_slip), float(car.wheels[3].nd_slip)),
            )

            info["progress_m"][i] = ds
            info["lateral_m"][i] = lateral
            info["speed_ms"][i] = speed_ms
            info["off_track"][i] = off
            self._accumulate(i, reward[i])

            if stuck and not (finished or crashed):
                reward[i] -= self.cfg.reward.crash / self.cfg.reward.scale
            if finished or crashed or stuck:
                terminated[i] = True
                info["finished"][i] = finished
                info["crashed"][i] = crashed
                if not finished:
                    why = "collision" if collided else ("offtrack" if crashed else "stuck")
                    self._log_crash(s, why)
                self._record_episode(i, finished)
                self._enter_wait(i, s, coll)
            elif timeout:
                truncated[i] = True
                self._record_episode(i, False)
                self._begin_episode(i, s, coll)
                started[i] = True
            else:
                self._prev_s[i] = s
                self._prev_coll[i] = coll

            new_obs[i] = self._build_obs(
                car, sp, geom, np.zeros(3, dtype=np.float32) if started[i] else actions[i]
            )

        self.obs = new_obs
        self.prev_action = actions.copy()
        self.prev_action[started] = 0.0

        info["episodes"] = self._episodes.copy()
        info["applied_action"] = actions
        return StepResult(new_obs, reward, terminated, truncated, valid, info)

    # -- episode bookkeeping ------------------------------------------------

    def _begin_episode(self, i: int, s: float, coll: int) -> None:
        self._prev_s[i] = s
        self._prev_coll[i] = coll
        self._hit_t[i] = -1.0
        self._episode_t[i] = 0.0
        self._off_t[i] = 0.0
        self._stuck_t[i] = 0.0
        self._ep_return[i] = 0.0
        self._ep_len[i] = 0
        self._episodes[i] += 1
        self.prev_action[i] = 0.0

    def _enter_wait(self, i: int, s: float, coll: int) -> None:
        self._waiting[i] = True
        self._wait_t[i] = 0.0
        self._prev_s[i] = s
        self._prev_coll[i] = coll
        if self._can_teleport and self._tp_delay[i] == 0:
            self._send_teleport(i)

    def _send_teleport(self, i: int) -> None:
        lo = float(self.cfg.start_point)
        hi = max(lo, float(self.cfg.random_start_max) * float(self.cfg.finish_point))
        sp = float(self._rng.uniform(lo, hi))
        pos, tangent = self.spline.sample_world(sp)
        pos = np.asarray(pos, dtype=np.float64) + np.array([0.0, 0.5, 0.0])
        self._target_s[i] = sp * self.spline.length
        self.backend.teleport(self.cars[i], pos, tangent)

    def _accumulate(self, i: int, r: float) -> None:
        self._ep_return[i] += r
        self._ep_len[i] += 1

    CRASH_BIN_M = 100.0

    def _log_crash(self, s_m: float, why: str) -> None:
        """Count crashes per 100 m of track, by cause (see Trainer: crashes.csv)."""
        b = int(max(0.0, s_m) // self.CRASH_BIN_M)
        row = self.crash_bins.setdefault(b, {"offtrack": 0, "collision": 0, "stuck": 0})
        row[why] += 1

    def _collision(self, i: int, coll: int, depth: float, speed_ms: float) -> bool:
        """True if a contact was a real impact, not a scrape (see EnvConfig)."""
        c = self.cfg
        touching = coll > self._prev_coll[i] and depth > c.collision_min_depth_m
        if touching and depth > c.collision_hard_depth_m:
            self._hit_t[i] = -1.0
            return True
        if self._hit_t[i] < 0.0:
            if not touching:
                return False
            self._hit_t[i], self._hit_speed[i] = 0.0, speed_ms
        else:
            self._hit_t[i] += self.dt
        if self._hit_speed[i] - speed_ms > c.collision_speed_loss_ms:
            self._hit_t[i] = -1.0
            return True
        if self._hit_t[i] > c.collision_window_s:
            self._hit_t[i] = -1.0
        return False

    def _record_episode(self, i: int, finished: bool) -> None:
        self._completed.append(
            {
                "car": self.cars[i],
                "return": float(self._ep_return[i]),
                "length": int(self._ep_len[i]),
                "finished": bool(finished),
            }
        )

    # -- metrics ------------------------------------------------------------

    def stats(self) -> dict:
        active = ~self._waiting
        done = list(self._completed)
        return {
            "steps": self.steps,
            "transitions": self.total_transitions,
            "episodes": int(self._episodes.sum()),
            "waiting": int(self._waiting.sum()),
            "running": int(active.sum()),
            "finished": sum(1 for e in done if e["finished"]),
            "crashed": sum(1 for e in done if not e["finished"]),
            "ep_len_mean": float(np.mean([e["length"] for e in done])) if done else 0.0,
            "ep_return_mean": float(np.mean([e["return"] for e in done])) if done else 0.0,
            "ep_return_last": float(done[-1]["return"]) if done else 0.0,
        }
