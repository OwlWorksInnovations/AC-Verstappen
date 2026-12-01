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

    # Crash-focused resets (curriculum). The env tracks passes and failures per
    # 100 m bin, so it knows the crash *rate* of every stretch rather than the
    # raw count (raw counts mostly follow where the cars were sent). A
    # `focus_share` fraction of resets then starts 1x..2x `focus_runup_m` before
    # a bin whose failure rate is above the track median; the rest stay uniform
    # so nothing is forgotten and the statistics never lock in. `focus_forget`
    # decays both counts once per completed episode: a fixed corner loses its
    # priority on its own, and the next worst spot takes over.
    focus_resets: bool = True
    focus_share: float = 0.65
    focus_runup_m: float = 200.0
    focus_forget: float = 0.998
    focus_prior: float = 25.0
    # Wait until the average 100 m bin has ~this many passes before trusting
    # the estimates; otherwise the first crash would steer the whole curriculum.
    focus_warmup_passes: float = 20.0
    focus_power: float = 2.0
    focus_max_share: float = 0.15
    # A failure this soon after the start is a teleport artefact, not a corner.
    focus_min_dist_m: float = 50.0

    # Static corner-entry curriculum + rolling starts. Spawns a share of
    # episodes directly at entry/apex states of sharp corners with varied
    # entry speeds, using a brief automated launch along the spline before
    # handing control to the policy.
    corner_resets: bool = True
    corner_share: float = 0.35
    corner_curv_threshold: float = 0.012
    corner_min_sep_m: float = 80.0
    corner_entry_min_m: float = 20.0
    corner_entry_max_m: float = 85.0
    rolling_launch: bool = True
    corner_speed_min_ms: float = 12.0
    corner_speed_max_ms: float = 26.0
    launch_max_s: float = 6.0
    launch_accel_est_ms2: float = 3.8

    # Track sectors for speed-gated checkpoint bonuses and split-time logging.
    n_sectors: int = 8
    sector_bonus_min_dist_m: float = 100.0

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
        self._ep_off_steps = np.zeros(n, dtype=np.int64)
        self._completed: deque[dict] = deque(maxlen=512)
        self._recent_off_steps: deque[tuple[int, int]] = deque(maxlen=2000)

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
        # Session-cumulative passes per 100 m bin (for the crash rate in
        # crashes.csv). Unlike the focus counters below, this one is not decayed
        # and is not used for sampling.
        self.pass_bins: dict[int, int] = {}

        # Focus sampler state. `_focus_*` are decayed so the curriculum follows
        # the current policy; the start bin/kind of each agent's current episode
        # is remembered so the outcome can be credited to it.
        self._focus_nbins = max(1, int(np.ceil(self.spline.length / self.CRASH_BIN_M)))
        self._focus_pass = np.zeros(self._focus_nbins, dtype=np.float64)
        self._focus_fail = np.zeros(self._focus_nbins, dtype=np.float64)
        self._start_bin = np.zeros(n, dtype=np.int64)
        self._start_s = np.zeros(n, dtype=np.float64)
        self._start_focus = np.zeros(n, dtype=bool)
        # Uniform-only outcome window, used to score best.pt once resets are
        # biased (focused runs deliberately start before hard corners).
        self._completed_uniform: deque[dict] = deque(maxlen=512)
        self._start_lo_s = float(cfg.start_point) * spline.length
        self._start_hi_s = max(
            self._start_lo_s,
            float(cfg.random_start_max) * float(cfg.finish_point) * spline.length,
        )

        # Corner-entry curriculum & rolling-launch state.
        self._corners = spline.find_corners(
            min_curv=float(cfg.corner_curv_threshold),
            min_separation_m=float(cfg.corner_min_sep_m),
            lo_m=self._start_lo_s + 20.0,
            hi_m=self._start_hi_s,
        )
        self._launching = np.zeros(n, dtype=bool)
        self._launch_t = np.zeros(n, dtype=np.float64)
        self._launch_release_s = np.zeros(n, dtype=np.float64)
        self._launch_target_v = np.zeros(n, dtype=np.float64)
        self._launch_action = np.zeros((n, ACTION_DIM), dtype=np.float32)
        self._ep_rolled = np.zeros(n, dtype=bool)
        self._ep_init_action = np.zeros((n, ACTION_DIM), dtype=np.float32)

        # Sector boundaries and split-time tracking.
        self.n_sectors = max(1, int(cfg.n_sectors))
        self._sector_edges = np.linspace(self._start_lo_s, self.finish_s, self.n_sectors + 1)
        self._sector_idx = np.zeros(n, dtype=np.int64)
        self._sector_seg_s = np.zeros(n, dtype=np.float64)
        self._sector_seg_t = np.zeros(n, dtype=np.float64)
        self._sector_full = np.zeros(n, dtype=bool)
        self._sector_splits: list[deque[float]] = [
            deque(maxlen=256) for _ in range(self.n_sectors)
        ]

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
            self._launching[i] = False
            self._launch_t[i] = 0.0
            self._launch_release_s[i] = 0.0
            self._launch_target_v[i] = 0.0
            self._launch_action[i] = 0.0
            self._ep_rolled[i] = False
            self._ep_init_action[i] = 0.0
            self._ep_return[i] = 0.0
            self._ep_len[i] = 0
            self._ep_off_steps[i] = 0
            self._init_sector(i, s)
            if self._can_teleport:
                # Cars spawn in the pits; put every one on the road first,
                # two cars per control tick.
                self._tp_delay[i] = i // 2
                self._enter_wait(i, s, int(car.collision_counter))
        self.prev_action[:] = 0.0
        self.steps = 0
        return self.obs.copy()

    def _compute_launch_action(
        self, i: int, sp: float, lateral: float, heading: float, speed_ms: float
    ) -> np.ndarray:
        """Simple spline-following controller used only during rolling-start launch."""
        curv = self.spline.curvature_at(sp, 10.0)
        steer = float(np.clip(-0.22 * lateral - 1.5 * heading + 6.0 * curv, -1.0, 1.0))
        if self.cfg.max_steer_rate > 0.0:
            d = self.cfg.max_steer_rate * self.dt
            prev = float(self._launch_action[i, 0])
            steer = float(np.clip(steer, prev - d, prev + d))
        dv = float(self._launch_target_v[i] - speed_ms)
        if dv > 0.5:
            throttle = min(1.0, 0.35 + 0.3 * dv)
            brake = 0.0
        elif dv < -1.5:
            throttle = 0.0
            brake = min(0.8, -0.15 * dv)
        else:
            throttle = 0.25
            brake = 0.0
        return np.array([steer, throttle, brake], dtype=np.float32)

    def _step_sectors(self, i: int, s: float) -> float | None:
        """Advance sector state on forward progress; return speed if a bonus boundary was crossed."""
        bonus_speed: float | None = None
        k = int(self._sector_idx[i])
        while k < self.n_sectors and s >= self._sector_edges[k + 1]:
            edge_s = float(self._sector_edges[k + 1])
            seg_dist = edge_s - float(self._sector_seg_s[i])
            seg_dt = float(self._episode_t[i] - self._sector_seg_t[i])
            if seg_dist >= self.cfg.sector_bonus_min_dist_m and seg_dt > 0.0:
                bonus_speed = seg_dist / max(seg_dt, self.dt)
            if self._sector_full[i] and seg_dt > 0.0:
                self._sector_splits[k].append(seg_dt)
            k += 1
            self._sector_idx[i] = k
            self._sector_seg_s[i] = edge_s
            self._sector_seg_t[i] = float(self._episode_t[i])
            self._sector_full[i] = True
        return bonus_speed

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

        valid = ~(self._waiting | self._launching)

        for i in range(self.n):
            if self._waiting[i]:
                self.backend.write_controls(self.cars[i], 0.0, 0.0, 1.0)
            elif self._launching[i]:
                la = self._launch_action[i]
                self.backend.write_controls(
                    self.cars[i], float(la[0]), float(la[1]), float(la[2])
                )
            else:
                self.backend.write_controls(
                    self.cars[i],
                    float(actions[i, 0]),
                    float(actions[i, 1]),
                    float(actions[i, 2]),
                )

        self.backend.advance(self.dt)
        self.steps += 1
        n_valid = int(valid.sum())
        self.total_transitions += n_valid

        n = self.n
        new_obs = np.empty((n, obs_mod.OBS_DIM), dtype=np.float32)
        reward = np.zeros(n, dtype=np.float64)
        terminated = np.zeros(n, dtype=bool)
        truncated = np.zeros(n, dtype=bool)
        started = np.zeros(n, dtype=bool)
        off_valid_count = 0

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

            # ---- WAITING: hold the brakes until teleport completes ----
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
                    if self._launch_release_s[i] > s and self._launch_target_v[i] > 0.0:
                        self._launching[i] = True
                        self._launch_t[i] = 0.0
                        self._off_t[i] = 0.0
                        self._hit_t[i] = -1.0
                        self._prev_s[i] = s
                        self._prev_coll[i] = coll
                        self._launch_action[i] = 0.0
                        self._launch_action[i] = self._compute_launch_action(
                            i, sp, lateral, heading, speed_ms
                        )
                        new_obs[i] = self._build_obs(car, sp, geom, self._launch_action[i])
                        continue
                    self._begin_episode(i, s, coll, focus=self._start_focus[i])
                    started[i] = True
                elif self._wait_t[i] > 3.0:
                    self._send_teleport(i)  # CSP missed it; try again
                    self._wait_t[i] = 0.0
                self._prev_s[i] = s
                new_obs[i] = self._build_obs(car, sp, geom, self._ep_init_action[i] if started[i] else self.prev_action[i])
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
                new_obs[i] = self._build_obs(car, sp, geom, self._ep_init_action[i] if started[i] else self.prev_action[i])
                continue

            # ---- LAUNCHING: rolling start up to corner entry/apex ----
            if self._launching[i]:
                self._launch_t[i] += self.dt
                wl, wr = self.spline.width_at(sp)
                half = wr if lateral > 0.0 else wl
                wheels_on = bin(int(car.wheels_valid_surface) & 0xF).count("1")
                off_launch = (
                    wheels_on < self.cfg.min_wheels_on_track
                    or abs(lateral) > half + self.cfg.off_track_margin_m
                )
                self._off_t[i] = self._off_t[i] + self.dt if off_launch else 0.0
                coll_launch = self._collision(i, coll, cdepth, speed_ms)
                if (
                    s < self._prev_s[i] - 0.25 * length
                    or coll_launch
                    or self._off_t[i] > self.cfg.crash_grace_s
                ):
                    self._launching[i] = False
                    self._enter_wait(i, s, coll)
                    new_obs[i] = self._build_obs(car, sp, geom, np.zeros(3, dtype=np.float32))
                    continue

                la = self._compute_launch_action(i, sp, lateral, heading, speed_ms)
                self._launch_action[i] = la
                reached_entry = s >= self._launch_release_s[i]
                reached_speed_near = (
                    s >= self._launch_release_s[i] - 10.0
                    and speed_ms >= self._launch_target_v[i] * 0.95
                )
                timed_out = self._launch_t[i] >= self.cfg.launch_max_s
                if reached_entry or reached_speed_near or timed_out:
                    self._launching[i] = False
                    self._begin_episode(
                        i,
                        s,
                        coll,
                        focus=self._start_focus[i],
                        rolled=True,
                        initial_action=la,
                    )
                    started[i] = True
                    new_obs[i] = self._build_obs(car, sp, geom, la)
                    continue

                self._prev_s[i] = s
                self._prev_coll[i] = coll
                new_obs[i] = self._build_obs(car, sp, geom, la)
                continue

            # ---- Teleport detected between samples -------------------------
            if s < self._prev_s[i] - 0.25 * length:
                finished = self._prev_s[i] >= self.finish_s - 10.0
                v_tan = self.spline.tangent_speed(car.velocity, sp)
                max_curv = self.spline.max_curvature_ahead(sp, obs_mod.LOOKAHEAD_M)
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
                    v_tangent=v_tan,
                    max_curv_ahead=max_curv,
                )
                terminated[i] = True
                info["finished"][i] = finished
                info["crashed"][i] = not finished
                self._accumulate(i, reward[i], off_track=False)
                # `s` is already the post-jump position; the stretch that was
                # actually driven ends at the previous sample.
                self._record_episode(i, finished, self._prev_s[i])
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
            if off:
                off_valid_count += 1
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

            sector_speed = self._step_sectors(i, s)
            v_tan = self.spline.tangent_speed(car.velocity, sp)
            max_curv = self.spline.max_curvature_ahead(sp, obs_mod.LOOKAHEAD_M)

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
                v_tangent=v_tan,
                max_curv_ahead=max_curv,
                sector_speed_ms=sector_speed,
            )

            info["progress_m"][i] = ds
            info["lateral_m"][i] = lateral
            info["speed_ms"][i] = speed_ms
            info["off_track"][i] = off
            self._accumulate(i, reward[i], off_track=off)

            if stuck and not (finished or crashed):
                reward[i] -= self.cfg.reward.crash / self.cfg.reward.scale
            if finished or crashed or stuck:
                terminated[i] = True
                info["finished"][i] = finished
                info["crashed"][i] = crashed
                if not finished:
                    why = "collision" if collided else ("offtrack" if crashed else "stuck")
                    self._log_crash(s, why)
                self._record_episode(i, finished, s)
                self._enter_wait(i, s, coll)
            elif timeout:
                truncated[i] = True
                self._record_episode(i, False, s)
                self._begin_episode(i, s, coll)
                started[i] = True
            else:
                self._prev_s[i] = s
                self._prev_coll[i] = coll

            new_obs[i] = self._build_obs(
                car,
                sp,
                geom,
                self._ep_init_action[i] if started[i] else actions[i],
            )

        if n_valid > 0:
            self._recent_off_steps.append((off_valid_count, n_valid))

        self.obs = new_obs
        self.prev_action = actions.copy()
        if started.any():
            self.prev_action[started] = self._ep_init_action[started]

        info["episodes"] = self._episodes.copy()
        info["applied_action"] = actions
        return StepResult(new_obs, reward, terminated, truncated, valid, info)

    # -- episode bookkeeping ------------------------------------------------

    def _init_sector(self, i: int, s: float) -> None:
        k = int(
            np.clip(
                np.searchsorted(self._sector_edges, s, side="right") - 1,
                0,
                self.n_sectors - 1,
            )
        )
        self._sector_idx[i] = k
        self._sector_seg_s[i] = s
        self._sector_seg_t[i] = 0.0
        self._sector_full[i] = abs(s - float(self._sector_edges[k])) < 5.0

    def _begin_episode(
        self,
        i: int,
        s: float,
        coll: int,
        focus: bool = False,
        rolled: bool = False,
        initial_action: np.ndarray | None = None,
    ) -> None:
        self._prev_s[i] = s
        self._prev_coll[i] = coll
        self._hit_t[i] = -1.0
        self._episode_t[i] = 0.0
        self._off_t[i] = 0.0
        self._stuck_t[i] = 0.0
        self._ep_return[i] = 0.0
        self._ep_len[i] = 0
        self._ep_off_steps[i] = 0
        self._episodes[i] += 1
        self._start_s[i] = s
        self._start_bin[i] = self._bin_of(s)
        self._start_focus[i] = bool(focus)
        self._ep_rolled[i] = bool(rolled)
        self._init_sector(i, s)
        if initial_action is None:
            self._ep_init_action[i] = 0.0
            self.prev_action[i] = 0.0
        else:
            self._ep_init_action[i] = initial_action
            self.prev_action[i] = initial_action

    def _enter_wait(self, i: int, s: float, coll: int) -> None:
        self._waiting[i] = True
        self._wait_t[i] = 0.0
        self._launching[i] = False
        self._launch_t[i] = 0.0
        self._launch_release_s[i] = 0.0
        self._launch_target_v[i] = 0.0
        self._prev_s[i] = s
        self._prev_coll[i] = coll
        if self._can_teleport and self._tp_delay[i] == 0:
            self._send_teleport(i)

    def _send_teleport(self, i: int) -> None:
        s, focus, release_s, target_v = self._pick_start_plan()
        pos, tangent = self.spline.sample_world(s / self.spline.length)
        pos = np.asarray(pos, dtype=np.float64) + np.array([0.0, 0.5, 0.0])
        self._target_s[i] = s
        # Consumed by `_begin_episode` / launch once the car has settled.
        self._start_focus[i] = focus
        self._launch_release_s[i] = 0.0 if release_s is None else float(release_s)
        self._launch_target_v[i] = 0.0 if target_v is None else float(target_v)
        self.backend.teleport(self.cars[i], pos, tangent)

    def _accumulate(self, i: int, r: float, *, off_track: bool = False) -> None:
        self._ep_return[i] += r
        self._ep_len[i] += 1
        if off_track:
            self._ep_off_steps[i] += 1

    CRASH_BIN_M = 100.0

    def _bin_of(self, s_m: float) -> int:
        return int(np.clip(s_m // self.CRASH_BIN_M, 0, self._focus_nbins - 1))

    def _pick_start_plan(self) -> tuple[float, bool, float | None, float | None]:
        """Return (teleport_s, is_focused, launch_release_s, launch_target_v)."""
        c = self.cfg
        lo, hi = self._start_lo_s, self._start_hi_s
        if c.corner_resets and len(self._corners) > 0 and self._rng.random() < c.corner_share:
            apex_s = float(self._rng.choice(self._corners))
            entry_off = float(self._rng.uniform(c.corner_entry_min_m, c.corner_entry_max_m))
            release_s = float(np.clip(apex_s - entry_off, lo, hi))
            target_v = float(self._rng.uniform(c.corner_speed_min_ms, c.corner_speed_max_ms))
            if c.rolling_launch and self._can_teleport:
                accel_dist = (target_v * target_v) / (
                    2.0 * max(c.launch_accel_est_ms2, 0.5)
                ) + 15.0
                tp_s = max(lo, release_s - accel_dist)
                return float(tp_s), True, release_s, target_v
            tp_s = max(lo, release_s - 60.0)
            return float(tp_s), True, None, None
        s, focus = self._pick_start_s()
        return s, focus, None, None

    def _pick_start_s(self) -> tuple[float, bool]:
        """Start position (metres along the spline) and whether it is focused."""
        c = self.cfg
        lo, hi = self._start_lo_s, self._start_hi_s
        if not c.focus_resets or self._rng.random() >= c.focus_share:
            return float(self._rng.uniform(lo, hi)), False
        p = self.focus_weights()
        if p is None:
            return float(self._rng.uniform(lo, hi)), False
        b = int(self._rng.choice(len(p), p=p))
        # Aim at a point inside the bad bin, then back off so the car arrives
        # at it with speed instead of being dropped on the apex at 0 km/h. The
        # run-up is 1x..2x focus_runup_m so entry speed is not always the same.
        c0, c1 = b * self.CRASH_BIN_M, (b + 1) * self.CRASH_BIN_M
        lo_c = min(max(c0, lo + 1.0), c1)   # never aim on the start line itself
        corner = float(self._rng.uniform(lo_c, c1)) if c1 > lo_c else c1
        runup = c.focus_runup_m * float(self._rng.uniform(1.0, 2.0))
        start = corner - runup
        if start < lo:
            # Bad stretch too close to the start line for a full run-up: use a
            # random shorter one, so resets do not all pile on one pad.
            start = float(self._rng.uniform(lo, max(lo, corner)))
        return float(min(start, hi)), True

    def focus_weights(self) -> np.ndarray | None:
        """Probability per 100 m bin, or None to fall back to uniform.

        Failure rate per bin is passes-normalised, so sending more cars at a
        corner does not by itself make it look worse. Bins are only eligible if
        a car can start inside the allowed start range.
        """
        c = self.cfg
        n = len(self._focus_pass)
        if n != self._focus_nbins or n == 0:
            return None
        bin_start = np.arange(n) * self.CRASH_BIN_M
        mask = (bin_start + self.CRASH_BIN_M >= self._start_lo_s) & (
            bin_start <= self._start_hi_s
        )
        total = float(self._focus_pass.sum())
        if not mask.any() or total < c.focus_warmup_passes * float(mask.sum()):
            return None
        base = float(self._focus_fail.sum()) / max(total, 1e-9)
        prior = c.focus_prior
        rate = (self._focus_fail + prior * base) / (self._focus_pass + prior)
        # 100 m bins are noisy; a corner's failure spills into its neighbours.
        smooth = rate.copy()
        smooth[1:-1] = 0.25 * rate[:-2] + 0.5 * rate[1:-1] + 0.25 * rate[2:]
        ref = float(np.median(smooth[mask]))
        excess = np.where(mask, np.maximum(smooth - ref, 0.0), 0.0)
        w = excess ** max(c.focus_power, 0.1)
        total_w = float(w.sum())
        if not np.isfinite(total_w) or total_w <= 0.0:
            return None
        p = w / total_w
        # No single 100 m spot may swallow the whole focused share: blend with
        # a uniform distribution *over the eligible bins* until the peak is
        # under focus_max_share. This is what keeps the curriculum from
        # ping-ponging between two corners.
        n_ok = int(mask.sum())
        cap = min(max(float(c.focus_max_share), 1.0 / n_ok), 1.0)
        peak = float(p.max())
        if peak > cap:
            a = (cap - 1.0 / n_ok) / max(peak - 1.0 / n_ok, 1e-12)
            p = a * p + (1.0 - a) * mask / n_ok
        return p

    def focus_rate_by_bin(self) -> dict[int, float]:
        """Current (decayed) crashes per pass for each 100 m bin.

        This is what `focus_weights` scores; it moves as the policy changes,
        unlike the cumulative counts in `crash_bins`."""
        return {
            b: float(f / p)
            for b, (p, f) in enumerate(zip(self._focus_pass, self._focus_fail))
            if p > 0.0
        }

    def focus_worst_bin(self, min_passes: float = 25.0) -> tuple[int, float] | None:
        """(bin, current failure rate) of the worst stretch, or None."""
        best: tuple[int, float] | None = None
        for b, (p, f) in enumerate(zip(self._focus_pass, self._focus_fail)):
            if p < min_passes:
                continue
            r = float(f / p)
            if best is None or r > best[1]:
                best = (b, r)
        return best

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

    def _record_episode(self, i: int, finished: bool, s_end: float = -1.0) -> None:
        start_bin = int(self._start_bin[i])
        end_bin = self._bin_of(s_end) if s_end >= 0.0 else start_bin
        if end_bin < start_bin:            # jumped backwards (external reset)
            end_bin = start_bin
        travelled = s_end - self._start_s[i] if s_end >= 0.0 else 0.0

        # Exposure: one pass per 100 m bin the car covered.
        self._focus_pass *= self.cfg.focus_forget
        self._focus_fail *= self.cfg.focus_forget
        self._focus_pass[start_bin:end_bin + 1] += 1.0
        for b in range(start_bin, end_bin + 1):
            self.pass_bins[b] = self.pass_bins.get(b, 0) + 1
        # Credit the failure to where it happened -- unless it happened right
        # off a stationary teleport pad, which says nothing about that corner.
        if not finished and (self._ep_rolled[i] or travelled >= self.cfg.focus_min_dist_m):
            self._focus_fail[end_bin] += 1.0

        entry = {
            "car": self.cars[i],
            "return": float(self._ep_return[i]),
            "length": int(self._ep_len[i]),
            "off_steps": int(self._ep_off_steps[i]),
            "finished": bool(finished),
            "focus": bool(self._start_focus[i]),
        }
        self._completed.append(entry)
        if not entry["focus"]:
            self._completed_uniform.append(entry)

    # -- metrics ------------------------------------------------------------

    def stats(self) -> dict:
        active = ~(self._waiting | self._launching)
        done = list(self._completed)
        uni = list(self._completed_uniform)
        off_sum = sum(o for o, _ in self._recent_off_steps)
        valid_sum = sum(v for _, v in self._recent_off_steps)
        sector_splits = [
            float(np.mean(q)) if q else 0.0 for q in self._sector_splits
        ]
        known_splits = [s for s, q in zip(sector_splits, self._sector_splits) if q]
        return {
            "steps": self.steps,
            "transitions": self.total_transitions,
            "episodes": int(self._episodes.sum()),
            "waiting": int(self._waiting.sum()),
            "launching": int(self._launching.sum()),
            "running": int(active.sum()),
            "finished": sum(1 for e in done if e["finished"]),
            "crashed": sum(1 for e in done if not e["finished"]),
            "finished_uniform": sum(1 for e in uni if e["finished"]),
            "crashed_uniform": sum(1 for e in uni if not e["finished"]),
            "finished_focus": sum(1 for e in done if e["finished"] and e["focus"]),
            "crashed_focus": sum(1 for e in done if not e["finished"] and e["focus"]),
            "ep_len_mean": float(np.mean([e["length"] for e in done])) if done else 0.0,
            "ep_return_mean": float(np.mean([e["return"] for e in done])) if done else 0.0,
            "ep_return_last": float(done[-1]["return"]) if done else 0.0,
            "off_track_rate": float(off_sum / valid_sum) if valid_sum > 0 else 0.0,
            "sector_splits_s": sector_splits,
            "sector_time_mean_s": float(np.mean(known_splits)) if known_splits else 0.0,
        }
