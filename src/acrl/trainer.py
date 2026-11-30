"""Training loop.

Collects transitions from every car in the session into one replay buffer and
runs QR-SAC updates. Because all cars share the policy, `total_steps` counts
*environment* steps: with 39 cars each step yields up to 39 transitions.

Real-time budget: at 60 Hz and 39 cars, 50k env steps is ~14 minutes of wall
clock and ~2M transitions. That is the practical ceiling for one AC session.
"""

from __future__ import annotations

import copy
import csv
import json
import threading
import time
from pathlib import Path

import numpy as np

from . import obs as obs_mod
from .config import Config
from .env import ACTION_DIM, AcVecEnv
from .sac import ReplayBuffer, SACAgent, resolve_device


class Trainer:
    def __init__(
        self,
        env: AcVecEnv,
        agent: SACAgent,
        cfg: Config,
        *,
        run_dir: str | Path | None = None,
        seed: int | None = None,
        verbose: bool = True,
    ):
        self.env = env
        self.agent = agent
        self.cfg = cfg
        self.seed = cfg.train.seed if seed is None else seed
        self.verbose = verbose
        self.rng = np.random.default_rng(self.seed)

        self.run_dir = Path(run_dir or cfg.train.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.buffer = ReplayBuffer(
            cfg.sac.buffer_size, obs_mod.OBS_DIM, ACTION_DIM
        )

        self.env_steps = 0
        self.transitions = 0
        self._grad_accum = 0.0
        self._recent_rewards: list[float] = []
        self._log_rows: list[dict] = []
        self._t0 = time.perf_counter()
        self._session_start_steps = 0
        self._last_save = 0

        # Asynchronous learner: SAC updates run in a background thread so the
        # 60 Hz control loop never waits on a gradient step. The control loop
        # acts with a snapshot of the actor that is refreshed every
        # `actor_sync_every` updates.
        self.async_learner = bool(getattr(cfg.train, "async_learner", True))
        self.sync_every = int(getattr(cfg.train, "actor_sync_every", 50))
        self._buf_lock = threading.Lock()
        self._net_lock = threading.Lock()
        self._stop = threading.Event()
        self._learner_err: BaseException | None = None
        self._act_actor = copy.deepcopy(agent.actor) if self.async_learner else agent.actor

        # Centre-line fade state (see TrainConfig.fade_*). Saved in latest.pt.
        rw = self.env.cfg.reward
        self._fade_base = (float(rw.lateral), float(rw.heading))
        self._fade_start: int | None = None
        self._fade_stable = 0

        # Best model by finish rate (mean of the last BEST_WINDOW reports, so
        # one lucky report does not count). Saved as best.pt; value kept in
        # latest.pt so a resume does not overwrite a better earlier model.
        self._recent_rates: list[float] = []
        self._best_rate = -1.0

    # -- logging ------------------------------------------------------------

    def _log(self, msg: str) -> None:
        if self.verbose:
            elapsed = time.perf_counter() - self._t0
            print(f"[train {elapsed:7.1f}s] {msg}", flush=True)

    def _record(self, row: dict) -> None:
        self._log_rows.append(row)
        path = self.run_dir / "metrics.csv"
        write_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    # -- checkpointing ------------------------------------------------------

    def save(self, name: str = "latest.pt") -> Path:
        path = self.run_dir / name
        self.agent.save(
            path,
            extra={
                "stage": "sac",
                "fade_start": self._fade_start,
                "best_rate": self._best_rate,
                "env_steps": self.env_steps,
                "transitions": self.transitions,
                "config": {
                    "env": self.cfg.env.__dict__,
                    "sac": self.cfg.sac.__dict__,
                    "net": self.cfg.net.__dict__,
                },
            },
        )
        return path

    # -- main loop ----------------------------------------------------------

    STATE_FILE = "latest.pt"
    BUFFER_FILE = "buffer.npz"
    STOP_FILE = "STOP"

    def save_state(self) -> Path:
        """Everything needed to resume: networks, optimizers, counters, buffer."""
        with self._net_lock:
            path = self.save(self.STATE_FILE)
        with self._buf_lock:
            self.buffer.save(self.run_dir / self.BUFFER_FILE)
        return path

    BACKUP_EVERY = 100_000

    def _backup(self, path: Path) -> None:
        """Keep a copy of the model every BACKUP_EVERY steps in checkpoints/,
        so a change that makes training worse can be rolled back."""
        n = self.env_steps // self.BACKUP_EVERY
        if n == getattr(self, "_last_backup", None):
            return
        self._last_backup = n
        import shutil
        dest = self.run_dir / "checkpoints" / f"step_{self.env_steps:09d}.pt"
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(path, dest)
        self._log(f"backup -> {dest}")

    def resume(self) -> bool:
        """Load the last saved state from run_dir. Returns False if none."""
        state = self.run_dir / self.STATE_FILE
        buf = self.run_dir / self.BUFFER_FILE
        if not state.exists():
            return False
        payload = self.agent.load(state, load_optimizers=True)
        self.env_steps = int(payload.get("env_steps", 0))
        self.transitions = int(payload.get("transitions", 0))
        self._last_save = self.env_steps
        self._session_start_steps = self.env_steps
        if buf.exists():
            self.buffer.load(buf)
        self._act_actor.load_state_dict(self.agent.actor.state_dict())
        self._best_rate = float(payload.get("best_rate", -1.0))
        fs = payload.get("fade_start")
        self._fade_start = int(fs) if fs is not None else None
        self._apply_fade()
        self._log(
            f"resumed from {state}: {self.env_steps} steps, {self.transitions} transitions, "
            f"buffer {len(self.buffer)}, {self.agent.stats.grad_steps} grad steps"
        )
        return True

    def run(self, total_steps: int | None = None) -> dict:
        total = self.cfg.train.total_steps if total_steps is None else total_steps
        print_every = max(1, self.cfg.train.print_every)
        save_every = max(1, self.cfg.train.save_every)
        stop_file = self.run_dir / self.STOP_FILE
        stop_file.unlink(missing_ok=True)

        obs = self.env.reset()
        self._log(
            f"start: {self.env.n} cars, obs_dim {obs_mod.OBS_DIM}, "
            f"buffer {self.cfg.sac.buffer_size}, device {self.agent.device}"
        )

        learner = None
        if self.async_learner:
            learner = threading.Thread(target=self._learner_loop, name="sac-learner", daemon=True)
            learner.start()
        reason = "done"
        try:
            reason = self._control_loop(obs, total, print_every, save_every, stop_file)
        except KeyboardInterrupt:
            reason = "interrupted (Ctrl+C)"
        except ConnectionError as e:
            reason = f"lost Assetto Corsa: {e}"
        finally:
            self._stop.set()
            if learner is not None:
                learner.join(timeout=10.0)
            # Always leave a resumable state behind, however we got here.
            self._log(f"stopping: {reason}; saving state...")
            path = self.save_state()
            stop_file.unlink(missing_ok=True)
            self._log(f"saved {path} + {self.BUFFER_FILE} ({len(self.buffer)} transitions). Safe to close.")

        if reason == "done":
            path = self.save("final.pt")
            self._log(f"done: {self.env_steps} steps, {self.transitions} transitions -> {path}")
        return self._summary()

    def _act(self, obs: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.agent.device)
            a, _, _ = self._act_actor.sample(x, deterministic=False)
        return a.cpu().numpy().astype(np.float32)

    def _learner_loop(self) -> None:
        import torch

        # Measured on a 12-thread CPU: 4 intra-op threads is fastest for these
        # small MLPs; more threads only add sync overhead.
        nt = int(self.cfg.train.num_threads) or 4
        torch.set_num_threads(nt)
        # Cap gradient updates per environment step. Uncapped, the learner ran
        # at ~28 updates/s (~0.5 per step) and the critic diverged within
        # 30k steps; it was stable for 2M steps at ~0.14. 0 = no cap.
        ratio = float(getattr(self.cfg.train, "updates_per_step", 0.0) or 0.0)
        start_steps = self.env_steps
        try:
            n = 0
            while not self._stop.is_set():
                if len(self.buffer) < self.cfg.sac.learning_starts:
                    time.sleep(0.05)
                    continue
                if ratio > 0.0 and n >= ratio * (self.env_steps - start_steps) + 20:
                    time.sleep(0.002)
                    continue
                with self._buf_lock:
                    batch = self.buffer.sample(self.cfg.sac.batch_size, self.rng)
                with self._net_lock:
                    self.agent.update(batch)
                n += 1
                if n % self.sync_every == 0:
                    with self._net_lock:
                        self._act_actor.load_state_dict(self.agent.actor.state_dict())
        except BaseException as e:  # surface it in the main thread
            self._learner_err = e
            self._stop.set()

    def _control_loop(self, obs, total, print_every, save_every, stop_file) -> str:
        while total <= 0 or self.env_steps < total:
            if self.env_steps % 30 == 0 and stop_file.exists():
                return "stop requested"
            if self._learner_err is not None:
                raise RuntimeError("SAC learner thread failed") from self._learner_err
            actions = self._act(obs)
            result = self.env.step(actions)

            # Store only transitions from running cars. Waiting cars are held
            # on the brakes and would teach the policy to stall.
            mask = result.valid
            # Store the policy's own action, not the rate-limited one. The
            # limit is part of the environment (the observation carries the
            # applied steering). Storing limited actions meant the critic only
            # ever saw small steering changes, while the actor queried it on
            # any action; its over-optimistic guesses there drove Q upward and
            # the policy collapsed into coasting (three times).
            if mask.any():
                with self._buf_lock:
                    self.buffer.add(
                        obs[mask],
                        actions[mask],
                        result.reward[mask],
                        result.obs[mask],
                        (~result.terminated[mask]).astype(np.float32),
                    )
                self.transitions += int(mask.sum())
                self._recent_rewards.extend(result.reward[mask].tolist())

            obs = result.obs
            self.env_steps += 1

            # ---- gradient updates ----
            if not self.async_learner and len(self.buffer) >= self.cfg.sac.learning_starts:
                self._grad_accum += self.cfg.sac.grad_steps_per_step
                n_grad = int(self._grad_accum)
                self._grad_accum -= n_grad
                for _ in range(n_grad):
                    batch = self.buffer.sample(self.cfg.sac.batch_size, self.rng)
                    self.agent.update(batch)

            # ---- reporting ----
            if self.env_steps % print_every == 0:
                self._report()

            if self.env_steps - self._last_save >= save_every:
                self._last_save = self.env_steps
                path = self.save_state()
                self._log(f"checkpoint -> {path} (+ buffer)")
                self._backup(path)
        return "done"

    # -- metrics ------------------------------------------------------------

    def _apply_fade(self) -> float:
        """Set the centre-line weights for the current step; returns the scale."""
        if self._fade_start is None:
            return 1.0
        c = self.cfg.train
        t = min(1.0, max(0.0, (self.env_steps - self._fade_start) / max(1, c.fade_steps)))
        scale = 1.0 + (c.fade_floor - 1.0) * t
        rw = self.env.cfg.reward
        rw.lateral = self._fade_base[0] * scale
        rw.heading = self._fade_base[1] * scale
        return scale

    def _update_fade(self, stats: dict) -> None:
        c = self.cfg.train
        if not getattr(c, "fade_centre_line", False):
            return
        if self._fade_start is None:
            ended = stats.get("finished", 0) + stats.get("crashed", 0)
            rate = stats.get("finished", 0) / ended if ended >= 256 else 0.0
            self._fade_stable = self._fade_stable + 1 if rate >= c.fade_finish_rate else 0
            if self._fade_stable >= c.fade_stable_reports:
                self._fade_start = self.env_steps
                self._log(f"finish rate stable at >= {c.fade_finish_rate:.0%}: "
                          f"fading centre-line penalties over {c.fade_steps} steps")
        self._apply_fade()

    BEST_FILE = "best.pt"
    BEST_WINDOW = 5

    def _update_best(self, stats: dict) -> None:
        ended = stats.get("finished", 0) + stats.get("crashed", 0)
        if ended < 256:
            return
        self._recent_rates.append(stats.get("finished", 0) / ended)
        self._recent_rates = self._recent_rates[-self.BEST_WINDOW:]
        if len(self._recent_rates) < self.BEST_WINDOW:
            return
        rate = sum(self._recent_rates) / len(self._recent_rates)
        if rate > self._best_rate:
            self._best_rate = rate
            with self._net_lock:
                self.save(self.BEST_FILE)
            self._log(f"new best finish rate {rate:.1%} -> {self.run_dir / self.BEST_FILE}")

    def _report(self) -> None:
        stats = self.env.stats()
        self._update_fade(stats)
        self._update_best(stats)
        sac = self.agent.stats
        recent = self._recent_rewards[-5000:]
        reward_mean = float(np.mean(recent)) if recent else 0.0
        elapsed = time.perf_counter() - self._t0
        fps = (self.env_steps - self._session_start_steps) / max(elapsed, 1e-6)
        row = {
            "env_steps": self.env_steps,
            "transitions": self.transitions,
            "episodes": stats.get("episodes", 0),
            "finished": stats.get("finished", 0),
            "crashed": stats.get("crashed", 0),
            "ep_return_mean": round(stats.get("ep_return_mean", 0.0), 3),
            "reward_mean": round(reward_mean, 4),
            "alpha": round(sac.alpha, 4),
            "critic_loss": round(sac.critic_loss, 5),
            "actor_loss": round(sac.actor_loss, 5),
            "q_mean": round(sac.q_mean, 3),
            "entropy": round(sac.entropy, 3),
            "grad_steps": sac.grad_steps,
            "fps": round(fps, 2),
            "elapsed_s": round(elapsed, 1),
            "centre_line_scale": round(self._apply_fade(), 3),  # last column: older CSVs lack it
        }
        self._record(row)
        self._write_crash_map()
        self._log(
            f"steps {self.env_steps} | trans {self.transitions} | "
            f"eps {row['episodes']} (fin {row['finished']} / crash {row['crashed']}) | "
            f"ret {row['ep_return_mean']:.1f} | r {row['reward_mean']:.3f} | "
            f"alpha {row['alpha']:.3f} | q {row['q_mean']:.1f} | "
            f"{row['fps']:.1f} steps/s"
        )

    def _write_crash_map(self) -> None:
        """runs/<run>/crashes.csv: where crashes happen, per 100 m, this session.
        Sorted by count so the worst spots are at the top."""
        bins = getattr(self.env, "crash_bins", None)
        if not bins:
            return
        step = getattr(self.env, "CRASH_BIN_M", 100.0)
        rows = sorted(bins.items(), key=lambda kv: -sum(kv[1].values()))
        total = sum(sum(v.values()) for v in bins.values())
        lines = ["from_m,to_m,crashes,share_pct,offtrack,collision,stuck"]
        for b, v in rows:
            n = sum(v.values())
            lines.append(f"{b * step:.0f},{(b + 1) * step:.0f},{n},{100 * n / total:.1f},"
                         f"{v['offtrack']},{v['collision']},{v['stuck']}")
        tmp = self.run_dir / "crashes.csv.tmp"
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(self.run_dir / "crashes.csv")

    def _summary(self) -> dict:
        stats = self.env.stats()
        summary = {
            "env_steps": self.env_steps,
            "transitions": self.transitions,
            "elapsed_s": round(time.perf_counter() - self._t0, 1),
            "env": stats,
            "sac": self.agent.stats.__dict__,
        }
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary
