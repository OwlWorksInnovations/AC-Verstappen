"""Smoke tests for the pure-Python pieces.

These run against the mock backend; they do not need Assetto Corsa, CSP, or a
GPU. They are deliberately small so they can run in CI in seconds.
"""

from __future__ import annotations

import numpy as np
import pytest

from acrl import obs, protocol as p
from acrl.env import AcVecEnv, EnvConfig
from acrl.mock import MockAC
from acrl.reward import RewardConfig, compute, terms
from acrl.sac import ReplayBuffer, SACAgent
from acrl.spline import Spline
from acrl.config import NetConfig, SACConfig


def test_struct_sizes() -> None:
    assert p.ctypes.sizeof(p.CaiCarControls) == 72
    assert p.ctypes.sizeof(p.CaiCarData) == 672
    assert p.ctypes.sizeof(p.CaiCarPublicData) == 104
    assert p.ctypes.sizeof(p.CaiWheelData) == 120
    assert p.ctypes.sizeof(p.CaiSimControlV1) == 8


def test_struct_offsets() -> None:
    assert p.CaiCarData.packet_id.offset == 0
    assert p.CaiCarData.gear.offset == 28
    assert p.CaiCarData.position.offset == 88
    assert p.CaiCarData.wheels.offset == 148
    assert p.CaiCarData.spline_position.offset == 656
    assert p.CaiCarData.collision_counter.offset == 664
    assert p.CaiCarControls.steer.offset == 12
    assert p.CaiCarControls.teleport_to.offset == 40
    assert p.CaiCarControls.autoshift_active.offset == 68


def test_spline_projection() -> None:
    sp = Spline.synthetic(length=2000.0, n=2000)
    pos, tan = sp.sample_world(0.1)
    lat, heading = sp.project(pos, tan, 0.1)
    assert abs(lat) < 1e-6
    assert abs(heading) < 1e-6


def test_reward_progress() -> None:
    cfg = RewardConfig(scale=1.0)
    r, info = compute(
        cfg,
        ds=10.0,
        lateral=0.0,
        heading=0.0,
        action=np.zeros(3),
        prev_action=np.zeros(3),
        off_track=False,
        speed_ms=20.0,
        crashed=False,
        finished=False,
    )
    assert r > 0.0
    assert info.progress_m == 10.0


def test_reward_crash_penalty() -> None:
    cfg = RewardConfig(scale=1.0)
    r_ok, _ = compute(
        cfg, ds=1.0, lateral=0.0, heading=0.0, action=np.zeros(3),
        prev_action=np.zeros(3), off_track=False, speed_ms=10.0,
        crashed=False, finished=False,
    )
    r_crash, _ = compute(
        cfg, ds=1.0, lateral=0.0, heading=0.0, action=np.zeros(3),
        prev_action=np.zeros(3), off_track=False, speed_ms=10.0,
        crashed=True, finished=False,
    )
    assert r_crash == pytest.approx(r_ok - cfg.crash / cfg.scale)


def test_reward_tangent_straight_and_sector_terms() -> None:
    cfg = RewardConfig(scale=1.0)
    # Same raw speed and ds, but aligned tangent speed beats sliding sideways.
    r_aligned, _ = compute(
        cfg, ds=0.4, lateral=0.0, heading=0.0,
        action=np.array([0.0, 1.0, 0.0]), prev_action=np.array([0.0, 1.0, 0.0]),
        off_track=False, speed_ms=25.0, crashed=False, finished=False,
        v_tangent=25.0, max_curv_ahead=0.0,
    )
    r_sideways, _ = compute(
        cfg, ds=0.4, lateral=0.0, heading=0.0,
        action=np.array([0.0, 1.0, 0.0]), prev_action=np.array([0.0, 1.0, 0.0]),
        off_track=False, speed_ms=25.0, crashed=False, finished=False,
        v_tangent=5.0, max_curv_ahead=0.0,
    )
    assert r_aligned > r_sideways

    # Braking or coasting on a straight costs more than full throttle.
    r_brake_str = terms(
        cfg, ds=0.4, lateral=0.0, heading=0.0,
        action=np.array([0.0, 0.0, 0.8]), prev_action=np.array([0.0, 0.0, 0.8]),
        off_track=False, speed_ms=25.0, crashed=False, finished=False,
        v_tangent=25.0, max_curv_ahead=0.0,
    )
    r_brake_corner = terms(
        cfg, ds=0.4, lateral=0.0, heading=0.0,
        action=np.array([0.0, 0.0, 0.8]), prev_action=np.array([0.0, 0.0, 0.8]),
        off_track=False, speed_ms=25.0, crashed=False, finished=False,
        v_tangent=25.0, max_curv_ahead=0.03,
    )
    assert r_brake_str["straight_brake"] < 0.0
    assert r_brake_corner["straight_brake"] == 0.0
    assert r_brake_str["time_penalty"] == pytest.approx(-cfg.time_penalty)

    # Speed-gated sector bonus increases with sector speed.
    t_slow = terms(
        cfg, ds=0.2, lateral=0.0, heading=0.0,
        action=np.array([0.0, 1.0, 0.0]), prev_action=np.array([0.0, 1.0, 0.0]),
        off_track=False, speed_ms=11.0, crashed=False, finished=False,
        sector_speed_ms=11.0,
    )
    t_fast = terms(
        cfg, ds=0.4, lateral=0.0, heading=0.0,
        action=np.array([0.0, 1.0, 0.0]), prev_action=np.array([0.0, 1.0, 0.0]),
        off_track=False, speed_ms=24.0, crashed=False, finished=False,
        sector_speed_ms=24.0,
    )
    assert 0.0 < t_slow["sector_bonus"] < t_fast["sector_bonus"] <= cfg.sector_bonus


def test_reward_terms_match_compute() -> None:
    cfg = RewardConfig()
    kwargs = dict(
        ds=0.42,
        lateral=1.0,
        heading=0.1,
        action=np.array([0.2, 0.8, 0.0]),
        prev_action=np.array([0.1, 0.7, 0.0]),
        off_track=False,
        speed_ms=25.0,
        crashed=False,
        finished=False,
        steer_excess=0.05,
        front_nd_slip=1.3,
        rear_nd_slip=0.5,
    )
    value, _ = compute(cfg, **kwargs)
    assert sum(terms(cfg, **kwargs).values()) == pytest.approx(value)


def test_mock_env_runs() -> None:
    sp = Spline.synthetic(length=2000.0, n=2000)
    cars = [0, 1, 2, 3]
    mock = MockAC(cars, sp, verbose=False)
    try:
        env = AcVecEnv(mock, sp, EnvConfig(control_hz=20.0), cars)
        o = env.reset()
        assert o.shape == (4, obs.OBS_DIM)
        assert np.isfinite(o).all()
        for k in range(120):
            a = np.zeros((4, 3), np.float32)
            a[:, 0] = 0.05 * np.sin(k * 0.1)
            a[:, 1] = 0.7
            r = env.step(a)
        assert r.obs.shape == (4, obs.OBS_DIM)
        assert np.isfinite(r.obs).all()
        assert np.isfinite(r.reward).all()
        assert r.valid.shape == (4,)
    finally:
        mock.close()


def test_focus_sampler_aims_at_crashing_stretch() -> None:
    """Resets should over-sample bad stretches, with a run-up and a hard cap."""
    sp = Spline.synthetic(length=2000.0, n=2000)   # 20 crash bins of 100 m
    cars = [0, 1]
    mock = MockAC(cars, sp, verbose=False)
    try:
        cfg = EnvConfig(
            focus_resets=True,
            focus_share=1.0,
            focus_runup_m=60.0,
            focus_prior=1.0,
            focus_max_share=0.5,
        )
        env = AcVecEnv(mock, sp, cfg, cars)

        # Bin 14 (1400-1500 m) fails half the time, everything else 5%.
        env._focus_pass[:] = 100.0
        env._focus_fail[:] = 5.0
        env._focus_fail[14] = 50.0
        p = env.focus_weights()
        assert p is not None
        assert int(np.argmax(p)) == 14
        assert p.max() <= 0.5 + 1e-9     # focus_max_share
        assert p.sum() == pytest.approx(1.0)
        # Most of the focused mass stays on the bad corner and its neighbours.
        assert p[12:17].sum() > 0.75

        # Without the cap the distribution is sharper; the run-up then puts
        # starts before the corner instead of on the apex at 0 km/h.
        env.cfg.focus_max_share = 1.0
        p = env.focus_weights()
        assert p[14] > 0.5
        starts = [env._pick_start_s() for _ in range(400)]
        assert all(focused for _, focused in starts)
        aimed = [s for s, _ in starts]
        # corner in [1400, 1500) plus its neighbours, run-up 1x..2x 60 m
        assert min(aimed) >= 1300.0 - 120.0
        assert max(aimed) < 1600.0 - 60.0

        # Once every stretch looks the same the sampler declines to focus.
        env._focus_fail[:] = 5.0
        assert env.focus_weights() is None
    finally:
        mock.close()


def test_focus_exposure_and_credit() -> None:
    """Passes and failures are credited to the stretch that was driven."""
    sp = Spline.synthetic(length=2000.0, n=2000)
    cars = [0]
    mock = MockAC(cars, sp, verbose=False)
    try:
        env = AcVecEnv(mock, sp, EnvConfig(), cars)
        env._episodes[0] = 1
        env._start_bin[0] = 5              # started at 500 m
        env._start_s[0] = 500.0
        env._start_focus[0] = True
        env._record_episode(0, finished=False, s_end=780.0)
        assert env.pass_bins[5] == env.pass_bins[6] == env.pass_bins[7] == 1
        assert env._focus_fail[7] == pytest.approx(1.0)
        assert env.stats()["crashed_focus"] == 1
        assert env.stats()["crashed_uniform"] == 0

        # A failure right off the teleport pad says nothing about the corner.
        env._start_bin[0], env._start_s[0] = 9, 900.0
        env._start_focus[0] = False
        env._record_episode(0, finished=False, s_end=910.0)
        assert env._focus_fail[9] == pytest.approx(0.0)
        assert env.stats()["crashed_uniform"] == 1
    finally:
        mock.close()


def test_focus_curriculum_moves_on_after_corner_is_fixed() -> None:
    """A corner that stops failing must lose priority on its own."""
    sp = Spline.synthetic(length=4000.0, n=4000)
    cars = [0]
    mock = MockAC(cars, sp, verbose=False)
    try:
        env = AcVecEnv(mock, sp, EnvConfig(focus_prior=1.0, focus_power=2.0), cars)
        env._focus_pass[:] = 500.0
        env._focus_fail[:] = 20.0
        env._focus_fail[10] = 100.0
        env._focus_fail[30] = 100.0
        assert env.focus_worst_bin()[0] in (10, 30)

        # Bin 10 is now driven a lot without failing; bin 30 keeps failing.
        for _ in range(2000):
            env._focus_pass *= env.cfg.focus_forget
            env._focus_fail *= env.cfg.focus_forget
            env._focus_pass[8:13] += 1.0
            env._focus_pass[28:33] += 1.0
            env._focus_fail[30] += 1.0
        p = env.focus_weights()
        assert p is not None
        assert int(np.argmax(p)) == 30
        assert env.focus_rate_by_bin()[10] < env.focus_rate_by_bin()[30] / 4
    finally:
        mock.close()


def test_replay_and_sac_update() -> None:
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(1024, obs.OBS_DIM, 3)
    obs_arr = rng.normal(size=(64, obs.OBS_DIM)).astype(np.float32)
    act = rng.uniform(-1, 1, size=(64, 3)).astype(np.float32)
    rew = rng.normal(size=64).astype(np.float32)
    nxt = rng.normal(size=(64, obs.OBS_DIM)).astype(np.float32)
    boot = np.ones(64, dtype=np.float32)
    buf.add(obs_arr, act, rew, nxt, boot)
    assert len(buf) == 64

    agent = SACAgent(obs.OBS_DIM, 3, SACConfig(batch_size=32), NetConfig(hidden=[64, 64]), device="cpu")
    batch = buf.sample(32, rng)
    stats = agent.update(batch)
    assert np.isfinite(stats.critic_loss)
    assert np.isfinite(stats.actor_loss)
    out = agent.act_batch(obs_arr[:4], deterministic=True)
    assert out.shape == (4, 3)
    assert np.isfinite(out).all()


def test_stop_and_resume(tmp_path) -> None:
    """A STOP file saves full state; a new Trainer resumes with it intact."""
    import threading
    import time

    from acrl.config import Config
    from acrl.trainer import Trainer

    def make():
        cfg = Config()
        cfg.train.run_dir = str(tmp_path)
        cfg.train.print_every = 10_000
        cfg.train.save_every = 10_000
        cfg.sac.learning_starts = 64
        cfg.sac.batch_size = 32
        cfg.sac.buffer_size = 5000
        cfg.net.hidden = [32, 32]
        cfg.net.n_quantiles = 8
        sp = Spline.synthetic()
        cars = [0, 1]
        mock = MockAC(cars, sp, seed=0, verbose=False)
        env = AcVecEnv(mock, sp, cfg.env, cars)
        agent = SACAgent(obs.OBS_DIM, 3, cfg.sac, cfg.net, device="cpu")
        return Trainer(env, agent, cfg, verbose=False), mock

    t1, m1 = make()
    threading.Timer(1.5, lambda: (tmp_path / Trainer.STOP_FILE).touch()).start()
    t1.run(total_steps=10**9)
    m1.close()
    steps, trans = t1.env_steps, t1.transitions
    assert (tmp_path / Trainer.STATE_FILE).exists()
    assert (tmp_path / Trainer.BUFFER_FILE).exists()
    assert not (tmp_path / Trainer.STOP_FILE).exists()
    assert steps > 0 and len(t1.buffer) > 0
    w = t1.agent.actor.state_dict()

    t2, m2 = make()
    assert t2.resume()
    assert t2.env_steps == steps and t2.transitions == trans
    assert len(t2.buffer) == len(t1.buffer)
    assert np.array_equal(t2.buffer.obs[: len(t2.buffer)], t1.buffer.obs[: len(t1.buffer)])
    for k, v in t2.agent.actor.state_dict().items():
        assert np.array_equal(v.numpy(), w[k].numpy())
    t2.run(total_steps=steps + 50)
    m2.close()
    assert t2.env_steps == steps + 50


def test_disabled_fade_resume_ignores_stale_fade_start(tmp_path) -> None:
    """A checkpoint from a faded run must not re-apply the fade when disabled."""
    import torch

    from acrl.config import Config
    from acrl.trainer import Trainer

    cfg = Config()
    cfg.train.run_dir = str(tmp_path)
    cfg.train.fade_centre_line = False
    cfg.sac.buffer_size = 500
    cfg.net.hidden = [16, 16]
    cfg.net.n_quantiles = 4
    sp = Spline.synthetic()
    cars = [0]
    mock = MockAC(cars, sp, seed=1, verbose=False)
    try:
        env = AcVecEnv(mock, sp, cfg.env, cars)
        agent = SACAgent(obs.OBS_DIM, 3, cfg.sac, cfg.net, device="cpu")
        agent.save(
            tmp_path / Trainer.STATE_FILE,
            extra={"stage": "sac", "fade_start": 0, "env_steps": 1234},
        )
        # Older code left these faded on resume even with fade disabled.
        env.cfg.reward.lateral *= 0.5
        env.cfg.reward.heading *= 0.5

        t = Trainer(env, agent, cfg, verbose=False)
        assert t.resume()
        assert t.env_steps == 1234
        assert t._fade_start is None
        assert t._apply_fade() == 1.0
        assert env.cfg.reward.lateral == pytest.approx(t._fade_base[0])
        assert env.cfg.reward.heading == pytest.approx(t._fade_base[1])

        t.save("clean.pt")
        payload = torch.load(tmp_path / "clean.pt", map_location="cpu", weights_only=False)
        assert payload["fade_start"] is None
    finally:
        mock.close()


def test_metrics_header_upgrades_when_column_added(tmp_path) -> None:
    """Legacy metrics.csv gains new columns without losing older rows."""
    import csv

    from acrl.trainer import Trainer

    t = Trainer.__new__(Trainer)
    t.run_dir = tmp_path
    t._log_rows = []
    path = tmp_path / "metrics.csv"
    path.write_text("env_steps,fps\n1,60\n", encoding="utf-8")

    t._record({"env_steps": 2, "fps": 59, "centre_line_scale": 1.0})

    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    assert rows[0]["env_steps"] == "1" and rows[0]["centre_line_scale"] == ""
    assert rows[1]["env_steps"] == "2" and rows[1]["centre_line_scale"] == "1.0"


def test_resolve_device_guards_cuda(monkeypatch) -> None:
    """An explicit CUDA request fails clearly when torch has no GPU support."""
    import torch

    from acrl.sac import resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda")


def test_configs_load_cleanly() -> None:
    """Both shipped configs must parse cleanly against the current dataclasses."""
    from pathlib import Path
    from acrl.config import load

    root = Path(__file__).resolve().parents[1]
    for name in ("configs/akina_downhill.toml", "configs/akina_downhill_cuda.toml"):
        cfg = load(root / name)
        assert cfg.env.corner_resets is True
        assert cfg.env.n_sectors >= 1
        assert cfg.reward.time_penalty > 0.0
        assert cfg.reward.sector_bonus > 0.0


def test_corner_curriculum_rolling_launch_and_sectors() -> None:
    """Corner starts launch cars up to entry speed and record sector splits."""
    sp = Spline.synthetic(length=3000.0, n=3000)

    class TeleportMockAC(MockAC):
        def teleport(self, car: int, pos, direction) -> None:
            pos_arr = np.asarray(pos, dtype=np.float64)
            dists = np.linalg.norm(self.spline.pos[:, [0, 2]] - pos_arr[[0, 2]], axis=1)
            idx = int(np.argmin(dists))
            m = self._model[car]
            m.s = float(self.spline.s[idx])
            m.v = 0.0
            m.lat = 0.0
            m.heading = 0.0
            m.yaw_rate = 0.0
            m.acc_long = 0.0
            m.stopped_t = 0.0
            self._write_state(car, 0.0)

    cars = [0, 1]
    mock = TeleportMockAC(cars, sp, seed=0, verbose=False)
    try:
        cfg = EnvConfig(
            control_hz=20.0,
            corner_resets=True,
            corner_share=1.0,
            rolling_launch=True,
            teleport_settle_s=0.1,
            corner_speed_min_ms=12.0,
            corner_speed_max_ms=16.0,
            launch_max_s=5.0,
            n_sectors=6,
            sector_bonus_min_dist_m=50.0,
        )
        env = AcVecEnv(mock, sp, cfg, cars)
        assert len(env._corners) > 0
        env.reset()

        saw_launching = False
        saw_running = False
        for _ in range(300):
            res = env.step(np.tile([0.0, 0.8, 0.0], (len(cars), 1)).astype(np.float32))
            if env._launching.any():
                saw_launching = True
                assert not res.valid[env._launching].any()
            if res.valid.any():
                saw_running = True
                if env.stats()["episodes"] > 0 and all(len(q) > 0 for q in env._sector_splits[:1]):
                    pass
        assert saw_launching
        assert saw_running
        st = env.stats()
        assert st["episodes"] >= 2
        assert 0.0 <= st["off_track_rate"] <= 1.0
        assert len(st["sector_splits_s"]) == 6
    finally:
        mock.close()


def test_sac_explained_variance_and_legacy_stats_load(tmp_path) -> None:
    rng = np.random.default_rng(1)
    buf = ReplayBuffer(256, obs.OBS_DIM, 3)
    buf.add(
        rng.normal(size=(64, obs.OBS_DIM)).astype(np.float32),
        rng.uniform(-1, 1, size=(64, 3)).astype(np.float32),
        rng.normal(size=64).astype(np.float32),
        rng.normal(size=(64, obs.OBS_DIM)).astype(np.float32),
        np.ones(64, dtype=np.float32),
    )
    agent = SACAgent(obs.OBS_DIM, 3, SACConfig(batch_size=32), NetConfig(hidden=[32, 32]), device="cpu")
    stats = agent.update(buf.sample(32, rng))
    assert np.isfinite(stats.explained_var)

    import torch
    ckpt = tmp_path / "legacy.pt"
    agent.save(ckpt)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    payload["stats"].pop("explained_var", None)
    torch.save(payload, ckpt)
    agent.load(ckpt)
    assert agent.stats.explained_var == 0.0


def test_cleanup_stale_pits_missing_legacy_file(tmp_path) -> None:
    """Rerunning setup on akina_downhill must not fail when legacy pits_acrl_extra.kn5 is gone."""
    import importlib.util
    from pathlib import Path

    mod_path = Path(__file__).resolve().parents[1] / "tools" / "track" / "setup_akina_pits.py"
    spec = importlib.util.spec_from_file_location("setup_akina_pits", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    keep = tmp_path / "pits_acrl_extra_akina_downhill.kn5"
    old_chunk = tmp_path / "pits_acrl_extra_akina_downhill_2.kn5"
    keep.write_bytes(b"keep")
    old_chunk.write_bytes(b"stale")

    stale = mod._cleanup_stale_pits(
        tmp_path,
        "pits_acrl_extra_akina_downhill",
        "akina_downhill",
        ["pits_acrl_extra_akina_downhill.kn5"],
        dry_run=False,
    )
    assert stale == [old_chunk]
    assert keep.exists()
    assert not old_chunk.exists()

    # Also cleans up the legacy file when it does exist.
    legacy = tmp_path / "pits_acrl_extra.kn5"
    legacy.write_bytes(b"legacy")
    stale2 = mod._cleanup_stale_pits(
        tmp_path,
        "pits_acrl_extra_akina_downhill",
        "akina_downhill",
        ["pits_acrl_extra_akina_downhill.kn5"],
        dry_run=False,
    )
    assert stale2 == [legacy]
    assert not legacy.exists()
