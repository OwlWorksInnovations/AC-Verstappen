"""Smoke tests for the pure-Python pieces.

These run against the mock backend; they do not need Assetto Corsa, CSP, or a
GPU. They are deliberately small so they can run in CI in seconds.
"""

from __future__ import annotations

import numpy as np

from acrl import obs, protocol as p
from acrl.env import AcVecEnv, EnvConfig
from acrl.mock import MockAC
from acrl.reward import RewardConfig, compute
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
    assert r_crash < r_ok - 40.0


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
