"""Command-line entry points.

All commands read the same TOML config (see `configs/akina_downhill.toml`) and
accept `--config`. When a value is also exposed as a flag, the flag wins.

Typical flow:

    # 1. Smoke-test the protocol against a live session.
    python -m acrl probe --cars 4

    # 2. Drive the mock for a minute to verify the training stack.
    python -m acrl mock --cars 8 --steps 20000

    # 3. Convert an ai_recorder CSV into a behaviour-cloning checkpoint.
    python -m acrl bc --recordings "C:/Users/.../Documents/Assetto Corsa/ai_laps/*.csv"

    # 4. Fine-tune with QR-SAC in the real game.
    python -m acrl train --bc runs/bc/bc.pt

    # 5. Watch a checkpoint drive.
    python -m acrl drive --checkpoint runs/sac/final.pt --cars 1

    # 6. Measure learner/inference throughput on this machine.
    python -m acrl bench

    # 7. Inspect/adjust reward weights without starting a session.
    python -m acrl reward --config configs/akina_downhill.toml --ds 0.42
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

from . import obs as obs_mod
from .config import Config, load as load_config, save as save_config
from .env import AcVecEnv
from .mock import MockAC
from .sac import SACAgent, resolve_device
from .spline import Spline


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="TOML config path")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--verbose", action="store_true", default=True)
    p.add_argument("--quiet", action="store_false", dest="verbose")


def _cfg(args) -> Config:
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.train.seed = args.seed
    return cfg


def _find_ailoop_dump(path: Path) -> Path | None:
    """Look for the centreline CSV that AiLoop writes inside AC's Documents folder."""
    docs = Path.home() / "Documents" / "Assetto Corsa" / "cfg" / "extension" / "state" / "lua"
    if not docs.exists():
        return None
    hits = sorted(docs.rglob("*_spline.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    stem = path.stem  # e.g. akina_downhill
    for h in hits:
        if stem in h.name:
            return h
    return hits[0] if hits else None


def _ailoop_errors() -> list[Path]:
    docs = Path.home() / "Documents" / "Assetto Corsa" / "cfg" / "extension" / "state" / "lua"
    return sorted(docs.rglob("*.error.txt")) if docs.exists() else []


def _spline(cfg: Config) -> Spline:
    path = Path(cfg.spline.dump_path)
    found = None
    if not path.exists() and not cfg.spline.allow_synthetic:
        # Preferred source: the track's own AI line, no game-side dump needed.
        fast_lane = Path(cfg.spline.fast_lane)
        if fast_lane.exists():
            sp = Spline.from_fast_lane(str(fast_lane))
            sp.save_csv(str(path))
            print(f"[acrl] built {path} from {fast_lane} ({sp.length:.0f} m)", flush=True)
            return sp
    if not path.exists():
        import time

        # AiLoop writes the dump on its first update after the session loads,
        # which can be a little after Custom AI comes up. Give it time.
        deadline = time.time() + (0.0 if cfg.spline.allow_synthetic else cfg.spline.wait_s)
        found = _find_ailoop_dump(path)
        while found is None and time.time() < deadline:
            found = _find_ailoop_dump(path)
            if found is None:
                time.sleep(1.0)
        if found is None:
            for err in _ailoop_errors():
                text = err.read_text(errors="replace")
                print(f"[acrl] AiLoop reported an error ({err}):\n{text}", flush=True)
    if found is not None:
        import shutil

        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(found, path)
        print(f"[acrl] copied spline dump {found} -> {path}", flush=True)
    if path.exists():
        return Spline.load(path)
    if cfg.spline.allow_synthetic:
        print(f"[acrl] spline dump missing ({path}); using synthetic road", flush=True)
        return Spline.synthetic()
    raise FileNotFoundError(
        f"spline dump not found: {path}\n"
        "Run the AiLoop Lua app in Assetto Corsa once; it writes this file at\n"
        "session start. For an offline smoke test pass --synthetic-spline or set\n"
        "[spline].allow_synthetic = true."
    )


# -- commands ---------------------------------------------------------------


def cmd_probe(args) -> int:
    """Attach to a live AC session and print what we see."""
    from .bridge import ACBridge

    cfg = _cfg(args)
    cars = args.cars or cfg.session.cars[:4]
    with ACBridge(
        cars,
        timeout=cfg.session.attach_timeout_s,
        allow_partial=args.allow_partial,
        disable_collisions=cfg.session.disable_collisions,
        time_scale=cfg.session.time_scale,
        verbose=True,
    ) as bridge:
        statuses = bridge.status()
        for st in statuses:
            print(
                f"car {st.car:2d}  ready={st.ready}  packet={st.packet_id:8d}  "
                f"spline={st.spline_position:.4f}  speed={st.speed_kmh:6.1f} km/h"
            )
        # Hold the cars still for a second so the MMFs are definitely alive.
        for _ in range(60):
            for car in cars:
                bridge.write_controls(car, 0.0, 0.0, 1.0)
            bridge.advance(1.0 / 60.0)
        print("probe ok")
    return 0


def cmd_mock(args) -> int:
    """Run the full training stack against the toy simulator."""
    cfg = _cfg(args)
    cfg.spline.allow_synthetic = True
    # Never touch the real run's saved state.
    cfg.train.run_dir = "runs/mock"
    if args.cars:
        cfg.session.cars = list(range(args.cars))
    cfg.env.control_hz = args.hz
    cfg.train.total_steps = args.steps
    cfg.train.print_every = args.print_every
    cfg.train.save_every = max(args.steps + 1, cfg.train.save_every)
    cfg.sac.learning_starts = min(cfg.sac.learning_starts, max(256, args.steps // 10))
    cfg.sac.buffer_size = min(cfg.sac.buffer_size, max(4096, args.steps * len(cfg.session.cars)))
    cfg.sac.batch_size = min(cfg.sac.batch_size, 128)

    spline = _spline(cfg)
    mock = MockAC(cfg.session.cars, spline, seed=cfg.train.seed, verbose=args.verbose)
    env = AcVecEnv(mock, spline, cfg.env, cfg.session.cars)
    device = args.device or cfg.train.device
    agent = SACAgent(obs_mod.OBS_DIM, 3, cfg.sac, cfg.net, device=device, seed=cfg.train.seed)

    from .trainer import Trainer

    trainer = Trainer(env, agent, cfg, verbose=args.verbose)
    try:
        summary = trainer.run(args.steps)
    finally:
        mock.close()
    print("mock summary:", summary["env"])
    return 0


def cmd_drive(args) -> int:
    """Drive a live session with a saved checkpoint (or random actions)."""
    from .bridge import ACBridge

    cfg = _cfg(args)
    spline = _spline(cfg)
    cars = args.cars_list or cfg.session.cars
    if not args.random_start:
        # A proper run: every attempt starts on the start line, at rest.
        cfg.env.random_start_max = 0.0
        cfg.env.focus_resets = False
        cfg.env.corner_resets = False

    agent = None
    if args.checkpoint:
        device = args.device or cfg.train.device
        agent = SACAgent(obs_mod.OBS_DIM, 3, cfg.sac, cfg.net, device=device)
        payload = agent.load(args.checkpoint)
        print(f"[acrl] loaded {args.checkpoint} ({payload.get('stage', '?')})", flush=True)

    with ACBridge(
        cars,
        timeout=cfg.session.attach_timeout_s,
        disable_collisions=cfg.session.disable_collisions,
        time_scale=cfg.session.time_scale,
        allow_partial=True,
    ) as bridge:
        cars = bridge.cars
        env = AcVecEnv(bridge, spline, cfg.env, cars)
        obs = env.reset()
        rng = np.random.default_rng(cfg.train.seed)
        steps = 0
        runs = finishes = 0
        best = None
        length_m = spline.length * cfg.env.finish_point
        print(f"[acrl] driving {len(cars)} car(s) from the start line. Ctrl+C to stop.", flush=True)
        try:
            while args.steps <= 0 or steps < args.steps:
                if agent is None:
                    actions = rng.uniform([-0.2, 0.0, 0.0], [0.2, 0.6, 0.2], size=(len(cars), 3))
                else:
                    # Exactly what training sends: raw tanh actions; the env
                    # clips throttle/brake to [0, 1].
                    actions = agent.act_batch(obs, deterministic=not args.stochastic)
                result = env.step(actions.astype(np.float32))
                obs = result.obs
                steps += 1
                for i in np.flatnonzero(result.terminated):
                    ep = next((e for e in reversed(env._completed) if e.get("car") == cars[i]), {"length": 0})
                    t = ep["length"] * env.dt
                    runs += 1
                    if result.info["finished"][i]:
                        finishes += 1
                        best = t if best is None else min(best, t)
                        print(f"car {cars[i]:2d}  FINISHED in {t:7.2f} s"
                              f"   (best {best:.2f} s, {finishes}/{runs} runs finished)", flush=True)
                    else:
                        dist = env._prev_s[i]
                        print(f"car {cars[i]:2d}  crashed after {t:6.1f} s at {dist:6.0f} m "
                              f"({100 * dist / length_m:4.1f}% of the run)", flush=True)
        except KeyboardInterrupt:
            print("\n[acrl] stopped by user", flush=True)
        except ConnectionError as e:
            print(f"\n[acrl] {e}", flush=True)
        print(f"[acrl] {runs} runs, {finishes} finished"
              + (f", best {best:.2f} s" if best is not None else ""), flush=True)
    return 0


def cmd_train(args) -> int:
    """QR-SAC fine-tuning on a live AC session."""
    from .bridge import ACBridge
    from .trainer import Trainer

    cfg = _cfg(args)
    if args.cars:
        cfg.session.cars = list(range(1, args.cars + 1))
    if args.steps:
        cfg.train.total_steps = args.steps
    if args.run_dir:
        cfg.train.run_dir = args.run_dir

    spline = _spline(cfg)
    device = args.device or cfg.train.device
    agent = SACAgent(obs_mod.OBS_DIM, 3, cfg.sac, cfg.net, device=device, seed=cfg.train.seed)
    if args.bc:
        payload = agent.load(args.bc)
        print(f"[acrl] warm start from {args.bc} ({payload.get('stage', '?')})", flush=True)

    with ACBridge(
        cfg.session.cars,
        timeout=cfg.session.attach_timeout_s,
        disable_collisions=cfg.session.disable_collisions,
        time_scale=cfg.session.time_scale,
        allow_partial=True,
    ) as bridge:
        env = AcVecEnv(bridge, spline, cfg.env, bridge.cars)
        trainer = Trainer(env, agent, cfg, verbose=args.verbose)
        # Resume by default: pick up where the last session stopped.
        if not args.fresh:
            trainer.resume()
        elif (trainer.run_dir / trainer.STATE_FILE).exists():
            print("[acrl] --fresh: ignoring saved state in", trainer.run_dir, flush=True)
        summary = trainer.run()
    print(json_summary(summary))
    return 0


def json_summary(summary: dict) -> str:
    import json

    return json.dumps(summary, indent=2, default=float)


def cmd_bc(args) -> int:
    """Behaviour-clone from ai_recorder CSV files."""
    from . import bc as bc_mod
    from . import recorder

    cfg = _cfg(args)
    cfg.spline.allow_synthetic = bool(args.synthetic_spline)
    spline = _spline(cfg)

    patterns = args.recordings or cfg.bc.recordings
    paths: list[Path] = []
    for pat in patterns:
        matches = glob.glob(pat)
        if matches:
            paths.extend(Path(m) for m in matches)
        elif Path(pat).exists():
            paths.append(Path(pat))
    if not paths:
        raise SystemExit("no recordings found; pass --recordings 'path/*.csv'")

    if args.out_dir:
        cfg.bc.out_dir = args.out_dir
    data = recorder.load(paths, spline, finish_point=cfg.env.finish_point, steer_lock_deg=cfg.env.steer_lock_deg)
    print(f"[acrl] loaded {len(data)} samples from {data.segments} segments ({data.rows} rows)", flush=True)
    agent, history = bc_mod.train(data, cfg.bc, cfg.net, cfg.sac, seed=cfg.train.seed, verbose=args.verbose)
    best = min(history, key=lambda h: h.val_loss)
    print(f"[acrl] best epoch {best.epoch} val_loss {best.val_loss:.5f}")
    return 0


def cmd_bench(args) -> int:
    """Measure learner and inference throughput on this machine."""
    import platform
    import time

    import torch

    cfg = _cfg(args)
    print(
        f"[bench] python {platform.python_version()} | torch {torch.__version__} "
        f"| cuda build {torch.version.cuda or 'none'} | {platform.platform()}",
        flush=True,
    )
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(
                f"[bench] cuda:{i} {p.name} | {p.total_memory / 2**30:.1f} GiB "
                f"| sm_{p.major}{p.minor}",
                flush=True,
            )
    else:
        print("[bench] torch.cuda.is_available() is False", flush=True)

    requested = args.device or cfg.train.device
    try:
        device = resolve_device(requested)
    except RuntimeError as e:
        print(f"[bench] {e}", flush=True)
        return 2
    print(f"[bench] device {device}", flush=True)

    batch_size = args.batch_size or cfg.sac.batch_size
    obs_dim, action_dim = obs_mod.OBS_DIM, 3
    agent = SACAgent(
        obs_dim, action_dim, cfg.sac, cfg.net, device=device, seed=cfg.train.seed
    )

    rng = np.random.default_rng(cfg.train.seed)
    batch = {
        "obs": torch.from_numpy(rng.standard_normal((batch_size, obs_dim)).astype(np.float32)),
        "action": torch.from_numpy(rng.uniform(-1, 1, (batch_size, action_dim)).astype(np.float32)),
        "reward": torch.from_numpy(rng.standard_normal((batch_size, 1)).astype(np.float32)),
        "next_obs": torch.from_numpy(rng.standard_normal((batch_size, obs_dim)).astype(np.float32)),
        "bootstrap": torch.ones((batch_size, 1), dtype=torch.float32),
    }

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(max(1, args.warmup)):
        agent.update(batch)
    sync()
    t0 = time.perf_counter()
    for _ in range(max(1, args.iters)):
        agent.update(batch)
    sync()
    elapsed = time.perf_counter() - t0
    ups = max(1, args.iters) / max(elapsed, 1e-9)

    hz = float(cfg.session.control_hz)
    ratio = float(cfg.train.updates_per_step)
    needed = hz * ratio
    print(
        f"[bench] learner: {ups:7.1f} updates/s at batch {batch_size} "
        f"({1000.0 / ups:.2f} ms/update)",
        flush=True,
    )
    if needed > 0:
        print(
            f"[bench] headroom: {ups / needed:.1f}x over the {needed:.1f} updates/s "
            f"needed for {hz:.0f} Hz x updates_per_step {ratio:g}",
            flush=True,
        )

    cars = args.cars or len(cfg.session.cars)
    obs_np = rng.standard_normal((cars, obs_dim), dtype=np.float32)
    for _ in range(5):
        agent.act_batch(obs_np)
    sync()
    t0 = time.perf_counter()
    for _ in range(50):
        agent.act_batch(obs_np)
    sync()
    infer_s = (time.perf_counter() - t0) / 50.0
    print(
        f"[bench] inference: {1.0 / max(infer_s, 1e-9):7.1f} steps/s for {cars} cars "
        f"({1000.0 * infer_s:.2f} ms/step; the game needs {hz:.0f})",
        flush=True,
    )

    per_transition = (2 * obs_dim + action_dim + 2) * 4
    print(
        f"[bench] replay buffer: {cfg.sac.buffer_size:,} transitions "
        f"~{cfg.sac.buffer_size * per_transition / 2**20:.0f} MiB system RAM",
        flush=True,
    )
    if device.type == "cuda":
        print(
            f"[bench] peak VRAM: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB",
            flush=True,
        )
    print(
        "[bench] note: AC physics and the env loop are CPU bound; this only "
        "measures the learner. Check the 'fps' column in metrics.csv for N cars.",
        flush=True,
    )
    return 0


def cmd_record_info(args) -> int:
    from . import recorder

    cfg = _cfg(args)
    cfg.spline.allow_synthetic = bool(args.synthetic_spline)
    spline = _spline(cfg)
    patterns = args.recordings or cfg.bc.recordings
    paths = [Path(m) for pat in patterns for m in glob.glob(pat)]
    if not paths:
        raise SystemExit("no recordings found")
    data = recorder.load(paths, spline, finish_point=cfg.env.finish_point, steer_lock_deg=cfg.env.steer_lock_deg)
    print(f"rows {data.rows}")
    print(f"segments {data.segments}")
    print(f"samples {len(data)}")
    print(f"obs_dim {data.obs.shape[1]}")
    print(f"action mean {data.action.mean(axis=0)} std {data.action.std(axis=0)}")
    print(f"kept {data.weight.sum():.0f} / {len(data.weight)}")
    return 0


def cmd_reward(args) -> int:
    """Print the signed contribution of every reward term for one step."""
    from .reward import terms

    cfg = _cfg(args)
    prev = np.array(
        [
            args.steer if args.prev_steer is None else args.prev_steer,
            args.throttle if args.prev_throttle is None else args.prev_throttle,
            args.brake if args.prev_brake is None else args.prev_brake,
        ],
        dtype=np.float64,
    )
    action = np.array([args.steer, args.throttle, args.brake], dtype=np.float64)
    values = terms(
        cfg.reward,
        ds=args.ds,
        lateral=args.lateral,
        heading=args.heading,
        action=action,
        prev_action=prev,
        off_track=args.off_track,
        speed_ms=args.speed,
        crashed=args.crashed,
        finished=args.finished,
        steer_excess=args.steer_excess,
        front_nd_slip=args.front_slip,
        rear_nd_slip=args.rear_slip,
        v_tangent=args.v_tangent,
        max_curv_ahead=args.max_curv,
        sector_speed_ms=args.sector_speed,
    )
    total = sum(values.values()) / cfg.reward.scale

    print(
        f"[reward] ds={args.ds:g} m  speed={args.speed:g} m/s  "
        f"v_tangent={args.v_tangent if args.v_tangent is not None else args.speed:g} m/s  "
        f"lateral={args.lateral:g} m  heading={args.heading:g} rad",
        flush=True,
    )
    print(
        f"[reward] action steer={action[0]:g} throttle={action[1]:g} "
        f"brake={action[2]:g}  prev={prev.tolist()}",
        flush=True,
    )
    for name, value in values.items():
        print(f"  {name:<15} {value:+10.4f}", flush=True)
    print(f"  {'total':<15} {total:+10.4f}  (/ scale {cfg.reward.scale:g})", flush=True)
    return 0


# -- parser -----------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="acrl", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("probe", help="attach to a live AC session and print status")
    _add_common(s)
    s.add_argument("--cars", nargs="*", type=int, default=None)
    s.add_argument("--allow-partial", action="store_true",
                   help="succeed if at least one requested car is live")
    s.set_defaults(func=cmd_probe)

    s = sub.add_parser("mock", help="run the training stack against a toy simulator")
    _add_common(s)
    s.add_argument("--cars", type=int, default=8)
    s.add_argument("--steps", type=int, default=20_000)
    s.add_argument("--hz", type=float, default=60.0)
    s.add_argument("--device", default=None, help="torch device override, e.g. cpu/cuda; default: config")
    s.add_argument("--print-every", type=int, default=2000)
    s.set_defaults(func=cmd_mock)

    s = sub.add_parser("drive", help="drive a live session with a checkpoint")
    _add_common(s)
    s.add_argument("--checkpoint", default=None)
    s.add_argument("--cars-list", nargs="*", type=int, default=None)
    s.add_argument("--steps", type=int, default=0, help="0 = run until Ctrl-C")
    s.add_argument("--device", default=None, help="torch device override, e.g. cpu/cuda; default: config")
    s.add_argument("--stochastic", action="store_true")
    s.add_argument("--random-start", action="store_true",
                   help="start each attempt at a random point (like training) instead of the start line")
    s.set_defaults(func=cmd_drive)

    s = sub.add_parser("train", help="QR-SAC on a live AC session")
    _add_common(s)
    s.add_argument("--bc", default=None, help="BC checkpoint to warm-start from")
    s.add_argument("--cars", type=int, default=None)
    s.add_argument("--steps", type=int, default=None)
    s.add_argument("--run-dir", default=None)
    s.add_argument("--device", default=None, help="torch device override, e.g. cpu/cuda; default: config")
    s.add_argument("--fresh", action="store_true",
                   help="start a new run instead of resuming run_dir/latest.pt")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("bc", help="behaviour cloning from ai_recorder CSVs")
    _add_common(s)
    s.add_argument("--recordings", nargs="*", default=None)
    s.add_argument("--out-dir", default=None)
    s.add_argument("--device", default=None, help="torch device override, e.g. cpu/cuda; default: config")
    s.add_argument("--synthetic-spline", action="store_true")
    s.set_defaults(func=cmd_bc)

    s = sub.add_parser("bench", help="measure learner/inference throughput (CPU or CUDA)")
    _add_common(s)
    s.add_argument("--device", default=None, help="torch device override, e.g. cpu/cuda; default: config")
    s.add_argument("--batch-size", type=int, default=None, help="gradient batch size; default: config")
    s.add_argument("--iters", type=int, default=100)
    s.add_argument("--warmup", type=int, default=10)
    s.add_argument("--cars", type=int, default=None,
                   help="inference batch size; default: cars in the config")
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("reward", help="show each reward term for one hypothetical step")
    _add_common(s)
    s.add_argument("--ds", type=float, default=0.42,
                   help="metres of forward progress this step (25 m/s at 60 Hz ~ 0.42)")
    s.add_argument("--speed", type=float, default=10.0, help="longitudinal speed, m/s")
    s.add_argument("--lateral", type=float, default=0.0, help="metres from the AI line")
    s.add_argument("--heading", type=float, default=0.0, help="radians from the AI-line tangent")
    s.add_argument("--steer", type=float, default=0.0, help="-1..1")
    s.add_argument("--throttle", type=float, default=1.0, help="0..1")
    s.add_argument("--brake", type=float, default=0.0, help="0..1")
    s.add_argument("--prev-steer", type=float, default=None)
    s.add_argument("--prev-throttle", type=float, default=None)
    s.add_argument("--prev-brake", type=float, default=None)
    s.add_argument("--steer-excess", type=float, default=0.0,
                   help="|requested - applied| steer")
    s.add_argument("--front-slip", type=float, default=0.0,
                   help="normalised front slip (1.0 = peak grip)")
    s.add_argument("--rear-slip", type=float, default=0.0,
                   help="normalised rear slip (1.0 = peak grip)")
    s.add_argument("--v-tangent", type=float, default=None,
                   help="velocity along track tangent, m/s (default: speed * cos(heading))")
    s.add_argument("--max-curv", type=float, default=0.0,
                   help="max |curvature| over lookahead, 1/m (0 = straight)")
    s.add_argument("--sector-speed", type=float, default=None,
                   help="sector completion average speed, m/s (if crossing a boundary)")
    s.add_argument("--off-track", action="store_true")
    s.add_argument("--crashed", action="store_true")
    s.add_argument("--finished", action="store_true")
    s.set_defaults(func=cmd_reward)

    s = sub.add_parser("record-info", help="summarise recorder CSVs")
    _add_common(s)
    s.add_argument("--recordings", nargs="*", default=None)
    s.add_argument("--synthetic-spline", action="store_true")
    s.set_defaults(func=cmd_record_info)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
