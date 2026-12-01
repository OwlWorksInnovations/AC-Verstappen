"""Configuration: TOML files plus dataclasses.

Everything that varies between runs lives here, so the CLI stays thin and a run
is fully reproducible from `configs/*.toml` + a seed.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from .env import EnvConfig
from .reward import RewardConfig

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "akina_downhill.toml"


@dataclass
class SplineConfig:
    # Written by the AiLoop Lua app at session start.
    dump_path: str = "spline/akina_downhill.csv"
    # Fall back to a synthetic road when the dump is absent (tests, mock runs).
    allow_synthetic: bool = False
    # Track AI line; used to build dump_path when it does not exist yet.
    fast_lane: str = (
        r"C:\Program Files (x86)\Steam\steamapps\common\assettocorsa"
        r"\content\tracks\pk_akina\akina_downhill\ai\fast_lane.ai"
    )
    # Seconds to wait for AiLoop to write the dump on a live run.
    wait_s: float = 60.0


@dataclass
class SessionConfig:
    # Car 0 is the human player; Custom AI drives 1..39 (40 Akina pit boxes).
    cars: list[int] = field(default_factory=lambda: list(range(1, 40)))
    control_hz: float = 60.0
    # CSP's SimState.v1 `time_scale`. >1 speeds up the simulation, which is the
    # single biggest throughput lever. Keep at 1.0 unless you have verified the
    # physics stays stable.
    time_scale: float = 1.0
    disable_collisions: bool = True
    attach_timeout_s: float = 60.0


@dataclass
class NetConfig:
    hidden: list[int] = field(default_factory=lambda: [256, 256])
    n_quantiles: int = 32
    activation: str = "relu"


@dataclass
class SACConfig:
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 512
    buffer_size: int = 1_000_000
    learning_starts: int = 20_000
    grad_steps_per_step: float = 1.0
    target_entropy: float | None = None
    # Floor on the entropy temperature. Without it alpha can collapse and the
    # policy locks into one habit (seen at 2.96M steps: cars stopped using
    # the throttle and coasted). 0 = no floor.
    alpha_min: float = 0.0
    # Huber threshold for the quantile loss.
    huber_kappa: float = 1.0
    # Tanh action noise floor, so the policy never fully saturates.
    log_std_min: float = -5.0
    log_std_max: float = 1.0


@dataclass
class TrainConfig:
    total_steps: int = 2_000_000
    updates_per_step: float = 0.0
    seed: int = 0
    run_dir: str = "runs/sac"
    log_every: int = 500
    save_every: int = 25_000
    eval_every: int = 50_000
    # Optional behaviour-cloning warm start.
    bc_checkpoint: str | None = None
    device: str = "auto"
    num_threads: int = 0
    # Print a progress line every N env steps.
    print_every: int = 2_000

    # Centre-line penalty fade. The reward's `lateral` and `heading` terms
    # pull the car to the AI line: useful for learning the basics, but they
    # fight a real racing line. Once the finish rate (last ~512 runs) has been
    # >= fade_finish_rate for fade_stable_reports reports in a row, both are
    # ramped linearly to fade_floor x their start value over fade_steps.
    # Off by default: both auto-triggers coincided with a long finish-rate
    # collapse (see README §6). Enable explicitly only for a deliberate test.
    fade_centre_line: bool = False
    fade_finish_rate: float = 0.35
    fade_stable_reports: int = 20
    fade_steps: int = 300_000
    fade_floor: float = 0.05


@dataclass
class BCConfig:
    epochs: int = 50
    batch_size: int = 1024
    lr: float = 3e-4
    val_fraction: float = 0.1
    recordings: list[str] = field(default_factory=list)
    out_dir: str = "runs/bc"
    device: str = "auto"


@dataclass
class Config:
    spline: SplineConfig = field(default_factory=SplineConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    net: NetConfig = field(default_factory=NetConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    bc: BCConfig = field(default_factory=BCConfig)


def _merge(obj: Any, data: dict) -> Any:
    """Recursively apply a dict of overrides onto a dataclass instance."""
    if not is_dataclass(obj):
        return data
    known = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in known:
            raise KeyError(
                f"unknown config key {key!r} in {type(obj).__name__}; "
                f"known keys: {', '.join(sorted(known))}"
            )
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        elif isinstance(current, list) and isinstance(value, list):
            setattr(obj, key, value)
        else:
            setattr(obj, key, value)
    return obj


def load(path: str | Path | None = None) -> Config:
    """Load a TOML config, filling anything absent with defaults."""
    cfg = Config()
    if path is None:
        path = DEFAULT_CONFIG
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with path.open("rb") as fh:
        data = tomllib.load(fh)

    for section, values in data.items():
        if section not in {f.name for f in fields(cfg)}:
            raise KeyError(f"unknown config section [{section}] in {path}")
        target = getattr(cfg, section)
        if isinstance(values, dict):
            _merge(target, values)
        else:
            setattr(cfg, section, values)

    # The reward block lives under [reward]; env.reward is kept in sync so
    # `EnvConfig.reward` always reflects the file.
    cfg.env.reward = cfg.reward
    return cfg


def save(cfg: Config, path: str | Path) -> None:
    """Write a config back out as TOML (best effort, for run snapshots)."""
    import json

    def dump(obj: Any) -> Any:
        if is_dataclass(obj):
            return {f.name: dump(getattr(obj, f.name)) for f in fields(obj)}
        if isinstance(obj, list):
            return [dump(v) for v in obj]
        return obj

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dump(cfg)
    lines: list[str] = []
    for section, values in data.items():
        lines.append(f"[{section}]")
        for key, value in values.items():
            if isinstance(value, dict):
                continue
            if isinstance(value, bool):
                rendered = "true" if value else "false"
            elif isinstance(value, str):
                rendered = json.dumps(value)
            elif value is None:
                continue
            elif isinstance(value, list):
                rendered = "[" + ", ".join(json.dumps(v) for v in value) + "]"
            else:
                rendered = repr(value)
            lines.append(f"{key} = {rendered}")
        lines.append("")
        for key, value in values.items():
            if not isinstance(value, dict):
                continue
            lines.append(f"[{section}.{key}]")
            for k2, v2 in value.items():
                if isinstance(v2, dict) or v2 is None:
                    continue
                if isinstance(v2, bool):
                    r2 = "true" if v2 else "false"
                elif isinstance(v2, str):
                    r2 = json.dumps(v2)
                elif isinstance(v2, list):
                    r2 = "[" + ", ".join(json.dumps(v) for v in v2) + "]"
                else:
                    r2 = repr(v2)
                lines.append(f"{k2} = {r2}")
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
