"""Behaviour cloning warm start.

The policy starts from a supervised regression onto recorded laps, which is far
cheaper than learning to drive from scratch with RL alone. The saved checkpoint
is a full SAC payload (actor plus freshly initialised critics), so `train`
can load it with `SACAgent.load` and fine-tune immediately.

The loss is a weighted MSE on the pre-tanh mean, which is the right target for a
tanh-squashed Gaussian: it places the mode on the demonstrated action.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import obs as obs_mod
from .config import BCConfig, NetConfig, SACConfig
from .recorder import ImitationSet
from .sac import SACAgent, resolve_device


@dataclass
class BCEpoch:
    epoch: int
    train_loss: float
    val_loss: float
    steer_mae: float
    throttle_mae: float
    brake_mae: float


def train(
    data: ImitationSet,
    cfg: BCConfig,
    net: NetConfig,
    sac_cfg: SACConfig | None = None,
    seed: int = 0,
    verbose: bool = True,
) -> tuple[SACAgent, list[BCEpoch]]:
    device = resolve_device(cfg.device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    agent = SACAgent(
        obs_dim=obs_mod.OBS_DIM,
        action_dim=3,
        cfg=sac_cfg or SACConfig(),
        net=net,
        device=device,
        seed=seed,
    )
    actor = agent.actor
    opt = torch.optim.Adam(actor.parameters(), lr=cfg.lr)

    n = len(data)
    if n == 0:
        raise ValueError("empty imitation set")
    perm = rng.permutation(n)
    n_val = max(1, int(n * cfg.val_fraction)) if cfg.val_fraction > 0 else 0
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    obs = torch.from_numpy(data.obs)
    act = torch.from_numpy(data.action)
    w = torch.from_numpy(data.weight)

    def batches(idx: np.ndarray, shuffle: bool):
        order = rng.permutation(idx) if shuffle else idx
        for start in range(0, len(order), cfg.batch_size):
            yield order[start : start + cfg.batch_size]

    def run_epoch(idx: np.ndarray, train_mode: bool) -> tuple[float, np.ndarray]:
        total, count = 0.0, 0
        abs_err = np.zeros(3, dtype=np.float64)
        for sel in batches(idx, shuffle=train_mode):
            b_obs = obs[sel].to(device)
            b_act = act[sel].to(device)
            b_w = w[sel].to(device)
            mean, _ = actor(b_obs)
            pred = torch.tanh(mean)
            per = F.mse_loss(pred, b_act, reduction="none").mean(dim=1)
            loss = (per * b_w).sum() / b_w.sum().clamp_min(1e-6)
            if train_mode:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
                opt.step()
            total += float(loss.item()) * len(sel)
            count += len(sel)
            with torch.no_grad():
                abs_err += (
                    (pred - b_act).abs() * b_w.unsqueeze(1)
                ).sum(dim=0).cpu().numpy()
        denom = max(float(w[idx].sum().item()), 1e-6)
        return total / max(count, 1), abs_err / denom

    history: list[BCEpoch] = []
    best = float("inf")
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_mae = run_epoch(train_idx, True)
        if n_val:
            with torch.no_grad():
                val_loss, val_mae = run_epoch(val_idx, False)
        else:
            val_loss, val_mae = train_loss, train_mae
        rec = BCEpoch(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            steer_mae=float(train_mae[0]),
            throttle_mae=float(train_mae[1]),
            brake_mae=float(train_mae[2]),
        )
        history.append(rec)
        if verbose:
            print(
                f"[bc] epoch {epoch:3d}/{cfg.epochs} "
                f"train {train_loss:.5f} val {val_loss:.5f} "
                f"mae steer {train_mae[0]:.3f} thr {train_mae[1]:.3f} brk {train_mae[2]:.3f}",
                flush=True,
            )
        if val_loss < best:
            best = val_loss

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agent.save(
        out_dir / "bc.pt",
        extra={
            "stage": "bc",
            "val_loss": best,
            "history": [e.__dict__ for e in history],
            "segments": data.segments,
            "samples": len(data),
        },
    )
    if verbose:
        print(
            f"[bc] wrote {out_dir / 'bc.pt'} "
            f"({len(data)} samples, {data.segments} segments, {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    return agent, history
