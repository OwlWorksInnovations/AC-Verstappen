"""Quantile-regression soft actor-critic.

A single agent is trained on transitions pooled from every car in the session:
all cars share the policy, so the replay buffer is shared too. That is the whole
point of running 39 AE86s in one Assetto Corsa session -- the wall-clock
throughput is 39x a single car.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import NetConfig, SACConfig
from .models import Actor, QuantileCritic, quantile_huber_loss


class ReplayBuffer:
    """Preallocated circular buffer of float32 transitions."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int):
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        # 1.0 when the bootstrap term should be applied (i.e. not terminated).
        self.bootstrap = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        next_obs: np.ndarray,
        bootstrap: np.ndarray,
    ) -> None:
        n = len(obs)
        if n == 0:
            return
        idx = (self.ptr + np.arange(n)) % self.capacity
        self.obs[idx] = obs
        self.action[idx] = action
        self.reward[idx, 0] = reward
        self.next_obs[idx] = next_obs
        self.bootstrap[idx, 0] = bootstrap
        self.ptr = int((self.ptr + n) % self.capacity)
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        idx = rng.integers(0, self.size, size=batch_size)
        return {
            "obs": torch.from_numpy(self.obs[idx]),
            "action": torch.from_numpy(self.action[idx]),
            "reward": torch.from_numpy(self.reward[idx]),
            "next_obs": torch.from_numpy(self.next_obs[idx]),
            "bootstrap": torch.from_numpy(self.bootstrap[idx]),
        }

    def __len__(self) -> int:
        return self.size

    def save(self, path: str | Path) -> None:
        """Save the filled part of the buffer (uncompressed: fast, ~360 MB full)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        n = self.size
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(
                fh,
                obs=self.obs[:n], action=self.action[:n], reward=self.reward[:n],
                next_obs=self.next_obs[:n], bootstrap=self.bootstrap[:n],
                meta=np.array([self.ptr, self.size, self.capacity], dtype=np.int64),
            )
        os.replace(tmp, path)

    def load(self, path: str | Path) -> None:
        with np.load(Path(path)) as z:
            ptr, size, _cap = (int(v) for v in z["meta"])
            n = min(size, self.capacity)
            for name in ("obs", "action", "reward", "next_obs", "bootstrap"):
                getattr(self, name)[:n] = z[name][:n]
        self.size = n
        self.ptr = ptr % self.capacity if size <= self.capacity else n % self.capacity


def _fused_ok() -> bool:
    try:
        torch.optim.Adam([torch.zeros(1, requires_grad=True)], fused=True)
        return True
    except (RuntimeError, TypeError):
        return False


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is False. "
            "Install a CUDA build of PyTorch (see docs/CUDA.md) and check your "
            "NVIDIA driver; use device = \"auto\" to fall back to CPU."
        )
    return torch.device(name)


@dataclass
class SACStats:
    critic_loss: float = 0.0
    actor_loss: float = 0.0
    alpha_loss: float = 0.0
    alpha: float = 0.0
    q_mean: float = 0.0
    entropy: float = 0.0
    explained_var: float = 0.0
    grad_steps: int = 0


class SACAgent:
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        cfg: SACConfig,
        net: NetConfig,
        device: str | torch.device = "auto",
        seed: int = 0,
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.cfg = cfg
        self.device = resolve_device(device) if isinstance(device, str) else device
        torch.manual_seed(seed)

        hidden = list(net.hidden)
        nq = net.n_quantiles

        self.actor = Actor(obs_dim, action_dim, hidden, net.activation).to(self.device)
        self.critic1 = QuantileCritic(obs_dim, action_dim, nq, hidden, net.activation).to(self.device)
        self.critic2 = QuantileCritic(obs_dim, action_dim, nq, hidden, net.activation).to(self.device)
        self.target1 = QuantileCritic(obs_dim, action_dim, nq, hidden, net.activation).to(self.device)
        self.target2 = QuantileCritic(obs_dim, action_dim, nq, hidden, net.activation).to(self.device)
        self.target1.load_state_dict(self.critic1.state_dict())
        self.target2.load_state_dict(self.critic2.state_dict())
        for p in self.target1.parameters():
            p.requires_grad_(False)
        for p in self.target2.parameters():
            p.requires_grad_(False)

        fused = {"fused": True} if _fused_ok() else {}
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor, **fused)
        self.critic_opt = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=cfg.lr_critic,
            **fused,
        )

        target_entropy = cfg.target_entropy
        if target_entropy is None:
            target_entropy = -float(action_dim)
        self.target_entropy = target_entropy
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)
        amin = float(getattr(cfg, "alpha_min", 0.0) or 0.0)
        self._log_alpha_min = float(np.log(amin)) if amin > 0 else None
        self._critic_params = list(self.critic1.parameters()) + list(self.critic2.parameters())

        self.taus = (
            torch.arange(nq, dtype=torch.float32, device=self.device) + 0.5
        ) / nq
        self.stats = SACStats(alpha=float(self.log_alpha.exp().item()))

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    # -- inference ----------------------------------------------------------

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Single-observation action, for deployment inside the game loop."""
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, _, _ = self.actor.sample(x, deterministic=deterministic)
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def act_batch(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        action, _, _ = self.actor.sample(x, deterministic=deterministic)
        return action.cpu().numpy().astype(np.float32)

    # -- learning -----------------------------------------------------------

    def update(self, batch: dict[str, torch.Tensor]) -> SACStats:
        dev = self.device
        obs = batch["obs"].to(dev)
        action = batch["action"].to(dev)
        reward = batch["reward"].to(dev)
        next_obs = batch["next_obs"].to(dev)
        bootstrap = batch["bootstrap"].to(dev)

        # ---- critic ----
        with torch.no_grad():
            next_action, next_logp, _ = self.actor.sample(next_obs)
            q1_next = self.target1(next_obs, next_action)
            q2_next = self.target2(next_obs, next_action)
            q_next = torch.min(q1_next, q2_next)
            # The target distribution is the push-forward under the Bellman
            # operator; sorting keeps the quantile pairing monotone.
            target = reward + self.cfg.gamma * bootstrap * q_next
            target, _ = torch.sort(target, dim=1)

        q1 = self.critic1(obs, action)
        q2 = self.critic2(obs, action)
        critic_loss = quantile_huber_loss(q1, target, self.taus, self.cfg.huber_kappa)
        critic_loss = critic_loss + quantile_huber_loss(q2, target, self.taus, self.cfg.huber_kappa)

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._critic_params, 10.0)
        self.critic_opt.step()

        # ---- actor ----
        # Critic weights are constants here; skipping their grads saves a
        # third of the actor backward pass.
        for prm in self._critic_params:
            prm.requires_grad_(False)
        new_action, log_prob, _ = self.actor.sample(obs)
        q1_pi = self.critic1(obs, new_action).mean(dim=1, keepdim=True)
        q2_pi = self.critic2(obs, new_action).mean(dim=1, keepdim=True)
        q_pi = torch.min(q1_pi, q2_pi)
        alpha = self.alpha.detach()
        actor_loss = (alpha * log_prob - q_pi).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()
        for prm in self._critic_params:
            prm.requires_grad_(True)

        # ---- temperature ----
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        if self._log_alpha_min is not None:
            with torch.no_grad():
                self.log_alpha.clamp_(min=self._log_alpha_min)

        # ---- target networks ----
        self._soft_update(self.target1, self.critic1)
        self._soft_update(self.target2, self.critic2)

        with torch.no_grad():
            y = target.mean(dim=1)
            y_pred = 0.5 * (q1.detach().mean(dim=1) + q2.detach().mean(dim=1))
            var_y = torch.var(y, unbiased=False)
            if float(var_y.item()) > 1e-8:
                explained_var = float((1.0 - torch.var(y - y_pred, unbiased=False) / var_y).item())
            else:
                explained_var = 0.0

        self.stats = SACStats(
            critic_loss=float(critic_loss.item()),
            actor_loss=float(actor_loss.item()),
            alpha_loss=float(alpha_loss.item()),
            alpha=float(self.alpha.item()),
            q_mean=float(q_pi.mean().item()),
            entropy=float(-log_prob.mean().item()),
            explained_var=explained_var,
            grad_steps=self.stats.grad_steps + 1,
        )
        return self.stats

    def _soft_update(self, target: torch.nn.Module, source: torch.nn.Module) -> None:
        tau = self.cfg.tau
        with torch.no_grad():
            tps, sps = list(target.parameters()), list(source.parameters())
            torch._foreach_lerp_(tps, sps, tau)

    # -- persistence --------------------------------------------------------

    def save(self, path: str | Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "sac": asdict(self.cfg),
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "target1": self.target1.state_dict(),
            "target2": self.target2.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "stats": asdict(self.stats),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
        }
        if extra:
            payload.update(extra)
        # Write-then-rename so a crash mid-save never corrupts the checkpoint.
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def load(self, path: str | Path, load_optimizers: bool = False) -> dict:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.actor.load_state_dict(payload["actor"])
        self.critic1.load_state_dict(payload["critic1"])
        self.critic2.load_state_dict(payload["critic2"])
        self.target1.load_state_dict(payload["target1"])
        self.target2.load_state_dict(payload["target2"])
        with torch.no_grad():
            self.log_alpha.copy_(payload["log_alpha"].to(self.device))
        if load_optimizers and "actor_opt" in payload:
            self.actor_opt.load_state_dict(payload["actor_opt"])
            self.critic_opt.load_state_dict(payload["critic_opt"])
            self.alpha_opt.load_state_dict(payload["alpha_opt"])
        if "stats" in payload:
            known = {f.name for f in fields(SACStats)}
            self.stats = SACStats(**{k: v for k, v in payload["stats"].items() if k in known})
        return payload
