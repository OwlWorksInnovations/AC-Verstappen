"""Networks for quantile-regression soft actor-critic (QR-SAC).

Why QR-SAC rather than PPO: the environment is a single long-running session
with dozens of cars, so sample efficiency matters and the replay buffer is free
to fill. Distributional critics also handle the heavy-tailed return
distribution you get from crash penalties.

The actor is a tanh-squashed diagonal Gaussian. The critics are twin
quantile networks, each emitting `n_quantiles` values per action.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN = -5.0
LOG_STD_MAX = 1.0


def _mlp(in_dim: int, hidden: list[int], out_dim: int, activation: str = "relu") -> nn.Sequential:
    act = {"relu": nn.ReLU, "elu": nn.ELU, "silu": nn.SiLU}[activation]
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden:
        layers.append(nn.Linear(last, h))
        layers.append(act())
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """obs -> tanh-squashed Gaussian over the action box."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden: list[int] | None = None,
        activation: str = "relu",
    ):
        super().__init__()
        hidden = hidden or [256, 256]
        self.body = _mlp(obs_dim, hidden, hidden[-1], activation)
        self.mean = nn.Linear(hidden[-1], action_dim)
        self.log_std = nn.Linear(hidden[-1], action_dim)
        # Small initial weights keep the initial policy close to deterministic.
        nn.init.uniform_(self.mean.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.mean.bias, -3e-3, 3e-3)
        nn.init.uniform_(self.log_std.weight, -3e-3, 3e-3)
        nn.init.constant_(self.log_std.bias, 0.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        mean = self.mean(h)
        log_std = torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (action, log_prob, pre-tanh action).

        Actions are in [-1, 1] (the env clips throttle/brake to [0, 1]).
        """
        mean, log_std = self.forward(obs)
        if deterministic:
            pre = mean
            action = torch.tanh(pre)
            log_prob = torch.zeros(obs.shape[0], 1, device=obs.device)
            return action, log_prob, pre
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        pre = dist.rsample()
        action = torch.tanh(pre)
        # Change of variables for the tanh squash.
        log_prob = dist.log_prob(pre) - torch.log(1.0 - action.pow(2) + 1e-6)
        return action, log_prob.sum(dim=-1, keepdim=True), pre


class QuantileCritic(nn.Module):
    """(obs, action) -> (batch, n_quantiles) quantile values."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        n_quantiles: int = 32,
        hidden: list[int] | None = None,
        activation: str = "relu",
    ):
        super().__init__()
        hidden = hidden or [256, 256]
        self.n_quantiles = n_quantiles
        self.net = _mlp(obs_dim + action_dim, hidden, n_quantiles, activation)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=-1))


def quantile_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    taus: torch.Tensor,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Quantile Huber loss (Dabney et al. 2018).

    pred:   (batch, n_quantiles) predicted quantiles
    target: (batch, n_quantiles) target quantiles (same ordering)
    taus:   (n_quantiles,)
    """
    # Pairwise TD error: (batch, n_pred, n_target)
    p = pred.unsqueeze(2)
    t = target.unsqueeze(1)
    huber = torch.nn.functional.huber_loss(
        p.expand(-1, -1, t.shape[2]), t.expand(-1, p.shape[1], -1),
        reduction="none", delta=kappa,
    )
    # |tau - 1{target < pred}|
    weight = (taus.view(1, -1, 1) - (t < p.detach()).to(pred.dtype)).abs()
    return (weight * huber).mean()
