"""The tanh-Gaussian actor of SAC++ (co_gym networks/sacpp_networks.py SACPPPolicy), with FastTD3's policy interface:
forward(obs) = deterministic tanh(mean) (evaluation), sample(obs) = (a, log pi(a|s)) reparameterised, explore(obs,
dones) = a sampled rollout action, dist_params(obs) = (mean, log std). TD3++ uses FastTD3's deterministic actor
(networks/td3_actor.py).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["ReportActor"]


class ReportActor(nn.Module):
    """The report's actor (co_gym SACPPPolicy, actor_use_latent false): raw state -> Linear-ReLU per width in `dims`
    (report [256, 256]) -> mean / log-std layers, log std clamped to [log_std_min, log_std_max] (report [-20, 2]),
    every Linear orthogonal with zero bias. log pi includes the action_bounds Jacobian."""

    def __init__(self, n_obs: int, n_act: int, dims=(256, 256), log_std_min: float = -20.0, log_std_max: float = 2.0,
                 action_bounds: float = 1.0, device=None):
        super().__init__()
        layers, d = [], n_obs
        for w in dims:
            layers += [nn.Linear(d, w, device=device), nn.ReLU()]
            d = w
        self.net = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(d, n_act, device=device)
        self.fc_logstd = nn.Linear(d, n_act, device=device)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight)
                nn.init.zeros_(m.bias)
        self.log_std_min, self.log_std_max = float(log_std_min), float(log_std_max)
        self.log_prob_offset = n_act * math.log(action_bounds)

    def dist_params(self, obs):
        h = self.net(obs)
        return self.fc_mu(h), self.fc_logstd(h).clamp(self.log_std_min, self.log_std_max)

    def forward(self, obs):
        """Deterministic action tanh(mean) (evaluation)."""
        return torch.tanh(self.fc_mu(self.net(obs)))

    def sample(self, obs):
        """Reparameterised a ~ pi(.|s) and log pi(a|s) (tanh-Gaussian, with the action_bounds offset)."""
        mean, log_std = self.dist_params(obs)
        eps = torch.randn_like(mean, dtype=torch.float32)
        u = mean + log_std.exp() * eps
        log_prob = (-0.5 * eps.pow(2) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        log_prob = log_prob - (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1)
        return torch.tanh(u), log_prob - self.log_prob_offset

    def explore(self, obs, dones=None, deterministic: bool = False):
        """Rollout action (FastTD3's policy interface)."""
        if deterministic:
            return self(obs)
        return self.sample(obs)[0]
