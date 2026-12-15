"""Temporally repeated exploration noise (FlashSAC, flash_rl/agents/flashSAC/agent.py `_sample_flashsac_actions`) for
the tanh-Gaussian rollout policy of SAC++ (algorithms/sacpp.py SACPP.rollout_policy; on in the 'sacpp' preset: mu 2, max_n 16).

The Gaussian noise eps of the rollout action tanh(mean + std * eps) is held for n vector steps; n is drawn from the
truncated zeta distribution P(n) ∝ n^-mu, n = 1..max_n, and redrawn (with a fresh eps) when the hold ends. As in
FlashSAC, one draw of n is shared by all envs and episode boundaries do not reset it. FlashSAC: mu 2, max_n 16
(mean hold ≈ 2.1 steps). Only data collection changes; evaluation (the deterministic tanh(mean)) and the updates do not.
"""
from __future__ import annotations

import random

import torch

__all__ = ["RepeatedNoisePolicy", "zeta_pmf"]


def zeta_pmf(mu: float, max_n: int) -> list:
    """P(n) ∝ n^-mu for n = 1..max_n (FlashSAC's _build_truncated_zeta_cdf, as a pmf)."""
    w = [n ** (-mu) for n in range(1, max_n + 1)]
    z = sum(w)
    return [x / z for x in w]


class RepeatedNoisePolicy:
    """Rollout policy obs -> action in (-1, 1) with repeated noise. `dist_params(obs) -> (mean, log_std)` is the actor's
    (possibly torch.compiled) distribution head; the hold length is drawn on the host from `seed`, so no device sync."""

    def __init__(self, dist_params, mu: float = 2.0, max_n: int = 16, seed: int = 0):
        if not mu > 0 or max_n < 1:
            raise ValueError(f"need mu > 0 and max_n >= 1, got {mu}, {max_n}")
        self.dist_params = dist_params
        self.pmf = zeta_pmf(mu, max_n)
        self.rng = random.Random(seed)
        self.noise = None
        self.count = 0
        self.n = 1

    def draw_n(self) -> int:
        return self.rng.choices(range(1, len(self.pmf) + 1), weights=self.pmf)[0]

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor, dones: torch.Tensor = None) -> torch.Tensor:
        mean, log_std = self.dist_params(obs)
        if self.noise is None or self.count >= self.n or self.noise.shape != mean.shape:
            self.noise = torch.randn(mean.shape, device=mean.device, dtype=torch.float32)
            self.n, self.count = self.draw_n(), 0
        self.count += 1
        return torch.tanh(mean.float() + log_std.float().exp() * self.noise)
