"""The multi-head C51 critic of SAC++ and TD3++ (co_gym networks/sacpp_networks.py SACPPCritic)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from sacpp.utils.nn import avg_l1_norm

__all__ = ["MHCritic"]


class _HeadLinear(nn.Module):
    """K independent Linear layers on [K, B, in] -> [K, B, out] (one batched matmul)."""

    def __init__(self, k: int, d_in: int, d_out: int, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(k, d_in, d_out, device=device))
        self.bias = nn.Parameter(torch.empty(k, 1, d_out, device=device))
        bound = 1.0 / math.sqrt(d_in)          # nn.Linear's init distribution, as FastTD3's critic layers
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class MHCritic(nn.Module):
    """raw = AvgL1(Linear_shared(concat(s, a))) of width raw_dim, computed ONCE; then K independent C51 heads (hidden
    widths head_dims) on concat(raw, z_s, z_sa). forward(obs, act, z_s, z_sa) -> logits [K, B, M]; every head's output
    layer is orthogonal with gain 0.01 and zero bias (near-uniform initial distributions). raw_dim 0 and head_dims ()
    mean FastTD3's widths (hidden_dim; hidden_dim, hidden_dim/2, hidden_dim/4).

    shared_layers N > 0 (SAC++: 1): the first N hidden layers of head_dims are one Linear-ReLU stack
    computed once for all heads (built after the raw projection, before the heads); the heads keep the rest.

    [ablation: independent critics] independent_critics=True: K fully separate critics, nothing computed once for all of
    them. Each has its own raw projection (AvgL1 on its own projection) and every layer of head_dims; the layers run
    batched over the K critics (_HeadLinear). Same module names (raw_projection is then a _HeadLinear; shared stays
    empty), same init per critic, logits [K, B, M]. Excludes shared_layers > 0. RAL-SACPP A63."""

    def __init__(self, n_obs: int, n_act: int, latent_dim: int, hidden_dim: int, num_critics: int = 10,
                 num_atoms: int = 101, v_max: float = 5.0, device=None, raw_dim: int = 0, head_dims=(),
                 init: str = "fasttd3", shared_layers: int = 0, independent_critics: bool = False):
        super().__init__()
        if independent_critics and shared_layers:
            raise ValueError("independent critics share nothing: independent_critics excludes shared_layers > 0")
        self.independent = bool(independent_critics)
        self.num_critics, self.num_atoms = num_critics, num_atoms
        self.v_min, self.v_max = -float(v_max), float(v_max)
        raw_dim = raw_dim or hidden_dim
        head_dims = tuple(head_dims) or (hidden_dim, hidden_dim // 2, hidden_dim // 4)
        if not 0 <= shared_layers < len(head_dims):
            raise ValueError(f"shared_layers must leave each head at least one hidden layer, got {shared_layers} of "
                             f"{len(head_dims)}")
        if self.independent:               # [ablation: independent critics] one projection per critic
            self.raw_projection = _HeadLinear(num_critics, n_obs + n_act, raw_dim, device)
        else:
            self.raw_projection = nn.Linear(n_obs + n_act, raw_dim, device=device)
        widths = (raw_dim + 2 * latent_dim,) + head_dims
        self.shared = nn.ModuleList(nn.Linear(a, b, device=device)
                                    for a, b in zip(widths[:shared_layers], widths[1:shared_layers + 1]))
        widths = widths[shared_layers:]
        self.hidden = nn.ModuleList(_HeadLinear(num_critics, a, b, device) for a, b in zip(widths[:-1], widths[1:]))
        self.out = _HeadLinear(num_critics, widths[-1], num_atoms, device)
        with torch.no_grad():
            if init == "orthogonal":       # the report's: orthogonal per head (SACPPCritic / weight_init), zero bias
                if self.independent:       # orthogonal per critic, on (raw, d_in)
                    for w in self.raw_projection.weight:
                        nn.init.orthogonal_(w.T)
                else:
                    nn.init.orthogonal_(self.raw_projection.weight)
                self.raw_projection.bias.zero_()
                for layer in self.shared:
                    nn.init.orthogonal_(layer.weight)
                    layer.bias.zero_()
                for layer in self.hidden:
                    for w in layer.weight:
                        nn.init.orthogonal_(w.T)
                    layer.bias.zero_()
            for w in self.out.weight:          # [d_in, M] per head; orthogonal on the (M, d_in) matrix as the report
                nn.init.orthogonal_(w.T, gain=0.01)
            self.out.bias.zero_()
        self.register_buffer("q_support", torch.linspace(self.v_min, self.v_max, num_atoms, device=device))

    def forward(self, obs, act, z_s, z_sa):
        if self.independent:
            return self._forward_independent(obs, act, z_s, z_sa)
        raw = avg_l1_norm(self.raw_projection(torch.cat((obs, act), dim=-1)))
        x = torch.cat((raw, z_s, z_sa), dim=-1)
        for layer in self.shared:          # the shared trunk; empty with shared_layers 0
            x = F.relu(layer(x))
        x = x.unsqueeze(0).expand(self.num_critics, -1, -1)
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.out(x)

    def _forward_independent(self, obs, act, z_s, z_sa):
        """[ablation: independent critics] K critics on the same (s, a): per-critic projection and AvgL1 on [K, B, raw]
        (over each critic's own features), then each critic's latents and its hidden and output layers."""
        k = self.num_critics
        x = torch.cat((obs, act), dim=-1).unsqueeze(0).expand(k, -1, -1)
        x = avg_l1_norm(self.raw_projection(x))
        if z_s.shape[-1] or z_sa.shape[-1]:    # the SALE latents per critic; zero width with --sacppmh_sale 0
            x = torch.cat((x, torch.cat((z_s, z_sa), dim=-1).unsqueeze(0).expand(k, -1, -1)), dim=-1)
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.out(x)

    def get_value(self, logits):
        """Expected values [K, B] (fp32) of logits [K, B, M]."""
        return (torch.softmax(logits.float(), dim=-1) * self.q_support).sum(-1)
