"""The representation SAC++ and TD3++ inherit from TD3-R (external/td3_r/cogym_tt_v2.1, co_gym
networks/sacpp_networks.py SACPPRepresentation): an encoder z_s = AvgL1(f(s)) and a latent predictor z_sa = g(z_s, a),
in three copies — online (trained by L_R), fixed (hard refresh of online, read by the critic) and target-fixed (Polyak
of fixed, read by the target critic). Settings: RepresentationConfig (CLI --td3r_<name>)."""
from __future__ import annotations

import copy
import dataclasses
from itertools import chain

import torch
import torch.nn.functional as F
from torch import nn

from sacpp.utils.cli import split_prefixed_argv
from sacpp.utils.nn import avg_l1_norm

__all__ = ["Representation", "RepresentationConfig", "representation_loss", "split_representation_argv"]


@dataclasses.dataclass
class RepresentationConfig:
    """Representation settings (CLI --td3r_<name>; the TD3-R flag names are kept). Defaults = TD3-R's
    td3_r_config.yaml; the report preset sets repr_delay to the updates per vector step (one online update per vector
    step) and the refresh base to 250."""

    latent_state_dim: int = 128
    encoder_hidden_dim: int = 256      # TD3-R's encoder_hidden_dims: [256], applied to encoder and predictor alike
    encoder_layers: int = 1            # number of hidden layers of that width
    encoder_lr: float = 3e-4
    repr_delay: int = 4                # online representation update every repr_delay gradient updates
    fixed_encoder_update_freq_base: int = 250   # fixed refresh every base * repr_delay gradient updates
    target_tau: float = -1.0           # Polyak rate of the target-fixed pair; < 0 = FastTD3's --tau (the critic's rate)

    @property
    def fixed_encoder_update_freq(self) -> int:
        return self.fixed_encoder_update_freq_base * self.repr_delay

    def validate(self) -> "RepresentationConfig":
        for name in ("latent_state_dim", "encoder_hidden_dim", "encoder_layers", "repr_delay",
                     "fixed_encoder_update_freq_base"):
            if getattr(self, name) < 1:
                raise ValueError(f"--td3r_{name} must be a positive integer, got {getattr(self, name)}")
        if not self.encoder_lr > 0.0:
            raise ValueError(f"--td3r_encoder_lr must be > 0, got {self.encoder_lr}")
        if not (self.target_tau < 0 or 0.0 < self.target_tau <= 1.0):
            raise ValueError(f"--td3r_target_tau must be in (0, 1], or < 0 for --tau; got {self.target_tau}")
        return self


def split_representation_argv(argv):
    """(RepresentationConfig from the --td3r_* tokens, argv without them)."""
    return split_prefixed_argv(argv, "--td3r_", RepresentationConfig)


def _mlp(n_in, hidden, n_layers, n_out, device=None):
    layers = []
    for _ in range(n_layers):
        layers += [nn.Linear(n_in, hidden, device=device), nn.ReLU()]
        n_in = hidden
    layers.append(nn.Linear(n_in, n_out, device=device))
    return nn.Sequential(*layers)


def _orthogonal_init(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight)
        nn.init.zeros_(m.bias)


class _Encoder(nn.Module):
    def __init__(self, n_obs, latent, hidden, n_layers, device=None):
        super().__init__()
        self.net = _mlp(n_obs, hidden, n_layers, latent, device)

    def forward(self, obs):
        return avg_l1_norm(self.net(obs))


class _Predictor(nn.Module):
    def __init__(self, n_act, latent, hidden, n_layers, device=None):
        super().__init__()
        self.net = _mlp(latent + n_act, hidden, n_layers, latent, device)

    def forward(self, z_s, act):
        return self.net(torch.cat((z_s, act), dim=-1))


class Representation(nn.Module):
    """The three encoder/predictor pairs: online (trained by L_R), fixed (hard refresh of online) and target fixed
    (Polyak of fixed). All three start equal; fixed and target-fixed never require grad."""

    def __init__(self, n_obs: int, n_act: int, args: RepresentationConfig, device=None):
        super().__init__()
        lat, hid, nl = args.latent_state_dim, args.encoder_hidden_dim, args.encoder_layers
        self.encoder = _Encoder(n_obs, lat, hid, nl, device)
        self.predictor = _Predictor(n_act, lat, hid, nl, device)
        self.encoder.apply(_orthogonal_init)
        self.predictor.apply(_orthogonal_init)
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_predictor = copy.deepcopy(self.predictor).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_predictor_target = copy.deepcopy(self.predictor).requires_grad_(False)
        self.latent_dim = lat

    def online_parameters(self):
        return chain(self.encoder.parameters(), self.predictor.parameters())

    def forward(self, obs, act):
        z_s = self.encoder(obs)
        return z_s, self.predictor(z_s, act)

    def fixed_features(self, obs, act):
        """(z_s, z_sa) of the fixed pair. z_s carries no graph (frozen weights, obs is data); z_sa keeps d/d act."""
        z_s = self.fixed_encoder(obs)
        return z_s, self.fixed_predictor(z_s, act)

    def target_features(self, obs, act):
        z_s = self.fixed_encoder_target(obs)
        return z_s, self.fixed_predictor_target(z_s, act)

    @torch.no_grad()
    def refresh(self):
        """online -> fixed (in-place copies: parameter storage stays put for CUDA graphs)."""
        for src, dst in ((self.encoder, self.fixed_encoder), (self.predictor, self.fixed_predictor)):
            torch._foreach_copy_([p.data for p in dst.parameters()], [p.data for p in src.parameters()])

    @torch.no_grad()
    def update_target(self, tau: float):
        """fixed -> target fixed, Polyak with weight tau on the source."""
        for src, dst in ((self.fixed_encoder, self.fixed_encoder_target),
                         (self.fixed_predictor, self.fixed_predictor_target)):
            d = [p.data for p in dst.parameters()]
            torch._foreach_mul_(d, 1.0 - tau)
            torch._foreach_add_(d, [p.data for p in src.parameters()], alpha=tau)


def representation_loss(rep: Representation, obs, act, next_obs):
    """L_R = MSE(predictor(encoder(s), a), sg(encoder(s'))) of the online pair."""
    _, z_sa = rep(obs, act)
    with torch.no_grad():
        z_next = rep.encoder(next_obs)
    return F.mse_loss(z_sa.float(), z_next.float())
