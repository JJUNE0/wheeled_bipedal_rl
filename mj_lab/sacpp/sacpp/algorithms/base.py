"""What SAC++ and TD3++ share (co_gym algorithms/base.py): the network set and its construction order, the optimisers
and LR schedules, the representation update, the critic target update. Each algorithm adds its actor, its critic
target, its actor update and its diagnostics; core/trainer.py runs the loop around them (including the
representation target / refresh clocks).

Construction order (representation, actor, its detached rollout copy, critic, target critic) fixes the seeded
initialisation and is part of the reproducibility contract: do not reorder build()."""
from __future__ import annotations

import torch
from torch import optim
from torch.amp import autocast

from sacpp.networks.multihead import MHCritic
from sacpp.networks.representation import Representation, representation_loss
from sacpp.utils.nn import soft_update

__all__ = ["MultiHeadAlgorithm"]


class MultiHeadAlgorithm:
    """Base of the multi-head (K-head C51 critic + representation + RMR) algorithms.

    Built by core/trainer.py with FastTD3's resolved `args`, the algorithm `config` (--sacppmh_*), the representation
    config `rep_config` (--td3r_*), UBOC's `beta`, the device / AMP settings and the environment's dimensions. The
    trainer calls build(), then update_critic / update_representation / update_actor (torch.compiled when
    --compile) and update_critic_target; the representation clocks, sampling and everything else that consumes
    Python state stay in the trainer."""

    name = "multi-head"
    log_keys: tuple = ()

    def __init__(self, args, config, rep_config, beta: float, *, device, amp_enabled: bool, amp_device_type: str,
                 amp_dtype, scaler, n_obs: int, n_act: int, n_critic_obs: int, env_type: str, asymmetric_obs: bool,
                 reward_normalizer):
        self.args, self.config, self.rep_config, self.beta = args, config, rep_config, beta
        self.device, self.scaler = device, scaler
        self.amp_enabled, self.amp_device_type, self.amp_dtype = amp_enabled, amp_device_type, amp_dtype
        self.n_obs, self.n_act, self.n_critic_obs = n_obs, n_act, n_critic_obs
        self.env_type, self.asymmetric_obs = env_type, asymmetric_obs
        self.reward_normalizer = reward_normalizer
        self.action_low, self.action_high = -1.0, 1.0

    # ---------------------------------------------------------------------------------------------- settings
    @staticmethod
    def resolve_settings(args, config, rep_config, argv) -> None:
        """Apply algorithm presets to the parsed settings (before they are printed). Default: nothing."""

    @property
    def rep_target_period(self) -> int:
        """0: target-fixed pair Polyak'd every gradient update (and refreshed on the update clock); N > 0: every N
        vector steps."""
        return 0

    @property
    def actor_first(self) -> bool:
        """True: the trainer runs a due actor update before the critic update of the same iteration."""
        return False

    @property
    def uses_representation(self) -> bool:
        """False: the critic reads no latents, and the trainer skips the representation's updates and clocks."""
        return True

    # ---------------------------------------------------------------------------------------------- networks
    def make_actor(self):
        """(actor class, kwargs). The actor and its detached rollout copy are built from these."""
        raise NotImplementedError

    def critic_kwargs(self) -> dict:
        """Kwargs of the critic class (critic_class())."""
        raise NotImplementedError

    def critic_class(self):
        """The critic network class. Default: MHCritic (K C51 heads on a shared raw projection)."""
        return MHCritic

    def build(self) -> None:
        """Networks, optimisers and LR schedules, in the fixed order."""
        args = self.args
        actor_cls, actor_kwargs = self.make_actor()
        critic_kwargs = self.critic_kwargs()
        self.rep = Representation(self.n_critic_obs, self.n_act, self.rep_config, device=self.device)
        self.on_representation_built()

        self.actor = actor_cls(**actor_kwargs)

        from tensordict import from_module

        self.actor_detach = actor_cls(**actor_kwargs)
        # actor_detach shares the actor's parameter storage, detached (no grad): the rollout policy always acts with
        # the current weights, without tracking gradients
        from_module(self.actor).data.to_module(self.actor_detach)
        self.policy = self.actor_detach.explore

        critic_cls = self.critic_class()
        self.qnet = critic_cls(**critic_kwargs)
        self.qnet_target = critic_cls(**critic_kwargs)
        self.qnet_target.load_state_dict(self.qnet.state_dict())

        self.q_optimizer = optim.AdamW(
            list(self.qnet.parameters()),
            lr=torch.tensor(args.critic_learning_rate, device=self.device),
            weight_decay=args.weight_decay,
        )
        self.actor_optimizer = optim.AdamW(
            list(self.actor.parameters()),
            lr=torch.tensor(args.actor_learning_rate, device=self.device),
            weight_decay=args.weight_decay,
        )
        self.build_extra()
        # the online encoder / predictor have their own Adam (encoder_lr), no schedule
        self.repr_optimizer = optim.Adam(
            list(self.rep.online_parameters()),
            lr=torch.tensor(self.rep_config.encoder_lr, device=self.device),
        )
        self.q_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.q_optimizer,
            T_max=args.total_timesteps,
            eta_min=torch.tensor(args.critic_learning_rate_end, device=self.device),
        )
        self.actor_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.actor_optimizer,
            T_max=args.total_timesteps,
            eta_min=torch.tensor(args.actor_learning_rate_end, device=self.device),
        )

    def on_representation_built(self) -> None:
        """Hook right after the representation exists (before the actor is built). Default: nothing."""

    def build_extra(self) -> None:
        """Hook for algorithm-specific parameters and optimisers (SAC++: the temperature). Default: nothing."""

    def rollout_policy(self, policy):
        """The data-collection policy, given the (compiled) default actor_detach.explore. Default: unchanged."""
        return policy

    # ---------------------------------------------------------------------------------------------- updates
    # Every update keeps zero_grad / backward / optimiser step and its log writes inline, as FastTD3 does, not in a
    # shared helper: torch.compile breaks the graph at backward(), and a break inside a called helper added graphs
    # and recompiles (19 vs 11 in the 2026-10-21 local smoke), so the compiled path would no longer match the
    # recorded runs' wall-clock.
    def update_critic(self, data, logs_dict):
        raise NotImplementedError

    def update_actor(self, data, logs_dict):
        raise NotImplementedError

    def actor_critic(self, *inputs, **kwargs):
        """The critic as the actor update reads it. Default: the critic itself, so the actor's backward also computes
        the critic's weight gradients, which the next critic step discards (Tier C). --sacppmh_actor_critic_wgrad 0:
        the critic called with its parameters detached (torch.func.functional_call; buffers are its own), so no
        weight gradient is computed (FlashSAC turns requires_grad off around that forward). A module that shares
        detached storage instead failed under CUDA graphs ("accessing tensor output of CUDAGraphs that has been
        overwritten"); this form keeps the actor parameters identical (local GPU check, reduce-overhead)."""
        if self.config.actor_critic_wgrad:
            return self.qnet(*inputs, **kwargs)
        params = {name: p.detach() for name, p in self.qnet.named_parameters()}
        return torch.func.functional_call(self.qnet, params, inputs, kwargs)

    def update_representation(self, obs, act, next_obs, logs_dict):
        """Online encoder / predictor on L_R = MSE(z_sa, sg(N(encoder(s'))))."""
        with autocast(
            device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
        ):
            repr_loss = representation_loss(self.rep, obs, act, next_obs)
        self.repr_optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(repr_loss).backward()
        self.scaler.unscale_(self.repr_optimizer)
        self.scaler.step(self.repr_optimizer)
        self.scaler.update()
        logs_dict["repr_loss"] = repr_loss.detach()
        return logs_dict

    def update_critic_target(self) -> None:
        soft_update(self.qnet, self.qnet_target, self.args.tau)

    # ---------------------------------------------------------------------------------------------- logging
    def diagnostics(self, logs_dict) -> dict:
        """Algorithm-specific values for the periodic log (read from the last update's logs_dict)."""
        return {k: logs_dict[k].mean() for k in self.log_keys if k in logs_dict}
