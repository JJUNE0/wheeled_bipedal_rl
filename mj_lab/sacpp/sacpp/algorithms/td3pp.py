"""TD3++ (the report's companion method; co_gym algorithms/td3pp.py `TD3PP`).

SAC++'s critic (K = 10 C51 heads on the shared raw projection and the fixed latents, FastTD3's widths), its UBOC
shifted-mixture target WITHOUT an entropy term, FastTD3's reward normaliser (g_max = v_max) and recent-mixture replay;
FastTD3's own deterministic actor, exploration noise and clipped target-policy smoothing, the actor maximising the
heads' mean expected value. Settings: the critic and replay fields of SACPPConfig (--sacppmh_*) at their field
defaults (no preset; the temperature / actor / width flags are unused) and FastTD3's flags (policy_noise, noise_clip, std_min / std_max).
"""
from __future__ import annotations

import torch
from torch.amp import autocast

from sacpp.algorithms.base import MultiHeadAlgorithm
from sacpp.utils.distributional import head_value, multihead_ce_loss, uboc_target

__all__ = ["LOG_KEYS", "TD3PP"]

LOG_KEYS = ("head_q_std", "target_outside_mass", "edge_low_mass", "edge_high_mass")


class TD3PP(MultiHeadAlgorithm):
    """TD3++ on FastTD3's loop. The representation always follows the per-update clock (target-fixed Polyak'd with
    every critic update), whatever --sacppmh_rep_target_period says."""

    name = "TD3++ multi-head (FastTD3 framework)"
    log_keys = LOG_KEYS

    @staticmethod
    def resolve_settings(args, config, rep_config, argv) -> None:
        # SAC++-only network / order / precision variants: refuse them rather than run the default under their name
        defaults = type(config)()
        unsupported = [name for name in ("sale", "actor_first", "target_fp32", "shared_layers", "independent_critics", "noise_repeat_mu")
                       if getattr(config, name) != getattr(defaults, name)]
        if unsupported:
            raise ValueError(f"TD3++ does not implement --sacppmh_{', --sacppmh_'.join(unsupported)}")

    # ---------------------------------------------------------------------------------------------- networks
    def make_actor(self):
        """FastTD3's deterministic Actor with its per-env exploration noise (std_min .. std_max)."""
        from sacpp.networks.td3_actor import Actor

        args = self.args
        kwargs = {
            "n_obs": self.n_obs,
            "n_act": self.n_act,
            "num_envs": args.num_envs,
            "device": self.device,
            "init_scale": args.init_scale,
            "hidden_dim": args.actor_hidden_dim,
            "std_min": args.std_min,
            "std_max": args.std_max,
        }
        return Actor, kwargs

    def critic_kwargs(self) -> dict:
        cfg = self.config
        return {
            "n_obs": self.n_critic_obs,
            "n_act": self.n_act,
            "latent_dim": self.rep_config.latent_state_dim,
            "hidden_dim": self.args.critic_hidden_dim,
            "num_critics": cfg.num_critics,
            "num_atoms": cfg.num_atoms,
            "v_max": cfg.v_max,
            "device": self.device,
        }

    def on_representation_built(self) -> None:
        print(f"Using {self.name}")

    # ---------------------------------------------------------------------------------------------- updates
    def update_critic(self, data, logs_dict):
        """Cross-entropy of the K heads to the UBOC target; next action = actor(s') + clipped noise (TD3)."""
        args = self.args
        with autocast(
            device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
        ):
            observations = data["observations"]
            next_observations = data["next"]["observations"]
            if self.asymmetric_obs:
                critic_observations = data["critic_observations"]
                next_critic_observations = data["next"]["critic_observations"]
            else:
                critic_observations = observations
                next_critic_observations = next_observations
            actions = data["actions"]
            rewards = data["next"]["rewards"]
            dones = data["next"]["dones"].bool()
            truncations = data["next"]["truncations"].bool()
            if args.disable_bootstrap:
                bootstrap = (~dones).float()
            else:
                bootstrap = (truncations | ~dones).float()

            clipped_noise = torch.randn_like(actions)
            clipped_noise = clipped_noise.mul(args.policy_noise).clamp(
                -args.noise_clip, args.noise_clip
            )

            next_state_actions = (self.actor(next_observations) + clipped_noise).clamp(
                self.action_low, self.action_high
            )
            discount = args.gamma ** data["next"]["effective_n_steps"]

            with torch.no_grad():
                # the target critic reads the target-fixed latents of (s_{t+n}, a')
                next_z_s, next_z_sa = self.rep.target_features(
                    next_critic_observations, next_state_actions
                )
                # UBOC shifted-mixture target over the K target heads (no entropy term), in fp32 outside autocast
                # (bf16 rounding of Q would collapse the head std)
                with autocast(device_type=self.amp_device_type, enabled=False):
                    t_logits = self.qnet_target(
                        next_critic_observations.float(),
                        next_state_actions.float(),
                        next_z_s.float(),
                        next_z_sa.float(),
                    )
                    target_dist, target_stats = uboc_target(
                        t_logits,
                        rewards,
                        bootstrap,
                        discount,
                        torch.zeros_like(rewards, dtype=torch.float32),
                        self.qnet_target.q_support,
                        self.beta,
                    )

            # the online critic reads the fixed latents of (s, a)
            with torch.no_grad():
                z_s, z_sa = self.rep.fixed_features(critic_observations, actions)
            qf = self.qnet(critic_observations, actions, z_s, z_sa)
            qf_loss, (edge_low, edge_high) = multihead_ce_loss(qf, target_dist)

        self.q_optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(qf_loss).backward()
        self.scaler.unscale_(self.q_optimizer)
        if args.use_grad_norm_clipping:
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.qnet.parameters(),
                max_norm=args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
            )
        else:
            critic_grad_norm = torch.tensor(0.0, device=self.device)
        self.scaler.step(self.q_optimizer)
        self.scaler.update()

        logs_dict["critic_grad_norm"] = critic_grad_norm.detach()
        logs_dict["qf_loss"] = qf_loss.detach()
        logs_dict["qf_max"] = target_stats["q_next_mean"].max().detach()
        logs_dict["qf_min"] = target_stats["q_next_mean"].min().detach()
        logs_dict["head_q_std"] = target_stats["head_q_std"].detach()
        logs_dict["target_outside_mass"] = target_stats["target_outside_mass"].detach()
        logs_dict["edge_low_mass"] = edge_low.detach()
        logs_dict["edge_high_mass"] = edge_high.detach()
        return logs_dict

    def update_actor(self, data, logs_dict):
        """Deterministic actor: -mean_b agg_k Q_k(s, pi(s)), Q_k the heads' expected values."""
        cfg, args = self.config, self.args
        with autocast(
            device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
        ):
            critic_observations = (
                data["critic_observations"]
                if self.asymmetric_obs
                else data["observations"]
            )

            # the fixed representation pair is frozen; dQ/da also flows through the fixed predictor's z_sa
            pi_actions = self.actor(data["observations"])
            with torch.no_grad():
                z_s_pi = self.rep.fixed_encoder(critic_observations)
            z_sa_pi = self.rep.fixed_predictor(z_s_pi, pi_actions)
            # actor_critic: the critic, with --sacppmh_actor_critic_wgrad 0 called with detached parameters (base)
            if cfg.actor_q_mode == "corrected":
                # a std across heads needs fp32 heads
                with autocast(device_type=self.amp_device_type, enabled=False):
                    logits_pi = self.actor_critic(critic_observations.float(), pi_actions.float(), z_s_pi.float(),
                                                z_sa_pi.float())
            else:
                logits_pi = self.actor_critic(critic_observations, pi_actions, z_s_pi, z_sa_pi)
            actor_loss = -head_value(self.qnet.get_value(logits_pi), cfg.actor_q_mode, self.beta).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(actor_loss).backward()
        self.scaler.unscale_(self.actor_optimizer)
        if args.use_grad_norm_clipping:
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(),
                max_norm=args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
            )
        else:
            actor_grad_norm = torch.tensor(0.0, device=self.device)
        self.scaler.step(self.actor_optimizer)
        self.scaler.update()
        logs_dict["actor_grad_norm"] = actor_grad_norm.detach()
        logs_dict["actor_loss"] = actor_loss.detach()
        return logs_dict

    # ---------------------------------------------------------------------------------------------- logging
    def diagnostics(self, logs_dict) -> dict:
        """Head std and support saturation."""
        return {k: logs_dict[k].mean() for k in self.log_keys}
