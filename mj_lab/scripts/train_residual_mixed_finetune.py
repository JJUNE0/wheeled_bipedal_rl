"""TRAINING_SIM: fine-tune a single stop+motion residual from validated stop10k.

No expert routing. The optional frozen reference is used only in the loss on
stationary histories; deployment still uses one unchanged440-input actor.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from mj_lab.scripts import train_residual_mixed_commands as mixed
from mj_lab.scripts import train_residual_torque as base
from mj_lab.scripts.residual_training import write

base.runtime.setup_imports(False)
from flash_rl.agents.flashSAC.update import (
    update_actor, update_critic, update_target_network, update_temperature,
)

ACTOR_DIM = 440
RESTORE_FILES = ('actor.pt', 'critic.pt', 'target_critic.pt',
                 'temperature.pt', 'reward_normalizer.pt')


def stop_history(observation):
    """All10 target histories must be exactly zero; physical motion can be nonzero."""
    return observation[:, :ACTOR_DIM].reshape(-1, 10, 44)[:, :, 36:39].eq(0).all(dim=(1, 2))


def state_digest(module):
    digest = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        digest.update(key.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def scale_actor_learning_rate(actor, factor):
    for group in actor.optimizer.param_groups:
        group['lr'] *= factor
        if 'initial_lr' in group:
            group['initial_lr'] *= factor
    if actor.scheduler is not None:
        actor.scheduler.base_lrs = [lr * factor for lr in actor.scheduler.base_lrs]
        actor.scheduler._last_lr = [lr * factor for lr in actor.scheduler._last_lr]


def update_actor_preserving_stop(agent, batch, reference, reference_obs, coefficient):
    """Stock SAC actor objective plus stationary normalized mean-action MSE."""
    actor, critic, temperature = agent._actor, agent._critic, agent._temperature
    cfg = agent.cfg
    with torch.autocast(device_type=agent._device.type, dtype=torch.float16, enabled=cfg.use_amp):
        observations = torch.cat((batch['actor_observation'], batch['actor_next_observation']), 0)
        action, extra = actor(observations=observations, training=True)
        action = action.chunk(2)[0]; log_prob = extra['log_prob'].chunk(2)[0]
        critic.network.requires_grad_(False)
        try:
            qs, _ = critic(observations=batch['observation'], actions=action, training=False)
        finally:
            critic.network.requires_grad_(True)
        q = torch.minimum(qs[0], qs[1])
        sac_loss = (temperature().detach() * log_prob - q).mean()
        if cfg.actor_bc_alpha > 0:
            sac_loss = sac_loss + cfg.actor_bc_alpha * q.abs().mean().detach() * (action-batch['action']).square().mean()
        preservation = torch.zeros((), device=agent._device)
        if len(reference_obs):
            mean, _ = actor.network.get_mean_and_std(reference_obs, training=False)
            with torch.no_grad():
                old_mean, _ = reference.get_mean_and_std(reference_obs, training=False)
            preservation = (mean.tanh()-old_mean.tanh()).square().mean()
        loss = sac_loss + coefficient * preservation
    actor.optimizer.zero_grad(set_to_none=True)
    if cfg.use_amp:
        agent._grad_scaler.scale(loss).backward()
        agent._grad_scaler.step(actor.optimizer); agent._grad_scaler.update()
    else:
        loss.backward(); actor.optimizer.step()
    if actor.scheduler is not None:
        actor.scheduler.step()
    actor.normalize_parameters()
    return {'actor/loss': loss, 'actor/entropy': -log_prob.mean(),
            'actor/mean_action': action.mean(), 'finetune/sac_actor_loss': sac_loss,
            'finetune/stop_action_mse': preservation,
            'finetune/stop_reference_batch_size': len(reference_obs)}


class FineTuneController:
    def __init__(self, agent, env, args):
        self.agent, self.args = agent, args
        self.vector_step = self.actor_updates = self.temperature_updates = 0
        self.warmup_checked = False
        folder = args.warmstart.resolve()
        for name, network in [('actor.pt', agent._actor), ('critic.pt', agent._critic),
                              ('target_critic.pt', agent._target_critic), ('temperature.pt', agent._temperature)]:
            network.load(str(folder/name), load_optimizer=False)
        if agent.reward_normalizer is None:
            raise ValueError('Warm-start requires the saved reward normalizer')
        agent.reward_normalizer.load(str(folder/'reward_normalizer.pt'))
        # New episodes cannot continue the saved per-world return accumulator.
        # Preserve scale statistics/max, but reset the previous trajectory.
        agent.reward_normalizer.G_r = torch.zeros(env.num_envs, device=agent._device)
        if args.alpha_min:
            base.clamp_temperature(agent._temperature, args.alpha_min)
        if args.fixed_alpha is not None:
            with torch.no_grad():
                agent._temperature.network.log_temp.fill_(math.log(args.fixed_alpha))
            agent._temperature.network.requires_grad_(False)
        scale_actor_learning_rate(agent._actor, args.actor_lr_scale)
        self.reference = (copy.deepcopy(agent._actor.network).eval().requires_grad_(False)
                          if args.stop_preservation_coef else None)
        self.initial_actor = state_digest(agent._actor.network)
        self.initial_critic = state_digest(agent._critic.network)
        self.initial_temperature = float(agent._temperature().detach())
        self.reference_digest = state_digest(self.reference) if self.reference is not None else None
        assert agent._update_step == 0
        assert all(not net.optimizer.state for net in (agent._actor, agent._critic, agent._temperature))
        self.initialization = dict(execution_domain='TRAINING_SIM', evidence_status='PASS',
            actor_state_sha256=self.initial_actor, critic_state_sha256=self.initial_critic,
            target_critic_state_sha256=state_digest(agent._target_critic.network),
            warmstart_files_sha256={name:base.runtime.sha256(folder/name) for name in RESTORE_FILES},
            replay_fresh=True, optimizers_fresh=True, update_counter=agent._update_step,
            discounted_accumulator_reset=True, reward_denominator=float(self.denominator()),
            initial_alpha=self.initial_temperature, actor_lr=agent._actor.optimizer.param_groups[0]['lr'],
            critic_lr=agent._critic.optimizer.param_groups[0]['lr'], deployed_actor_count=1,
            reference_is_training_only=self.reference is not None)
        if args.output.exists():
            write(args.output/'finetune_initialization.json', self.initialization)
        original_sample = agent.sample_actions
        def sample_actions(interaction_step, prev_transition, training):
            if training:
                self.vector_step = int(interaction_step)
            return original_sample(interaction_step, prev_transition, training)
        agent.sample_actions = sample_actions
        agent.update = self.update
        agent.finetune_controller = self

    def denominator(self):
        r = self.agent.reward_normalizer
        return torch.maximum((r.G_rms.var+r.epsilon).sqrt(), r.G_r_max/r.G_max)

    def verify_warmup(self):
        assert state_digest(self.agent._actor.network) == self.initial_actor
        assert self.actor_updates == self.temperature_updates == 0
        assert float(self.agent._temperature().detach()) == self.initial_temperature
        if self.args.output.exists():
            write(self.args.output/'finetune_warmup_check.json', dict(
                execution_domain='TRAINING_SIM', evidence_status='PASS', vector_step=self.vector_step,
                warmup_vector_steps=self.args.critic_warmup_steps, actor_unchanged=True,
                temperature_unchanged=True,
                critic_changed=state_digest(self.agent._critic.network) != self.initial_critic,
                critic_updates=self.agent._update_step))
        self.warmup_checked = True

    def update(self):
        a = self.agent; cfg = a.cfg
        batch = {key:value.to(a._device, non_blocking=True) for key,value in a._replay_buffer.sample().items()}
        batch['actor_observation'] = batch['observation'][:, :ACTOR_DIM]
        batch['actor_next_observation'] = batch['next_observation'][:, :ACTOR_DIM]
        batch['observation'] = batch['observation'][:, a._critic_offset:]
        batch['next_observation'] = batch['next_observation'][:, a._critic_offset:]
        batch['reward'] = a.reward_normalizer.normalize_rewards(batch['reward'])
        warming = self.vector_step <= self.args.critic_warmup_steps
        info = {}
        if not warming and not self.warmup_checked:
            self.verify_warmup()
        if not warming and a._update_step % cfg.actor_update_period == 0:
            if self.reference is None:
                info.update(update_actor(a._actor, a._critic, a._temperature, batch,
                    cfg.actor_bc_alpha, a._device, cfg.use_amp, a._grad_scaler))
            else:
                extra = a._replay_buffer.sample()['observation'].to(a._device)[:, :ACTOR_DIM]
                stop = extra[stop_history(extra)][:self.args.stop_reference_batch_size]
                info.update(update_actor_preserving_stop(a, batch, self.reference, stop,
                                                         self.args.stop_preservation_coef))
            self.actor_updates += 1
            if self.args.fixed_alpha is None:
                info.update(update_temperature(a._temperature, info['actor/entropy'], cfg.temp_target_entropy))
                self.temperature_updates += 1
        info.update(update_critic(a._actor, a._critic, a._target_critic, a._temperature, batch,
            cfg.critic_min_v, cfg.critic_max_v, cfg.critic_num_bins, cfg.gamma,
            cfg.n_step, a._device, cfg.use_amp, a._grad_scaler))
        update_target_network(a._target_critic); a._update_step += 1
        info.update({'temperature/value_post_update': a._temperature().detach(),
            'finetune/critic_only_warmup': float(warming), 'finetune/actor_updates': self.actor_updates,
            'finetune/temperature_updates': self.temperature_updates,
            'finetune/actor_lr': a._actor.optimizer.param_groups[0]['lr'],
            'finetune/critic_lr': a._critic.optimizer.param_groups[0]['lr'],
            'finetune/reward_denominator': self.denominator().mean()})
        return {k:float(v.detach().mean()) if torch.is_tensor(v) else float(v)
                for k,v in info.items() if not isinstance(v, dict)}

    def finish(self):
        if not self.warmup_checked:
            self.verify_warmup()
        if self.reference is not None:
            assert state_digest(self.reference) == self.reference_digest
            assert all(p.grad is None for p in self.reference.parameters())
        write(self.args.output/'finetune_final_check.json', dict(
            execution_domain='TRAINING_SIM', evidence_status='PASS', vector_step=self.vector_step,
            actor_updates=self.actor_updates, temperature_updates=self.temperature_updates,
            warmup_verified=self.warmup_checked,
            actor_changed=state_digest(self.agent._actor.network) != self.initial_actor,
            reference_unchanged=True if self.reference is not None else None, deployed_actor_count=1))


def factory(env, reference, args):
    agent = base.fresh_agent(env, reference, args)
    FineTuneController(agent, env, args)
    return agent


def parser():
    p = mixed.parser(); p.description = __doc__
    p.add_argument('--warmstart', type=Path, required=True)
    p.add_argument('--critic-warmup-steps', type=int, default=1000)
    p.add_argument('--actor-lr-scale', type=float, default=1/3)
    p.add_argument('--fixed-alpha', type=float)
    p.add_argument('--stop-preservation-coef', type=float, default=0.)
    p.add_argument('--stop-reference-batch-size', type=int, default=512)
    return p


def validate(p, args):
    base.validate_args(p, args)
    if not 0 <= args.moving_fraction <= 1 or not 0 <= args.initial_stop_seconds < args.episode_seconds:
        p.error('Invalid mixed command settings')
    if args.critic_warmup_steps < 0 or args.stop_reference_batch_size <= 0:
        p.error('Invalid warmup/reference batch size')
    if not math.isfinite(args.actor_lr_scale) or args.actor_lr_scale <= 0:
        p.error('Actor LR scale must be finite and positive')
    if not math.isfinite(args.stop_preservation_coef) or args.stop_preservation_coef < 0:
        p.error('Preservation coefficient must be finite and nonnegative')
    if args.fixed_alpha is not None and (not math.isfinite(args.fixed_alpha) or args.fixed_alpha <= 0 or args.fixed_alpha < args.alpha_min):
        p.error('Fixed alpha must be finite, positive and >= alpha floor')
    args.warmstart = args.warmstart.resolve()
    for name in RESTORE_FILES + ('residual.json',):
        if not (args.warmstart/name).is_file():
            p.error('Missing warm-start file: '+name)
    saved = json.loads((args.warmstart/'residual.json').read_text())
    current = mixed.environment_config(args).residual_manifest()
    for key in ['actor_obs_dim', 'critic_obs_dim', 'action_dim', 'actor_hz',
                'teacher_hz', 'physics_hz', 'torque_residual_limit_nm',
                'actual_reward_definition_sha256', 'actor_sensor_source', 'residual_torque_filter']:
        if saved.get(key) != current.get(key):
            p.error('Warm-start contract mismatch: '+key)
    reference = json.loads(args.reference_config.read_text())['flash_sac_agent']
    for key in ['gamma', 'n_step', 'normalize_reward', 'normalized_G_max',
                'actor_num_blocks', 'actor_hidden_dim', 'critic_num_blocks',
                'critic_hidden_dim', 'critic_num_bins', 'critic_min_v', 'critic_max_v']:
        actual = args.gamma if key == 'gamma' else reference[key]
        if saved['flash_sac_agent'][key] != actual:
            p.error('Warm-start agent mismatch: '+key)


def main():
    p = parser(); args = p.parse_args(); validate(p, args)
    metadata = dict(initialization='Warm-start actor/critic/target critic/temperature/reward-scale statistics; fresh optimizers/replay/update counters; frozen Teacher',
        finetune=dict(warmstart=str(args.warmstart),
            warmstart_sha256={name:base.runtime.sha256(args.warmstart/name) for name in RESTORE_FILES},
            critic_warmup_vector_steps=args.critic_warmup_steps, actor_lr_scale=args.actor_lr_scale,
            fixed_alpha=args.fixed_alpha, stop_preservation_coefficient=args.stop_preservation_coef,
            stop_reference_batch_size=args.stop_reference_batch_size,
            stop_reference_rule='All10 command frames exactly zero; independent replay reference batch; normalized mean-action MSE; training only',
            reward_scale_statistics='Restore mean/variance/count/max; reset per-world running discounted accumulator; continue stock online updates',
            deployed_actor_count=1))
    base.environment_config = mixed.environment_config
    base.environment = mixed.environment
    base.train(args, agent_factory=factory, config_overrides=metadata,
        extra_sources=[Path(__file__), Path(mixed.__file__)],
        on_agent_done=lambda agent: agent.finetune_controller.finish())


if __name__ == '__main__':
    main()
