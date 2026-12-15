"""TRAINING_SIM: selected mixed residual at500Hz, with opt-in return ablations.

New opt-in runner; ongoing250Hz sources are not modified. One actor, with19
internal2ms frames subsampled to10 inputs at4ms intervals (36ms span).
"""
import json
import math
from pathlib import Path

import torch
from mj_lab.scripts import train_residual_mixed_finetune as ft
from mj_lab.scripts import train_residual_mixed_commands as mixed
from mj_lab.scripts import train_residual_torque as base
from mj_lab.robots.tita.residual.flat_env_residual_torque_lpf_500hz import TitaFlatResidualTorqueLpf500HzEnv

HISTORY_MODE = 'stride2_from_19_at_500hz'


def sampled_history(frames):
    if frames.shape[1] != 19:
        raise ValueError('Matched500 history requires19 raw frames')
    return frames[:, ::2].flatten(1).clone()


class Matched500Env(TitaFlatResidualTorqueLpf500HzEnv):
    stack = 19

    def observation(self):
        self.refresh_teacher()
        self.actor_stack[:, -1] = self.frames()[0]
        return sampled_history(self.actor_stack)

    def packed_observation(self):
        actor = self.observation()
        critic = torch.cat((actor, self.privileged(), sampled_history(self.motion_stack)), 1)
        return torch.cat((actor, critic), 1).detach().clone()

    def step(self, action):
        command = self.raw.command_manager.get_command('base_velocity').clone()
        moving = command.ne(0).any(1)
        reward, failed, timeout, info = super().step(action)
        velocity = torch.cat((self.robot.data.root_link_lin_vel_b[:, :2],
                              self.robot.data.root_link_ang_vel_b[:, 2:3]), 1)
        info.update(command_moving_fraction=moving.float(), command_vx_m_s=command[:, 0],
            command_yaw_rad_s=command[:, 2],
            command_velocity_xy_error_sq=(velocity[:, :2]-command[:, :2]).square().sum(1),
            command_yaw_error_sq=(velocity[:, 2]-command[:, 2]).square(),
            command_stop_position_error_m=info['fixed_position_error_m']*~moving)
        return reward, failed, timeout, info


def environment_config(args, count=None, seed=None, duration=None):
    cfg = mixed.environment_config(args, count, seed, duration)
    original = cfg.residual_manifest
    def manifest():
        value = original()
        value.update(history_sample_period_s=.004, history_first_to_last_s=.036,
            history_assembly=HISTORY_MODE, internal_history_frames=19, history_control_stride=2,
            actor_control_period_s=.002,
            rate_comparison=dict(source_actor_hz=250, actor_hz=500,
                source_vector_steps=50000, matched_vector_steps=100000,
                source_gamma=.99, gamma=args.gamma, source_n_step=3, n_step=args.n_step,
                discount_e_fold_s=-.002/math.log(args.gamma),
                n_step_span_s=.002*args.n_step,
                equivalent_gamma_at50hz=args.gamma**10,
                source_updates_per_step=2., updates_per_step=args.updates_per_step,
                update_budget_matched=False,source_update_target=100000,
                update_target=args.steps*args.updates_per_step,
                source_warmup_steps=1000, warmup_steps=args.critic_warmup_steps,
                source_history_span_s=.036, history_span_s=.036,
                replay_transitions=args.buffer_size,
                replay_physical_coverage_s=args.buffer_size/args.num_envs*.002,
                source_replay_physical_coverage_s=args.buffer_size/args.num_envs*.004,
                limits=['Default gamma.99/n-step3/updates2 reproduce the original500Hz experiment; explicit gamma/n-step overrides change only learner return settings.',
                    'Replay capacity stays1M transitions, so temporal coverage halves.',
                    'FA alpha floor/fixed alpha and target entropy retain their normalized-action conventions; entropy bonus per physical second is not rescaled.',
                    'Saved delta-action reward coefficient is unchanged; it is not a dt-normalized derivative penalty.',
                    'Shared sensor samples refresh at500Hz; selected history frames remain4ms apart.']))
        return value
    cfg.residual_manifest = manifest
    return cfg


def environment(args, count=None, seed=None, duration=None):
    return Matched500Env(environment_config(args, count, seed, duration))


def factory(env, reference, args):
    reference = dict(reference, n_step=args.n_step)
    agent = base.fresh_agent(env, reference, args)
    ft.FineTuneController(agent, env, args)
    return agent


def parser():
    p = ft.parser();p.description = __doc__
    p.set_defaults(residual_hz=500, gamma=.99, updates_per_step=2.,
        critic_warmup_steps=2000, steps=100000, checkpoint_interval=4000)
    p.add_argument('--selected250-run', type=Path)
    p.add_argument('--selected250-checkpoint', type=Path)
    p.add_argument('--n-step', type=int, default=3,
        help='Replay return length; default3 reproduces the original500Hz experiment')
    return p


def validate(p, args):
    base.validate_args(p, args)
    if args.residual_hz != 500:
        p.error('This runner requires500Hz residual control')
    if args.n_step < 1:
        p.error('n-step must be positive')
    if args.updates_per_step != 2.:
        p.error('This500Hz experiment retains two critic updates per vector step')
    if not 0 <= args.moving_fraction <= 1 or not 0 <= args.initial_stop_seconds < args.episode_seconds:
        p.error('Invalid mixed commands')
    if args.critic_warmup_steps < 0 or args.stop_reference_batch_size <= 0:
        p.error('Invalid warmup/reference batch')
    if not math.isfinite(args.actor_lr_scale) or args.actor_lr_scale <= 0:
        p.error('Invalid actor LR scale')
    if not math.isfinite(args.stop_preservation_coef) or args.stop_preservation_coef < 0:
        p.error('Invalid preservation coefficient')
    if args.fixed_alpha is not None and (not math.isfinite(args.fixed_alpha) or args.fixed_alpha <= 0 or args.fixed_alpha < args.alpha_min):
        p.error('Invalid fixed alpha')
    args.warmstart = args.warmstart.resolve()
    for name in ft.RESTORE_FILES+('residual.json',):
        if not (args.warmstart/name).is_file():p.error('Missing source '+name)
    saved = json.loads((args.warmstart/'residual.json').read_text())
    current = environment_config(args).residual_manifest()
    for key in ['actor_obs_dim','critic_obs_dim','action_dim','teacher_hz','physics_hz',
                'history_length','history_sample_period_s','history_first_to_last_s',
                'torque_residual_limit_nm','actual_reward_definition_sha256','residual_torque_filter']:
        if saved.get(key) != current.get(key):p.error('Source contract mismatch: '+key)
    if saved['actor_hz'] != 250 or saved.get('actor_sensor_mode') != 'teacher_shared':
        p.error('Warm-start source must be shared-sensor250Hz')
    reference = json.loads(args.reference_config.read_text())['flash_sac_agent']
    for key in ['normalize_reward','normalized_G_max','actor_num_blocks','actor_hidden_dim',
                'critic_num_blocks','critic_hidden_dim','critic_num_bins','critic_min_v','critic_max_v']:
        if saved['flash_sac_agent'][key] != reference[key]:p.error('Source network mismatch: '+key)
    if saved['flash_sac_agent']['gamma'] != .99 or saved['flash_sac_agent']['n_step'] != 3:
        p.error('Expected source gamma.99 / n-step3')


def main():
    p=parser();args=p.parse_args();validate(p,args)
    metadata=dict(initialization='Matched500 experiment from original stop10k actor/critic/target/temperature/reward statistics; fresh optimizer/replay/counters',
        finetune=dict(warmstart=str(args.warmstart), warmstart_sha256={n:base.runtime.sha256(args.warmstart/n) for n in ft.RESTORE_FILES},
            critic_warmup_vector_steps=args.critic_warmup_steps, actor_lr_scale=args.actor_lr_scale,
            fixed_alpha=args.fixed_alpha, stop_preservation_coefficient=args.stop_preservation_coef,
            stop_reference_batch_size=args.stop_reference_batch_size, deployed_actor_count=1,
            selected250_run=str(args.selected250_run) if args.selected250_run else None,
            selected250_checkpoint=str(args.selected250_checkpoint) if args.selected250_checkpoint else None,
            selected250_checkpoint_sha256=base.runtime.sha256(args.selected250_checkpoint) if args.selected250_checkpoint else None,
            initialization_note='Uses original stop10k for comparable initialization, not the selected250 learned weights.'))
    base.environment_config=environment_config;base.environment=environment
    base.train(args,agent_factory=factory,config_overrides=metadata,
        extra_sources=[Path(__file__),Path(ft.__file__),Path(mixed.__file__)],
        on_agent_done=lambda agent:agent.finetune_controller.finish())


if __name__=='__main__':main()
