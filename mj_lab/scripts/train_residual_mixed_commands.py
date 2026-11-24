"""TRAINING_SIM: one residual actor, 70% stop / 30% base-range motion targets.

Opt-in entrypoint; reuses the standard FA trainer without changing its defaults.
The probability applies at each command resampling, not to replay occupancy.
"""
import math
import os
from pathlib import Path
import pickle
import shutil

os.environ.setdefault('WANDB_BASE_URL', 'https://api.forge.coreweave.com')

import torch

from mj_lab.scripts import train_residual_torque as base

_base_config = base.environment_config
_base_environment = base.environment


def environment_config(args, count=None, seed=None, duration=None):
    cfg = _base_config(args, count, seed, duration)
    path, _ = base.runtime.read_checkpoint(args.teacher)
    with (path / 'env.pkl').open('rb') as stream:
        saved = pickle.load(stream).commands['base_velocity']
    command = cfg.commands['base_velocity']
    command.lin_vel_x = saved.lin_vel_x
    command.lin_vel_y = saved.lin_vel_y
    command.ang_vel_z = saved.ang_vel_z
    command.rel_standing_envs = 1. - args.moving_fraction
    command.rel_straight_envs = 0.
    command.resampling_time_range = tuple(saved.resampling_time_range)
    command.initial_phase_time = args.initial_stop_seconds
    command.ramp_rate = saved.ramp_rate
    manifest = cfg.residual_manifest

    def mixed_manifest():
        value = manifest()
        value.update(
            residual_command_training='single actor trained on stop and motion',
            velocity_command_ranges=[list(saved.lin_vel_x), list(saved.lin_vel_y),
                                     list(saved.ang_vel_z)],
            velocity_command_moving_probability=args.moving_fraction,
            velocity_command_stopping_probability=1. - args.moving_fraction,
            velocity_command_resampling_s=list(command.resampling_time_range),
            initial_stop_seconds=args.initial_stop_seconds,
            velocity_command_sampling='Independent Bernoulli at each resampling; '
                                     'uniform base-policy bounds when moving; '
                                     'actual time/replay proportions may differ',
            residual_training_gate='Residual active for both stop and motion; '
                                   'fixed-position reward only at zero command',
            mixed_command_source_sha256={str(Path(__file__).resolve()):
                                         base.runtime.sha256(__file__)})
        return value

    cfg.residual_manifest = mixed_manifest
    return cfg


def environment(args, count=None, seed=None, duration=None):
    env = _base_environment(args, count, seed, duration)
    snapshot = args.output / 'source'
    if snapshot.is_dir():
        shutil.copyfile(__file__, snapshot / Path(__file__).name)
    original_step = env.step

    def step(action):
        # Capture the command for the transition being advanced, before the
        # command manager can resample the next transition's target.
        command = env.raw.command_manager.get_command('base_velocity').clone()
        moving = command.ne(0).any(1)
        reward, failed, timeout, info = original_step(action)
        velocity = torch.cat((env.robot.data.root_link_lin_vel_b[:, :2],
                              env.robot.data.root_link_ang_vel_b[:, 2:3]), 1)
        info.update(command_moving_fraction=moving.float(),
                    command_vx_m_s=command[:, 0], command_yaw_rad_s=command[:, 2],
                    command_velocity_xy_error_sq=(velocity[:, :2] - command[:, :2]).square().sum(1),
                    command_yaw_error_sq=(velocity[:, 2] - command[:, 2]).square(),
                    command_stop_position_error_m=info['fixed_position_error_m'] * ~moving)
        return reward, failed, timeout, info

    env.step = step
    return env


def parser():
    p = base.parser()
    p.description = __doc__
    p.add_argument('--moving-fraction', type=float, default=.3)
    p.add_argument('--initial-stop-seconds', type=float, default=1.)
    return p


def main():
    p = parser()
    args = p.parse_args()
    base.validate_args(p, args)
    if not math.isfinite(args.moving_fraction) or not 0 <= args.moving_fraction <= 1:
        p.error('moving-fraction must lie in [0,1]')
    if not math.isfinite(args.initial_stop_seconds) or not 0 <= args.initial_stop_seconds < args.episode_seconds:
        p.error('Initial stop must fit within episode')
    # Process-local configuration injection: standard training/evaluation use
    # the same opt-in command distribution; no other runner is modified.
    base.environment_config = environment_config
    base.environment = environment
    base.train(args)


if __name__ == '__main__':
    main()
