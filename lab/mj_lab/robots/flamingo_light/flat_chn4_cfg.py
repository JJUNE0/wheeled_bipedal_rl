"""Common-spec CHN4 flat task for the three-backend SAC++ benchmark."""

import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = next(
    p
    for p in Path(__file__).resolve().parents
    if (p / "assets").is_dir() and (p / "lab").is_dir()
)
sys.path.insert(0, str(ROOT / "lab/common"))
import torch
from flamingo_common.control import update_command_ramp
from flamingo_common.spec import REWARDS
from mjlab.managers import RewardTermCfg

from .stairs.stair_cfg import (
    FlamingoFlatEnvCfg,
    FlatBrakeVelocityCommand,
    FlatBrakeVelocityCommandCfg,
    randomize_motors_v73,
)
from .stairs.v73_chn4_stairs_cfg import _apply_chn4_sysid_common


class BenchmarkCommand(FlatBrakeVelocityCommand):
    _update_command = update_command_ramp

    def reset(self, env_ids):
        result = super().reset(env_ids)
        if not self.cfg.sensor_bias:
            self.gyro_bias[env_ids] = 0.0
            self.radius_scale[env_ids] = 1.0
        return result


def randomize_benchmark_motors(env, env_ids, **kwargs):
    randomize_motors_v73(env, env_ids, **kwargs)
    delay = torch.randint(
        kwargs.get("min_lag", 0),
        kwargs.get("max_lag", 3) + 1,
        (len(env_ids),),
        device=env.device,
    )
    for motor in env.scene["robot"].actuators:
        motor.set_lags(delay, env_ids)


@dataclass(kw_only=True)
class BenchmarkCommandCfg(FlatBrakeVelocityCommandCfg):
    def build(self, env):
        return BenchmarkCommand(self, env)


def zero_command_locked_position_drift(env) -> torch.Tensor:
    """Position-hold reward whose anchor latches on first stop and never resets on |v|>0.10 jolts."""
    from .common import mdp

    v, d = mdp.velocity(env), mdp.data(env)
    mdp.update_hold(env)
    if not hasattr(v, "_locked_pos_anchor"):
        v._locked_pos_anchor = d.root_link_pos_w[:, :2].clone()
        v._locked_pos_set = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    near_zero = (
        v.command.abs() <= v.command.new_tensor([0.02, 0.02, 0.03])
    ).all(dim=1)
    fresh = env.episode_length_buf <= 1
    v._locked_pos_set &= near_zero & ~fresh
    linear, angular = v.cfg.wheel_error_velocity_thresholds or (0.10, 0.15)
    settled = (
        near_zero
        & (d.root_link_lin_vel_b[:, :2].norm(dim=1) < linear)
        & (d.root_link_ang_vel_b[:, 2].abs() < angular)
    )
    just_locked = settled & ~v._locked_pos_set
    if just_locked.any():
        v._locked_pos_anchor[just_locked] = d.root_link_pos_w[just_locked, :2]
        v._locked_pos_set[just_locked] = True
    dist = (d.root_link_pos_w[:, :2] - v._locked_pos_anchor).norm(dim=1)
    return torch.exp(-8.0 * dist) * v._locked_pos_set.float()


def make_cfg(
    num_envs=256,
    domain_randomization=True,
    *,
    delay_min_lag=0,
    delay_max_lag=3,
    zero_command_oscillation_weight=None,
    zero_command_position_drift_weight=None,
    action_rate_l2_weight=None,
    termination_weight=None,
    resampling_min_s=3.0,
    resampling_max_s=5.0,
    com_range=0.02,
    lock_position_anchor=False,
):
    cfg = FlamingoFlatEnvCfg(
        num_envs=num_envs, play=not domain_randomization, with_nose_pins=False
    )
    _apply_chn4_sysid_common(
        cfg,
        play=not domain_randomization,
        is_stairs=False,
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
    )
    cfg.events["randomize_motors"].func = randomize_benchmark_motors
    if domain_randomization and com_range != 0.02:
        cfg.events["add_base_com"].params["ranges"] = (-float(com_range), float(com_range))
    cfg.commands["base_velocity"] = BenchmarkCommandCfg(
        lin_vel_x=(-0.55, 0.60),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(-1.2, 1.2),
        rel_standing_envs=0.30,
        rel_straight_envs=0.35,
        low_speed_prob=0.28,
        ramp_rate=1.0,
        initial_phase_time=0.8,
        resampling_time_range=(float(resampling_min_s), float(resampling_max_s)),
        sensor_bias=domain_randomization,
    )
    cfg.events["reset_base"].params["velocity_range"] = {
        axis: (-0.2, 0.2) if domain_randomization else (0.0, 0.0)
        for axis in ("x", "y", "z", "roll", "pitch", "yaw")
    }
    if not domain_randomization:
        cfg.events["reset_base"].params["pose_range"] = {}
        cfg.events["reset_joints"].params["shoulder_offset_range"] = (0.0, 0.0)
    if "push_robot" in cfg.events:
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (-0.35, 0.35),
            "y": (-0.35, 0.35),
        }
    cfg.rewards = {
        n: RewardTermCfg(func=t["func"], weight=t["weight"], params=t["params"])
        for n, t in REWARDS.items()
    }
    if lock_position_anchor:
        w = (
            float(zero_command_position_drift_weight)
            if zero_command_position_drift_weight is not None
            else float(cfg.rewards["zero_command_position_drift"].weight)
        )
        cfg.rewards["zero_command_position_drift"] = RewardTermCfg(
            func=zero_command_locked_position_drift, weight=w, params={}
        )
    elif zero_command_position_drift_weight is not None:
        cfg.rewards["zero_command_position_drift"].weight = float(
            zero_command_position_drift_weight
        )
    if zero_command_oscillation_weight is not None:
        cfg.rewards["zero_command_oscillation"].weight = float(
            zero_command_oscillation_weight
        )
    if action_rate_l2_weight is not None:
        cfg.rewards["action_rate_l2"].weight = float(action_rate_l2_weight)
    if termination_weight is not None:
        cfg.rewards["termination"].weight = float(termination_weight)
    # Keep FlamingoFlatEnvCfg's original 75-dimensional Critic unchanged.
    return cfg
