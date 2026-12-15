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
from flamingo_common import kernels
from flamingo_common.control import update_command_ramp
from flamingo_common.spec import ACTOR_TERMS, REWARDS
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg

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


def make_cfg(num_envs=256, domain_randomization=True):
    cfg = FlamingoFlatEnvCfg(
        num_envs=num_envs, play=not domain_randomization, with_nose_pins=False
    )
    _apply_chn4_sysid_common(cfg, play=not domain_randomization, is_stairs=False)
    cfg.events["randomize_motors"].func = randomize_benchmark_motors
    cfg.commands["base_velocity"] = BenchmarkCommandCfg(
        lin_vel_x=(-0.55, 0.60),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(-1.2, 1.2),
        rel_standing_envs=0.30,
        rel_straight_envs=0.35,
        low_speed_prob=0.28,
        ramp_rate=1.0,
        initial_phase_time=0.8,
        resampling_time_range=(3.0, 5.0),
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
    critic = {
        "base_lin_vel": ObservationTermCfg(
            func=kernels.observation,
            params={"kind": "base_lin_vel", "critic": True},
            scale=2.0,
            clip=(-100, 100),
        )
    }
    for name, width, scale, noise in ACTOR_TERMS:
        critic[name] = ObservationTermCfg(
            func=kernels.observation,
            params={"kind": name, "critic": True},
            scale=scale,
            clip=(-100, 100),
        )
    critic["heading_drift_error"] = ObservationTermCfg(
        func=kernels.observation,
        params={"kind": "heading_drift_error", "critic": True},
        scale=2.0,
        clip=(-3.2, 3.2),
    )
    cfg.observations["critic"] = ObservationGroupCfg(
        terms=critic,
        concatenate_terms=True,
        enable_corruption=False,
        history_length=None,
    )
    return cfg
