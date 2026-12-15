"""Single flat-task reward and observation contract (69 Actor / 75 Critic)."""

import math

from . import critic
from . import kernels as mdp
from .kernels import *


def RewardTermCfg(func, weight, params=None):
    return {"func": func, "weight": weight, "params": params or {}}


REWARDS = {
    "track_lin_vel_xy_exp": RewardTermCfg(
        func=mdp.reward,
        weight=2.0,
        params={"kind": "track_lin_vel_xy_exp", "std": math.sqrt(0.25)},
    ),
    "track_lin_vel_xy_exp_2": RewardTermCfg(
        func=mdp.reward,
        weight=0.5,
        params={"kind": "track_lin_vel_xy_exp", "std": math.sqrt(0.0625)},
    ),
    "track_lin_vel_xy_exp_3": RewardTermCfg(
        func=mdp.reward,
        weight=0.5,
        params={"kind": "track_lin_vel_xy_exp", "std": math.sqrt(0.03125)},
    ),
    "track_ang_vel_z_exp": RewardTermCfg(
        func=mdp.reward, weight=1.8, params={"kind": "track_ang_vel_z_exp", "std": 0.3}
    ),
    "track_ang_vel_z_exp_tight": RewardTermCfg(
        func=mdp.reward, weight=0.8, params={"kind": "track_ang_vel_z_exp", "std": 0.12}
    ),
    "lin_vel_z_l2": RewardTermCfg(
        func=mdp.reward, weight=-3.0, params={"kind": "lin_vel_z_l2"}
    ),
    "flat_ground_airborne": RewardTermCfg(
        func=mdp.reward, weight=-2.0, params={"kind": "flat_ground_airborne"}
    ),
    "ang_vel_xy_l2": RewardTermCfg(
        func=mdp.reward, weight=-0.5, params={"kind": "ang_vel_xy_l2"}
    ),
    "flat_orientation_l2": RewardTermCfg(
        func=mdp.reward, weight=-8.0, params={"kind": "flat_orientation_l2"}
    ),
    "base_height_l2": RewardTermCfg(
        func=mdp.reward,
        weight=-12.0,
        params={"kind": "base_height_l2", "target_height": NOMINAL_BASE_HEIGHT},
    ),
    "joint_deviation_shoulder": RewardTermCfg(
        func=mdp.reward, weight=-0.6, params={"kind": "joint_deviation_shoulder"}
    ),
    "joint_mirror": RewardTermCfg(
        func=mdp.reward, weight=-1.0, params={"kind": "joint_mirror"}
    ),
    "moving_caster_contact": RewardTermCfg(
        func=moving_flat_caster_contact, weight=-6.0, params={"always_flat": True}
    ),
    "moving_flat_posture": RewardTermCfg(
        func=moving_flat_standing_posture, weight=-2.5, params={"always_flat": True}
    ),
    "zero_command_position_drift": RewardTermCfg(
        func=mdp.reward, weight=2.0, params={"kind": "zero_command_position_drift"}
    ),
    "zero_command_heading_drift": RewardTermCfg(
        func=mdp.reward, weight=1.5, params={"kind": "zero_command_heading_drift"}
    ),
    "zero_command_wheel_action": RewardTermCfg(
        func=mdp.reward, weight=-0.05, params={"kind": "zero_command_wheel_action"}
    ),
    "zero_command_stillness": RewardTermCfg(
        func=zero_command_stillness_exp,
        weight=2.5,
        params={"default_sh": DEFAULT_SHOULDER_Q, "track_shoulder": True},
    ),
    "zero_command_oscillation": RewardTermCfg(
        func=zero_command_oscillation_l2, weight=-3.0
    ),
    "shoulder_limit_penalty": RewardTermCfg(func=shoulder_limit_penalty, weight=-4.0),
    "excessive_tilt": RewardTermCfg(
        func=excessive_tilt_penalty, weight=-4.0, params={"soft_rad": 0.5, "scale": 0.1}
    ),
    "base_contact": RewardTermCfg(
        func=mdp.reward, weight=-4.0, params={"kind": "base_contact_penalty"}
    ),
    "undesired_contacts": RewardTermCfg(
        func=mdp.reward, weight=-1.0, params={"kind": "undesired_contacts"}
    ),
    "action_rate_l2": RewardTermCfg(
        func=mdp.reward, weight=-0.05, params={"kind": "action_rate_l2"}
    ),
    "dof_torques_l2": RewardTermCfg(
        func=mdp.reward, weight=-2e-05, params={"kind": "joint_torques_l2"}
    ),
    "dof_acc_l2": RewardTermCfg(
        func=mdp.reward, weight=-2.5e-07, params={"kind": "joint_acc_l2"}
    ),
    "termination": RewardTermCfg(
        func=mdp.reward, weight=-200.0, params={"kind": "termination"}
    ),
}
REWARDS["shoulder_limit_penalty"]["weight"] = -4.5
ACTOR_TERMS = (
    ("base_ang_vel", 3, 0.25, 0.20),
    ("projected_gravity", 3, 1.0, 0.05),
    ("velocity_commands", 3, (2.0, 2.0, 0.25), 0.0),
    ("joint_pos", 4, 1.0, 0.01),
    ("joint_vel", 4, 0.05, 1.5),
    ("actions", 4, 1.0, 0.0),
    ("wheel_position_error", 1, 5.0, 0.005),
    ("heading_error", 1, 2.0, 0.003),
)
CRITIC_DIM = critic.CRITIC_DIM
ACTOR_DIM = 69
DT = 0.005
DECIMATION = 4
EPISODE_SECONDS = 18.0
