"""TRAINING_SIM: Real-hardware-matched Flamingo Light (f4-light / UVSX) v7_real tasks.

Built directly from real-robot telemetry (ws_jy / run_20261203_160926) so the
trained policy deploys with ZERO overrides to f4-light-core 0.1.9-1 safety limits:
- Exact shoulder target clamp [-0.77, +0.07] rad baked into the action term.
- Default posture q_sh = -0.58 rad (base_z = 0.260 m), matching FLAT_DRIVE handover.
- Shoulder soft-limit + approach-velocity barrier + hard termination at -0.770 rad
  (prevents f4-light-core position/velocity E-stop).
- No wheel_position_error or heading_error in observations (63-dim = 3x21 blind Actor,
  pure robot.get_obs() deployment with zero MCU sniffer dependency and zero pitch rocking).
- Real pipeline actuator delay DR 15..30 ms (3..6 substeps) + wheel kd=0.75 with wide DR
  (0.45..1.35) + calm standstill reward to eliminate the 7-9 Hz wheel-pitch oscillation.
"""

from __future__ import annotations

import math

import torch
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg

from ...common import mdp
from ...common.robot_cfg import (
    ACTUATED_JOINTS,
    NOMINAL_BASE_HEIGHT,
    SHOULDER_JOINTS,
    WHEEL_JOINTS,
    default_joint_pos_dict,
    make_spec_fn,
)
from ..flat_env_cfg import FlamingoLightFlatEnvCfg
from . import stairs_mdp
from .stairs_env_cfg import FlamingoLightStairsBlindEnvCfg
from .stairs_flat_mix_cfg import STAIR_CRITIC_TERMS, STAIR_SENSORS

REAL_DEFAULT_SHOULDER_Q = -0.58
REAL_NOMINAL_BASE_HEIGHT = 0.260
REAL_SHOULDER_TARGET_LIMITS = (-0.77, 0.07)
REAL_SHOULDER_ACTION_SCALE = 0.65
REAL_SHOULDER_KP = 80.0
REAL_SHOULDER_KD = 1.8
REAL_SHOULDER_EFFORT = 30.0
REAL_WHEEL_KD = 0.75
REAL_WHEEL_EFFORT = 17.0
REAL_DELAY_MIN_LAG = 3  # 15 ms (3 x 5 ms)
REAL_DELAY_MAX_LAG = 6  # 30 ms (6 x 5 ms)

# v7.1: 69-dim drop-in compatible with ws_jy/policy_v6.py (wheel_position_error + heading_error restored),
# 0..30 ms actuator delay DR, kp=90 / kd=2.0 / wheel_kd=1.0, and relaxed shoulder/tilt barriers for
# brisk two-foot stair climbing while strictly respecting f4-light-core [-0.77, +0.07] E-stop limits.
V71_DEFAULT_SHOULDER_Q = -0.62
V71_NOMINAL_BASE_HEIGHT = NOMINAL_BASE_HEIGHT  # 0.269 m
V71_SHOULDER_ACTION_SCALE = 0.70
V71_SHOULDER_KP = 90.0
V71_SHOULDER_KD = 2.0
V71_WHEEL_KD = 1.0
V71_DELAY_MIN_LAG = 0  # 0 ms
V71_DELAY_MAX_LAG = 6  # 30 ms (6 x 5 ms)


def real_hw_robot_cfg(
    shoulder_kp: float = REAL_SHOULDER_KP,
    shoulder_kd: float = REAL_SHOULDER_KD,
    shoulder_effort: float = REAL_SHOULDER_EFFORT,
    wheel_kd: float = REAL_WHEEL_KD,
    wheel_effort: float = REAL_WHEEL_EFFORT,
    default_shoulder_q: float = REAL_DEFAULT_SHOULDER_Q,
    nominal_base_height: float = REAL_NOMINAL_BASE_HEIGHT,
    delay_min_lag: int = REAL_DELAY_MIN_LAG,
    delay_max_lag: int = REAL_DELAY_MAX_LAG,
) -> EntityCfg:
    common = dict(
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
        delay_hold_prob=1.0,
        armature=0.01,
        frictionloss=0.0,
        viscous_damping=0.0,
    )
    return EntityCfg(
        spec_fn=make_spec_fn(shoulder_effort=shoulder_effort, wheel_effort=wheel_effort),
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, nominal_base_height + 0.006),
            joint_pos=default_joint_pos_dict(default_shoulder_q),
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            soft_joint_pos_limit_factor=0.9,
            actuators=(
                IdealPdActuatorCfg(
                    target_names_expr=(".*_shoulder_joint",),
                    stiffness=shoulder_kp,
                    damping=shoulder_kd,
                    effort_limit=shoulder_effort,
                    **common,
                ),
                IdealPdActuatorCfg(
                    target_names_expr=(".*_wheel_joint",),
                    stiffness=0.0,
                    damping=wheel_kd,
                    effort_limit=wheel_effort,
                    **common,
                ),
            ),
        ),
    )


def randomize_motors_real(
    env,
    env_ids,
    sh_kp_range=(0.85, 1.15),
    sh_kd_range=(0.80, 1.25),
    wh_kd_range=(0.45, 1.35),
    min_lag: int = REAL_DELAY_MIN_LAG,
    max_lag: int = REAL_DELAY_MAX_LAG,
):
    """Per-episode real-hardware motor gain and 15..30 ms communication delay DR."""
    for idx, motor in enumerate(env.scene["robot"].actuators):
        shape = motor.stiffness[env_ids].shape
        sample = lambda bounds: torch.empty(shape, device=env.device).uniform_(*map(math.log, bounds)).exp_()
        if idx == 0:
            kp, kd = sample(sh_kp_range), sample(sh_kd_range)
        else:
            kp, kd = torch.ones(shape, device=env.device), sample(wh_kd_range)
        motor.set_gains(env_ids, motor.default_stiffness[env_ids] * kp, motor.default_damping[env_ids] * kd)
        lags = torch.randint(min_lag, max_lag + 1, (len(env_ids),), device=env.device)
        motor.set_lags(lags, env_ids)


def shoulder_limit_penalty(
    env,
    soft_lo: float = -0.71,
    soft_hi: float = 0.04,
    near_lo_start: float = -0.68,
    lo_margin: float = 0.05,
) -> torch.Tensor:
    """Penalize pressing into or slamming toward f4-light-core's [-0.77, +0.07] E-stop limits."""
    d = mdp.data(env)
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    q = d.joint_pos[:, sh_ids]
    qd = d.joint_vel[:, sh_ids]
    lo_pen = ((soft_lo - q).clamp(min=0.0) / lo_margin).square()
    hi_pen = ((q - soft_hi).clamp(min=0.0) / 0.03).square()
    # Brake extending velocity before reaching the -0.77 hard stop.
    near_span = max(0.02, near_lo_start - (-0.77))
    near_lo = ((near_lo_start - q).clamp(min=0.0) / near_span).clamp(0.0, 1.5)
    fast_ext = ((-qd).clamp(min=0.0) / 5.0).square()
    return (lo_pen + hi_pen + 0.5 * near_lo * fast_ext).sum(dim=1)


def shoulder_pos_limit_termination(env, min_rad: float = -0.770, max_rad: float = 0.070) -> torch.Tensor:
    """Match f4-light-core hardware position E-stop [-0.770, +0.070] rad."""
    d = mdp.data(env)
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    q = d.joint_pos[:, sh_ids]
    return ((q < min_rad) | (q > max_rad)).any(dim=1)


def zero_command_stillness_exp(env, default_sh: float = REAL_DEFAULT_SHOULDER_Q) -> torch.Tensor:
    """Reward calm, rock-steady standing at q_sh=-0.58 with zero pitch rocking when cmd==0."""
    d, v, up = mdp.data(env), mdp.velocity(env), mdp.upright(env)
    near_zero = (v.command.abs() <= v.command.new_tensor([0.02, 0.02, 0.03])).all(dim=1)
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    wh_ids = [joint_names.index(n) for n in WHEEL_JOINTS]
    v_xy_sq = d.root_link_lin_vel_b[:, :2].square().sum(dim=1)
    wz_sq = d.root_link_ang_vel_b[:, 2].square()
    wy_sq = d.root_link_ang_vel_b[:, 1].square()
    wh_sq = d.joint_vel[:, wh_ids].square().mean(dim=1)
    sh_sq = (d.joint_pos[:, sh_ids] - default_sh).square().sum(dim=1)
    score = torch.exp(-(4.0 * v_xy_sq + 2.0 * wz_sq + 1.5 * wy_sq + 0.08 * wh_sq + 6.0 * sh_sq))
    return torch.where(near_zero, score * up, torch.zeros_like(score))


def zero_command_oscillation_l2(env) -> torch.Tensor:
    """Penalize pitch-wheel chatter and action jitter specifically during standstill."""
    d, v, up = mdp.data(env), mdp.velocity(env), mdp.upright(env)
    near_zero = (v.command.abs() <= v.command.new_tensor([0.02, 0.02, 0.03])).all(dim=1)
    joint_names = env.scene["robot"].joint_names
    wh_ids = [joint_names.index(n) for n in WHEEL_JOINTS]
    wy_sq = d.root_link_ang_vel_b[:, 1].square()
    wh_sq = d.joint_vel[:, wh_ids].square().mean(dim=1)
    act_rate = (env.action_manager.action - env.action_manager.prev_action).square().sum(dim=1)
    pen = (0.5 * wy_sq + 0.04 * wh_sq + 0.5 * act_rate) * up
    return torch.where(near_zero, pen, torch.zeros_like(pen))


def flat_approach_shoulder_posture(env, default_sh: float = REAL_DEFAULT_SHOULDER_Q) -> torch.Tensor:
    """Keep natural -0.58 standing posture on flat pads/approaches without restricting stair crouch/push."""
    d, up = mdp.data(env), mdp.upright(env)
    step_rise = stairs_mdp._step_ahead_height(env, max_ahead_idx=15)
    on_flat = step_rise < 0.01
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    dev = (d.joint_pos[:, sh_ids] - default_sh).abs().sum(dim=1)
    return torch.where(on_flat, dev * up, torch.zeros_like(dev))


def excessive_tilt_penalty(env, soft_rad: float = 0.44, scale: float = 1.0) -> torch.Tensor:
    """Penalize excessive body tilt so the policy stays safely below real runner's 34.4 deg (0.60 rad) trip."""
    g_z = (-mdp.data(env).projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
    tilt = torch.acos(g_z)
    excess = (tilt - soft_rad).clamp(min=0.0) / scale
    return excess.square()


def _apply_real_hw_common(cfg) -> None:
    """Apply shared real-hardware action clamp, 63-dim obs, delay DR, and safety terms."""
    cfg.scene.entities["robot"] = real_hw_robot_cfg()

    # Exact f4-light-core shoulder target limits [-0.77, +0.07] rad baked into action processing.
    cfg.actions = {
        "joint_pos_0": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(ACTUATED_JOINTS[0],),
            scale=REAL_SHOULDER_ACTION_SCALE,
            clip={".*": REAL_SHOULDER_TARGET_LIMITS},
            use_default_offset=True,
        ),
        "joint_pos_1": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(ACTUATED_JOINTS[1],),
            scale=REAL_SHOULDER_ACTION_SCALE,
            clip={".*": REAL_SHOULDER_TARGET_LIMITS},
            use_default_offset=True,
        ),
        "joint_vel_2": JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=(ACTUATED_JOINTS[2],),
            scale=10.0,
            clip={".*": (-100.0, 100.0)},
            use_default_offset=True,
        ),
        "joint_vel_3": JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=(ACTUATED_JOINTS[3],),
            scale=10.0,
            clip={".*": (-100.0, 100.0)},
            use_default_offset=True,
        ),
    }

    # Remove wheel_position_error / heading_error so deployment uses pure robot.get_obs() (63-dim = 3x21).
    for drop_obs in ("wheel_position_error", "heading_error", "heading_drift_error"):
        cfg.observations["policy"].terms.pop(drop_obs, None)
        cfg.observations["critic"].terms.pop(drop_obs, None)

    # Real-hardware 15..30 ms delay DR + wide wheel kd DR.
    cfg.events["randomize_motors"] = EventTermCfg(func=randomize_motors_real, mode="reset")

    # Replace standstill wheel/heading drift terms with calm zero-command stillness.
    for drop_rew in ("zero_command_position_drift", "zero_command_heading_drift", "zero_command_wheel_action"):
        cfg.rewards.pop(drop_rew, None)

    cfg.rewards["zero_command_stillness"] = RewardTermCfg(
        func=zero_command_stillness_exp,
        weight=1.5,
        params={"default_sh": REAL_DEFAULT_SHOULDER_Q},
    )
    cfg.rewards["zero_command_oscillation"] = RewardTermCfg(
        func=zero_command_oscillation_l2,
        weight=-2.0,
    )
    cfg.rewards["shoulder_limit_penalty"] = RewardTermCfg(
        func=shoulder_limit_penalty,
        weight=-15.0,
        params={"soft_lo": -0.71, "soft_hi": 0.04},
    )
    cfg.rewards["excessive_tilt"] = RewardTermCfg(
        func=excessive_tilt_penalty,
        weight=-30.0,
        params={"soft_rad": 0.44},
    )

    cfg.terminations["shoulder_pos_limit"] = TerminationTermCfg(
        func=shoulder_pos_limit_termination,
        params={"min_rad": -0.770, "max_rad": 0.070},
    )
    cfg.terminations["bad_orientation"] = TerminationTermCfg(
        func=stairs_mdp.bad_orientation,
        params={"min_cos_tilt": 0.65},  # ~49.5 deg hard termination; excessive_tilt starts at 25 deg
    )


class FlamingoLightFlatRealEnvCfg(FlamingoLightFlatEnvCfg):
    """Real-hardware-matched flat driving (63-dim blind Actor, 68-dim Critic)."""

    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs=num_envs, play=play)
        stairs = FlamingoLightStairsRealEnvCfg(num_envs=num_envs, play=play)
        self.scene.sensors = tuple(self.scene.sensors) + tuple(
            sensor for sensor in stairs.scene.sensors if sensor.name in STAIR_SENSORS
        )
        for name in STAIR_CRITIC_TERMS:
            self.observations["critic"].terms[name] = stairs.observations["critic"].terms[name]

        _apply_real_hw_common(self)
        self.commands["base_velocity"].rel_standing_envs = 0.25
        self.commands["base_velocity"].ramp_rate = 1.0
        self.rewards["base_height_l2"].params["target_height"] = REAL_NOMINAL_BASE_HEIGHT
        self.rewards["ang_vel_xy_l2"].weight = -0.25
        self.rewards["action_rate_l2"].weight = -0.025
        self.rewards["joint_deviation_shoulder"].weight = -0.8
        self.rewards["termination"] = RewardTermCfg(
            func=mdp.reward, weight=-20.0, params={"kind": "termination"}
        )


class FlamingoLightStairsRealEnvCfg(FlamingoLightStairsBlindEnvCfg):
    """Real-hardware-matched blind stair climbing (63-dim blind Actor, 68-dim Critic)."""

    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs=num_envs, play=play)
        _apply_real_hw_common(self)
        self.commands["base_velocity"].rel_standing_envs = 0.0 if play else 0.10
        self.events["physics_material"].params["ranges"] = (0.55, 1.30)
        self.rewards["terrain_envelope_height"].params["target_height"] = REAL_NOMINAL_BASE_HEIGHT
        self.rewards["ang_vel_pitch_l2"].weight = -0.8
        self.rewards["action_rate_l2"].weight = -0.025
        self.rewards["flat_approach_posture"] = RewardTermCfg(
            func=flat_approach_shoulder_posture,
            weight=-0.5,
            params={"default_sh": REAL_DEFAULT_SHOULDER_Q},
        )


def make_stairs_real_mix_cfgs(
    num_envs: int,
    flat_fraction: float = 0.2,
    play: bool = False,
) -> dict:
    """Split num_envs into real-hardware-matched stairs (80%) and flat driving (20%)."""
    flat = round(num_envs * flat_fraction)
    if not 0 < flat < num_envs:
        raise ValueError(f"flat_fraction must leave >=1 env in each task, got flat={flat} / num_envs={num_envs}")
    return {
        "stairs": FlamingoLightStairsRealEnvCfg(num_envs=num_envs - flat, play=play),
        "flat": FlamingoLightFlatRealEnvCfg(num_envs=flat, play=play),
    }


def _apply_real_v71_common(cfg) -> None:
    """Apply v7.1 real-hardware settings: 69-dim obs, 0..30 ms delay DR, kp=90, brisk stair limits."""
    cfg.scene.entities["robot"] = real_hw_robot_cfg(
        shoulder_kp=V71_SHOULDER_KP,
        shoulder_kd=V71_SHOULDER_KD,
        shoulder_effort=REAL_SHOULDER_EFFORT,
        wheel_kd=V71_WHEEL_KD,
        wheel_effort=REAL_WHEEL_EFFORT,
        default_shoulder_q=V71_DEFAULT_SHOULDER_Q,
        nominal_base_height=V71_NOMINAL_BASE_HEIGHT,
        delay_min_lag=V71_DELAY_MIN_LAG,
        delay_max_lag=V71_DELAY_MAX_LAG,
    )

    # Exact f4-light-core shoulder target limits [-0.77, +0.07] with v6 default=-0.62 & scale=0.70
    # (100% drop-in compatible with ws_jy/policy_v6.py).
    cfg.actions = {
        "joint_pos_0": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(ACTUATED_JOINTS[0],),
            scale=V71_SHOULDER_ACTION_SCALE,
            clip={".*": REAL_SHOULDER_TARGET_LIMITS},
            use_default_offset=True,
        ),
        "joint_pos_1": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(ACTUATED_JOINTS[1],),
            scale=V71_SHOULDER_ACTION_SCALE,
            clip={".*": REAL_SHOULDER_TARGET_LIMITS},
            use_default_offset=True,
        ),
        "joint_vel_2": JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=(ACTUATED_JOINTS[2],),
            scale=10.0,
            clip={".*": (-100.0, 100.0)},
            use_default_offset=True,
        ),
        "joint_vel_3": JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=(ACTUATED_JOINTS[3],),
            scale=10.0,
            clip={".*": (-100.0, 100.0)},
            use_default_offset=True,
        ),
    }

    # Keep full 69-dim (3x23) Actor / 71-dim Critic including wheel_position_error & heading_error
    # so standstill holds position/yaw tightly AND remains drop-in compatible with ws_jy/policy_v6.py.
    cfg.events["randomize_motors"] = EventTermCfg(
        func=randomize_motors_real,
        mode="reset",
        params={
            "sh_kp_range": (0.85, 1.15),
            "sh_kd_range": (0.80, 1.25),
            "wh_kd_range": (0.60, 1.50),
            "min_lag": V71_DELAY_MIN_LAG,
            "max_lag": V71_DELAY_MAX_LAG,
        },
    )

    # Tight standstill anchor + anti-oscillation (only active when cmd==0 so climbing stays agile).
    cfg.rewards["zero_command_position_drift"] = RewardTermCfg(
        func=mdp.reward,
        weight=1.5,
        params={"kind": "zero_command_position_drift"},
    )
    cfg.rewards["zero_command_heading_drift"] = RewardTermCfg(
        func=mdp.reward,
        weight=1.2,
        params={"kind": "zero_command_heading_drift"},
    )
    cfg.rewards["zero_command_stillness"] = RewardTermCfg(
        func=zero_command_stillness_exp,
        weight=1.0,
        params={"default_sh": V71_DEFAULT_SHOULDER_Q},
    )
    cfg.rewards["zero_command_oscillation"] = RewardTermCfg(
        func=zero_command_oscillation_l2,
        weight=-2.0,
    )
    # Relaxed shoulder limit barrier: full extension speed allowed down to -0.72/-0.74,
    # smooth braking into [-0.74, -0.77], hard termination at -0.770 (f4-light-core E-stop).
    cfg.rewards["shoulder_limit_penalty"] = RewardTermCfg(
        func=shoulder_limit_penalty,
        weight=-6.0,
        params={"soft_lo": -0.74, "soft_hi": 0.04, "near_lo_start": -0.72, "lo_margin": 0.03},
    )
    # Free up to 28.6 deg (0.50 rad); reaches -4.0 at real runner's 34.4 deg (0.60 rad) trip.
    cfg.rewards["excessive_tilt"] = RewardTermCfg(
        func=excessive_tilt_penalty,
        weight=-4.0,
        params={"soft_rad": 0.50, "scale": 0.10},
    )

    cfg.terminations["shoulder_pos_limit"] = TerminationTermCfg(
        func=shoulder_pos_limit_termination,
        params={"min_rad": -0.770, "max_rad": 0.070},
    )
    cfg.terminations["bad_orientation"] = TerminationTermCfg(
        func=stairs_mdp.bad_orientation,
        params={"min_cos_tilt": 0.60},  # ~53.1 deg hard termination
    )


class FlamingoLightFlatRealV71EnvCfg(FlamingoLightFlatEnvCfg):
    """v7.1 real-hardware flat driving (69-dim blind Actor, 71-dim Critic)."""

    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs=num_envs, play=play)
        stairs = FlamingoLightStairsRealV71EnvCfg(num_envs=num_envs, play=play)
        self.scene.sensors = tuple(self.scene.sensors) + tuple(
            sensor for sensor in stairs.scene.sensors if sensor.name in STAIR_SENSORS
        )
        for name in STAIR_CRITIC_TERMS:
            self.observations["critic"].terms[name] = stairs.observations["critic"].terms[name]

        _apply_real_v71_common(self)
        self.commands["base_velocity"].rel_standing_envs = 0.25
        self.commands["base_velocity"].ramp_rate = 1.0
        self.events["reset_joints"].params["shoulder_offset_range"] = (-0.06, 0.08)
        self.rewards["base_height_l2"].params["target_height"] = V71_NOMINAL_BASE_HEIGHT
        self.rewards["ang_vel_xy_l2"].weight = -0.20
        self.rewards["action_rate_l2"].weight = -0.020
        self.rewards["joint_deviation_shoulder"].weight = -0.6
        self.rewards["termination"] = RewardTermCfg(
            func=mdp.reward, weight=-20.0, params={"kind": "termination"}
        )


class FlamingoLightStairsRealV71EnvCfg(FlamingoLightStairsBlindEnvCfg):
    """v7.1 real-hardware blind stair climbing (69-dim blind Actor, 71-dim Critic)."""

    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs=num_envs, play=play)
        _apply_real_v71_common(self)
        self.commands["base_velocity"].rel_standing_envs = 0.0 if play else 0.10
        self.events["physics_material"].params["ranges"] = (0.55, 1.30)
        self.events["reset_joints"].params["shoulder_offset_range"] = (-0.05, 0.06)
        self.rewards["terrain_envelope_height"].params["target_height"] = V71_NOMINAL_BASE_HEIGHT
        # Keep v6's agile pitch-rate & action-rate weights during stair climbing.
        self.rewards["ang_vel_pitch_l2"].weight = -0.6
        self.rewards["action_rate_l2"].weight = -0.015
        self.rewards["flat_approach_posture"] = RewardTermCfg(
            func=flat_approach_shoulder_posture,
            weight=-0.3,
            params={"default_sh": V71_DEFAULT_SHOULDER_Q},
        )


def make_stairs_real_v71_mix_cfgs(
    num_envs: int,
    flat_fraction: float = 0.2,
    play: bool = False,
) -> dict:
    """Split num_envs into v7.1 real-hardware stairs (80%) and flat driving (20%)."""
    flat = round(num_envs * flat_fraction)
    if not 0 < flat < num_envs:
        raise ValueError(f"flat_fraction must leave >=1 env in each task, got flat={flat} / num_envs={num_envs}")
    return {
        "stairs": FlamingoLightStairsRealV71EnvCfg(num_envs=num_envs - flat, play=play),
        "flat": FlamingoLightFlatRealV71EnvCfg(num_envs=flat, play=play),
    }


# v7.2: Two-foot bunny-hop jumping up to 22 cm under strict [-0.77, +0.07] clamp,
# kp=90 / kd=1.5 / wheel_kd=1.0, 0..30 ms delay DR, 69-dim obs compatible with ws_jy.
# Action re-centered at offset=-0.40, scale=0.48 (eliminates the 40% [-1.0, -0.21] clip deadzone:
# a=0 -> -0.40 crouch, a=-0.67 -> -0.72 flat stand outside deadzone, a<=-0.77 -> -0.77 full push,
# a=+0.42 -> -0.20 jump crouch, a=+0.98 -> +0.07 max tuck).
V72_SHOULDER_KP = 90.0
V72_SHOULDER_KD = 1.5
V72_WHEEL_KD = 1.0
V72_SHOULDER_ACTION_OFFSET = -0.40
V72_SHOULDER_ACTION_SCALE = 0.48


def _apply_real_v72_common(cfg) -> None:
    """Apply v7.2 real-hardware settings: deadzone-free shoulder action, kd=1.5, unchoked crouch-jump."""
    _apply_real_v71_common(cfg)
    cfg.scene.entities["robot"] = real_hw_robot_cfg(
        shoulder_kp=V72_SHOULDER_KP,
        shoulder_kd=V72_SHOULDER_KD,
        shoulder_effort=REAL_SHOULDER_EFFORT,
        wheel_kd=V72_WHEEL_KD,
        wheel_effort=REAL_WHEEL_EFFORT,
        default_shoulder_q=V71_DEFAULT_SHOULDER_Q,
        nominal_base_height=V71_NOMINAL_BASE_HEIGHT,
        delay_min_lag=V71_DELAY_MIN_LAG,
        delay_max_lag=V71_DELAY_MAX_LAG,
    )
    # Re-centered shoulder action [-0.40 + 0.48*a] clipped to [-0.77, +0.07] while keeping
    # robot default_joint_pos = -0.62 for 69-dim observations and natural standing reset.
    cfg.actions["joint_pos_0"] = JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(ACTUATED_JOINTS[0],),
        scale=V72_SHOULDER_ACTION_SCALE,
        offset=V72_SHOULDER_ACTION_OFFSET,
        clip={".*": REAL_SHOULDER_TARGET_LIMITS},
        use_default_offset=False,
    )
    cfg.actions["joint_pos_1"] = JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(ACTUATED_JOINTS[1],),
        scale=V72_SHOULDER_ACTION_SCALE,
        offset=V72_SHOULDER_ACTION_OFFSET,
        clip={".*": REAL_SHOULDER_TARGET_LIMITS},
        use_default_offset=False,
    )
    cfg.events["randomize_motors"] = EventTermCfg(
        func=randomize_motors_real,
        mode="reset",
        params={
            "sh_kp_range": (0.85, 1.15),
            "sh_kd_range": (0.80, 1.30),  # 1.20..1.95
            "wh_kd_range": (0.60, 1.50),
            "min_lag": V71_DELAY_MIN_LAG,
            "max_lag": V71_DELAY_MAX_LAG,
        },
    )
    # Free full-blast crouch-jump stroke down to -0.755 (open-loop 27.7 cm jump peaks at -0.756);
    # smooth brake in [-0.755, -0.770] + hard termination at -0.770 (f4-light-core E-stop).
    cfg.rewards["shoulder_limit_penalty"] = RewardTermCfg(
        func=shoulder_limit_penalty,
        weight=-4.0,
        params={"soft_lo": -0.755, "soft_hi": 0.05, "near_lo_start": -0.745, "lo_margin": 0.015},
    )


class FlamingoLightFlatRealV72EnvCfg(FlamingoLightFlatRealV71EnvCfg):
    """v7.2 real-hardware flat driving (69-dim blind Actor, 71-dim Critic)."""

    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs=num_envs, play=play)
        _apply_real_v72_common(self)
        self.rewards["ang_vel_xy_l2"].weight = -0.20
        self.rewards["action_rate_l2"].weight = -0.020
        self.rewards["joint_deviation_shoulder"].weight = -0.6


class FlamingoLightStairsRealV72EnvCfg(FlamingoLightStairsRealV71EnvCfg):
    """v7.2 symmetric two-foot jump stair climbing (4..22 cm, 69-dim Actor, 71-dim Critic)."""

    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs=num_envs, play=play)
        _apply_real_v72_common(self)
        # Block single-leg tuck cheating (require_both=True) and enforce symmetric two-foot jumping
        # without choking early crouch-launch exploration.
        self.rewards["sync_foot_contact"].weight = -3.5
        self.rewards["bilateral_leg_symmetry"].weight = -3.0
        self.rewards["stair_jump_clearance"].weight = 5.0
        # Allow deep crouch (-0.15 rad) and high jump apex (vz up to 2.4 m/s) for 16..22 cm steps.
        self.rewards["terrain_envelope_height"].weight = -1.5
        self.rewards["excessive_vz_l2"] = RewardTermCfg(
            func=stairs_mdp.excessive_vertical_speed_l2,
            weight=-0.5,
            params={"max_vz": 2.4},
        )
        from .contact_lift import configure_contact_lift

        configure_contact_lift(
            self,
            force_n=8.0,
            window_s=0.60,
            lift_m=0.22,
            weight=18.0,
            require_both=True,
        )


def make_stairs_real_v72_mix_cfgs(
    num_envs: int,
    flat_fraction: float = 0.2,
    play: bool = False,
) -> dict:
    """Split num_envs into v7.2 jump real-hardware stairs (80%) and flat driving (20%)."""
    flat = round(num_envs * flat_fraction)
    if not 0 < flat < num_envs:
        raise ValueError(f"flat_fraction must leave >=1 env in each task, got flat={flat} / num_envs={num_envs}")
    return {
        "stairs": FlamingoLightStairsRealV72EnvCfg(num_envs=num_envs - flat, play=play),
        "flat": FlamingoLightFlatRealV72EnvCfg(num_envs=flat, play=play),
    }
