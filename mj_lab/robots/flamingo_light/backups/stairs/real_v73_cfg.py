"""Flamingo Light training with the v7.3 hardware geometry and control timing."""

from dataclasses import dataclass, replace
import math

import torch
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.actuator.pd_actuator import IdealPdActuator
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.managers import RewardTermCfg

from sim2real.ws_jy_v72b.shoulder_guard import brake_shoulder_target

from ...common import mdp
from ...common.robot_cfg import CASTERS, SHOULDER_JOINTS, WHEEL_RADIUS, make_spec_fn
from ..flat_env_cfg import contact_sensor
from .real_hw_cfg import (
    REAL_SHOULDER_TARGET_LIMITS,
    V71_DEFAULT_SHOULDER_Q,
    V71_NOMINAL_BASE_HEIGHT,
    FlamingoLightFlatRealV72EnvCfg,
    FlamingoLightStairsRealV72EnvCfg,
)
from .stairs_mdp import (
    _climb_forward_speed,
    _is_straight_climb,
    _scan_hit_z,
    _step_ahead_height,
    _wheel_contacts,
)

V73_XML = "flamingo_light_v73.xml"
V73_DELAY_LAGS = (2, 6)  # 10–30 ms at the 5 ms physics step
V73_RUNNER_TILT_RAD = 0.60


@dataclass(kw_only=True)
class BrakedShoulderActionCfg(JointPositionActionCfg):
    def build(self, env):
        return BrakedShoulderAction(self, env)


class BrakedShoulderAction(JointPositionAction):
    def process_actions(self, actions):
        super().process_actions(actions)
        data = self._entity.data
        q = data.joint_pos[:, self._target_ids] + data.encoder_bias[:, self._target_ids]
        qd = data.joint_vel[:, self._target_ids]
        lo, hi = REAL_SHOULDER_TARGET_LIMITS
        self._processed_actions = brake_shoulder_target(
            self._processed_actions, q, qd, lo, hi, clip=torch.clamp,
        )


@dataclass(kw_only=True)
class PacketPdCfg(IdealPdActuatorCfg):
    """PD targets pass the firmware torque window at each delayed packet arrival."""

    packet_substeps: int
    firmware_kp: float
    firmware_kd: float
    firmware_effort: float

    def build(self, entity, target_ids, target_names):
        return PacketPd(self, entity, target_ids, target_names)


class PacketPd(IdealPdActuator[PacketPdCfg]):
    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self._ticks = torch.zeros(data.nworld, dtype=torch.long, device=device)
        self._lags = torch.full_like(self._ticks, self.cfg.delay_min_lag)
        self._held = torch.zeros_like(self.stiffness)
        self.shoulder_trip = torch.zeros_like(self._ticks, dtype=torch.bool)

    def set_lags(self, lags, env_ids=None):
        super().set_lags(lags, env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._lags[ids] = lags

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._ticks[ids] = 0
        self.shoulder_trip[ids] = False

    def compute(self, cmd):
        cfg = self.cfg
        ready = self._ticks >= self._lags
        arriving = (ready & ((self._ticks - self._lags) % cfg.packet_substeps == 0))[:, None]
        first = (self._ticks == 0)[:, None]
        if cfg.firmware_kp:
            lo, hi = REAL_SHOULDER_TARGET_LIMITS
            # Retain any overtravel seen between the 50 Hz termination checks.
            self.shoulder_trip.logical_or_(((cmd.pos < lo) | (cmd.pos > hi)).any(dim=1))
            center = cmd.pos + (cfg.firmware_kd / cfg.firmware_kp) * cmd.vel
            half_width = cfg.firmware_effort / cfg.firmware_kp
            target = cmd.position_target.clamp(center - half_width, center + half_width)
            self._held = torch.where(arriving, target, torch.where(first, cmd.pos, self._held))
            command = replace(cmd, position_target=self._held)
        else:
            half_width = cfg.firmware_effort / cfg.firmware_kd
            target = cmd.velocity_target.clamp(cmd.vel - half_width, cmd.vel + half_width)
            self._held = torch.where(arriving, target, torch.where(first, cmd.vel, self._held))
            command = replace(cmd, velocity_target=self._held)
        self._ticks.add_(1)
        return super().compute(command)

    def clear_shoulder_trip(self):
        trip = self.shoulder_trip.clone()
        self.shoulder_trip.zero_()
        return trip


def shoulder_trip(env, min_rad, max_rad):
    robot = env.scene["robot"]
    actuator = robot.actuators[0]
    joints = actuator.target_ids
    q = robot.data.joint_pos[:, joints]
    return actuator.clear_shoulder_trip() | ((q < min_rad) | (q > max_rad)).any(dim=1)


class ProgressiveJumpClearance:
    """Reward two-foot airborne clearance ONLY when advancing onto new forward ground near a step.

    Prevents Stage 3's in-place bounce farming (rolling forward to x=1.28, jumping vertically,
    reversing to x=1.10, and repeating forever without ever crossing the riser).
    """

    def __init__(self, cfg, env):
        del cfg
        self.max_air_x = torch.full((env.num_envs,), -torch.inf, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.max_air_x[ids] = -torch.inf

    def __call__(
        self,
        env,
        clearance_sensor: str = "wheel_height_scan",
        max_ahead_idx: int = 11,
        min_forward_vel: float = 0.25,
    ):
        d, v, up = mdp.data(env), mdp.velocity(env), mdp.upright(env)
        moving = (v.command[:, 0] > 0.1) & (_climb_forward_speed(env) > min_forward_vel)
        contacts = _wheel_contacts(env)
        both_airborne = (~contacts[:, 0]) & (~contacts[:, 1])
        step_rise = _step_ahead_height(env, max_ahead_idx=max_ahead_idx)
        near_step = step_rise > 0.012

        dx = torch.nan_to_num(
            d.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0],
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        advancing = dx >= (self.max_air_x - 0.02)
        self.max_air_x = torch.where(both_airborne, torch.maximum(self.max_air_x, dx), self.max_air_x)

        sensor = env.scene[clearance_sensor]
        clear = (sensor.data.heights - WHEEL_RADIUS).clamp(min=0.0)
        both_clear = torch.minimum(clear[:, 0], clear[:, 1])
        target_clear = (step_rise + 0.03).clamp(0.04, 0.26)
        shaped = (both_clear / target_clear).clamp(0.0, 1.2)
        return torch.where(moving & both_airborne & near_step & advancing, shaped * up, torch.zeros_like(shaped))


def stair_retreat_penalty(env, max_back_vel: float = 0.15) -> torch.Tensor:
    """Penalize reversing away from risers during straight climb while allowing gentle recoil."""
    d = mdp.data(env)
    back_excess = (-d.root_link_lin_vel_w[:, 0] - max_back_vel).clamp(min=0.0)
    return torch.where(_is_straight_climb(env), back_excess.square() * mdp.upright(env), torch.zeros_like(back_excess))


class StairLanding:
    """Credit each raised surface once after both wheels clear and settle on it."""

    def __init__(self, cfg, env):
        del cfg
        self.last_top = env.scene.env_origins[:, 2].clone()
        self.peak = torch.full_like(self.last_top, -torch.inf)
        self.contact_steps = torch.zeros_like(self.last_top, dtype=torch.long)
        self.env = env

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.last_top[ids] = self.env.scene.env_origins[ids, 2]
        self.peak[ids] = -torch.inf
        self.contact_steps[ids] = 0

    def __call__(self, env):
        scan = env.scene["wheel_height_scan"].data
        wheel_z = scan.frame_pos_w[..., 2]
        top = wheel_z - scan.heights
        contacts = _wheel_contacts(env)
        both_airborne = ~contacts.any(dim=1)
        bottom = wheel_z.amin(dim=1) - WHEEL_RADIUS
        self.peak = torch.where(both_airborne, torch.maximum(self.peak, bottom), self.peak)
        lower_top, upper_top = top.amin(dim=1), top.amax(dim=1)
        on_upper_tread = (
            contacts.all(dim=1)
            & (lower_top > self.last_top + 0.035)
            & (upper_top - lower_top < 0.025)
            & ((scan.heights - WHEEL_RADIUS).abs() < 0.025).all(dim=1)
            & (self.peak > upper_top + 0.005)
            & (mdp.data(env).projected_gravity_b[:, 2] < -math.cos(0.55))
            & ~env.termination_manager.terminated
        )
        self.contact_steps = torch.where(on_upper_tread, self.contact_steps + 1, 0)
        landed = self.contact_steps == 2
        self.last_top = torch.where(landed, lower_top, self.last_top)
        self.peak = torch.where(landed, -torch.inf, self.peak)
        return landed.float() / env.step_dt


def configure_v73_robot(
    cfg, shoulder_kp=86.3, shoulder_kd=1.2, shoulder_effort=30.0, wheel_kd=0.92, wheel_effort=17.0,
):
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = make_spec_fn(shoulder_effort, wheel_effort, xml_name=V73_XML)
    packet_cfg = dict(
        delay_min_lag=V73_DELAY_LAGS[0],
        delay_max_lag=V73_DELAY_LAGS[1],
        delay_hold_prob=1.0,
        packet_substeps=cfg.decimation,
        armature=0.01,
    )
    robot.articulation.actuators = (
        PacketPdCfg(
            target_names_expr=(".*_shoulder_joint",), stiffness=shoulder_kp, damping=shoulder_kd,
            effort_limit=shoulder_effort, firmware_kp=90.0, firmware_kd=1.5, firmware_effort=36.0,
            **packet_cfg,
        ),
        PacketPdCfg(
            target_names_expr=(".*_wheel_joint",), stiffness=0.0, damping=wheel_kd,
            effort_limit=wheel_effort, firmware_kp=0.0, firmware_kd=1.5, firmware_effort=17.0,
            **packet_cfg,
        ),
    )


def _apply_v73(cfg):
    configure_v73_robot(cfg)
    for name in ("joint_pos_0", "joint_pos_1"):
        cfg.actions[name] = BrakedShoulderActionCfg(**vars(cfg.actions[name]))
    cfg.terminations["shoulder_pos_limit"].func = shoulder_trip
    cfg.terminations["bad_orientation"].params["min_cos_tilt"] = math.cos(V73_RUNNER_TILT_RAD)
    cfg.rewards["shoulder_limit_penalty"].params["soft_hi"] = 0.01
    cfg.events["randomize_motors"].params.update(
        sh_kp_range=(0.92, 1.08), sh_kd_range=(0.85, 1.18), wh_kd_range=(0.78, 1.28),
        min_lag=V73_DELAY_LAGS[0], max_lag=V73_DELAY_LAGS[1],
    )


class FlamingoLightFlatRealV73EnvCfg(FlamingoLightFlatRealV72EnvCfg):
    def __init__(self, num_envs=1024, play=False):
        super().__init__(num_envs, play)
        _apply_v73(self)


class FlamingoLightStairsRealV73EnvCfg(FlamingoLightStairsRealV72EnvCfg):
    def __init__(self, num_envs=1024, play=False):
        super().__init__(num_envs, play)
        _apply_v73(self)
        # Gate airborne clearance to strictly new forward ground so tall steps cannot be farmed
        # by bouncing in place, and make real landings + monotonic progress dominate shaping.
        self.rewards["stair_jump_clearance"] = RewardTermCfg(
            func=ProgressiveJumpClearance,
            weight=1.5,
            params={"max_ahead_idx": 11, "min_forward_vel": 0.25},
        )
        self.rewards["riser_contact_lift"].weight = 3.0
        self.rewards["stair_landing"] = RewardTermCfg(func=StairLanding, weight=8.0)
        self.rewards["stair_climb_progress"].params["stair_bonus"] = 4.0
        self.rewards["stair_retreat"] = RewardTermCfg(
            func=stair_retreat_penalty,
            weight=-3.0,
            params={"max_back_vel": 0.15},
        )
        self.commands["base_velocity"].climb_lin_vel_x = (0.40, 0.55)
        self.curriculum["stairs_levels"].params.update(
            require_landing=True, promotion_landings=3, challenge_stride=8, challenge_min_height=0.17,
        )


def make_stairs_real_v73_mix_cfgs(num_envs, flat_fraction=0.2, play=False):
    flat = round(num_envs * flat_fraction)
    if not 0 < flat < num_envs:
        raise ValueError(f"flat_fraction must leave at least one env in each task, got {flat}/{num_envs}")
    return {
        "stairs": FlamingoLightStairsRealV73EnvCfg(num_envs - flat, play),
        "flat": FlamingoLightFlatRealV73EnvCfg(flat, play),
    }


def _is_moving_cmd(env) -> torch.Tensor:
    cmd = mdp.velocity(env).command
    return (cmd[:, 0].abs() > 0.03) | (cmd[:, 1].abs() > 0.03) | (cmd[:, 2].abs() > 0.04)


def _is_on_flat_zone(env) -> torch.Tensor:
    """True on flat approaches and top landings; False from first wheel-riser contact through all stair treads."""
    _, hit_z = _scan_hit_z(env, "terrain_scan")
    under_z = hit_z.reshape(env.num_envs, 2, 16)[:, :, :4].amin(dim=(1, 2))
    elevated = (under_z - env.scene.env_origins[:, 2]) > 0.02
    rise_touch = _step_ahead_height(env, max_ahead_idx=6) > 0.012   # <= +0.10 m ahead: wheels touching 1st riser
    rise_tread = _step_ahead_height(env, max_ahead_idx=14) > 0.012  # <= +0.50 m ahead: anywhere on stair treads
    return ~(rise_touch | (elevated & rise_tread))


def moving_flat_caster_contact(env, always_flat: bool = False, force_threshold: float = 1.0) -> torch.Tensor:
    """Penalize dragging the 4 fixed-axis casters while commanded to drive/steer on flat ground."""
    touching = mdp.contacts(env, "casters") > force_threshold
    any_touch = touching.any(dim=1).float()
    frac_touch = touching.float().mean(dim=1)
    pen = (0.7 * any_touch + 0.3 * frac_touch) * mdp.upright(env)
    on_flat = torch.ones_like(any_touch, dtype=torch.bool) if always_flat else _is_on_flat_zone(env)
    return torch.where(_is_moving_cmd(env) & on_flat, pen, torch.zeros_like(pen))


def moving_flat_standing_posture(
    env,
    default_sh: float = V71_DEFAULT_SHOULDER_Q,
    target_height: float = V71_NOMINAL_BASE_HEIGHT,
    always_flat: bool = False,
) -> torch.Tensor:
    """Enforce two-wheel standing height/posture during flat driving & steering while leaving standstill and stairs free."""
    d, up = mdp.data(env), mdp.upright(env)
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    sh_err = (d.joint_pos[:, sh_ids] - default_sh).abs().sum(dim=1)
    if always_flat:
        rel_z = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    else:
        _, hit_z = _scan_hit_z(env, "terrain_scan")
        under_z = hit_z.reshape(env.num_envs, 2, 16)[:, :, :4].mean(dim=(1, 2))
        rel_z = d.root_link_pos_w[:, 2] - under_z
    h_err_sq = ((rel_z - target_height) / 0.10).square()
    pen = (0.6 * sh_err + 0.8 * h_err_sq) * up
    on_flat = torch.ones_like(sh_err, dtype=torch.bool) if always_flat else _is_on_flat_zone(env)
    return torch.where(_is_moving_cmd(env) & on_flat, pen, torch.zeros_like(pen))


def _ensure_caster_sensor(cfg) -> None:
    if not any(s.name == "casters" for s in cfg.scene.sensors):
        cfg.scene.sensors = tuple(cfg.scene.sensors) + (contact_sensor("casters", CASTERS),)


class FlamingoLightFlatRealV73FlatFixEnvCfg(FlamingoLightFlatRealV73EnvCfg):
    """v7.3 flat driving with caster-free two-wheel standing balance and responsive curve steering."""

    def __init__(self, num_envs=1024, play=False):
        super().__init__(num_envs, play)
        _ensure_caster_sensor(self)
        self.commands["base_velocity"].lin_vel_x = (-0.55, 0.60)
        self.commands["base_velocity"].ang_vel_z = (-1.20, 1.20)
        self.commands["base_velocity"].rel_standing_envs = 0.20
        self.rewards["track_ang_vel_z_exp"] = RewardTermCfg(
            func=mdp.reward, weight=1.8, params={"kind": "track_ang_vel_z_exp", "std": 0.30},
        )
        self.rewards["moving_caster_contact"] = RewardTermCfg(
            func=moving_flat_caster_contact, weight=-8.0, params={"always_flat": True},
        )
        self.rewards["moving_flat_posture"] = RewardTermCfg(
            func=moving_flat_standing_posture, weight=-3.0, params={"always_flat": True},
        )


class FlamingoLightStairsRealV73FlatFixEnvCfg(FlamingoLightStairsRealV73EnvCfg):
    """v7.3 18 cm stair climbing with matched standing approach/top-landing and unrestricted stair bunny-hops."""

    def __init__(self, num_envs=1024, play=False):
        super().__init__(num_envs, play)
        _ensure_caster_sensor(self)
        self.rewards.pop("flat_approach_posture", None)
        self.rewards["moving_caster_contact"] = RewardTermCfg(
            func=moving_flat_caster_contact, weight=-8.0, params={"always_flat": False},
        )
        self.rewards["moving_flat_posture"] = RewardTermCfg(
            func=moving_flat_standing_posture, weight=-3.0, params={"always_flat": False},
        )


def make_stairs_real_v73_flatfix_mix_cfgs(num_envs, flat_fraction=0.35, play=False):
    flat = round(num_envs * flat_fraction)
    if not 0 < flat < num_envs:
        raise ValueError(f"flat_fraction must leave at least one env in each task, got {flat}/{num_envs}")
    return {
        "stairs": FlamingoLightStairsRealV73FlatFixEnvCfg(num_envs - flat, play),
        "flat": FlamingoLightFlatRealV73FlatFixEnvCfg(flat, play),
    }
