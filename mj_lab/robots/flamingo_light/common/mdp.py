"""TRAINING_SIM: Flamingo Light commands, observations, DR, and reward kernels."""

from dataclasses import dataclass
import math

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.utils.lab_api.math import wrap_to_pi

from .robot_cfg import (
    NOMINAL_BASE_HEIGHT,
    OBS_JOINTS,
    PASSIVE_LEG_JOINTS,
    PASSIVE_UPPER_JOINTS,
    SHOULDER_JOINTS,
    WHEEL_JOINTS,
    WHEEL_RADIUS,
    WHEELS,
    four_bar_passive_angles,
)


def data(env):
    return env.scene["robot"].data


def velocity(env):
    return env.command_manager.get_term("base_velocity")


def upright(env):
    return (-data(env).projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7


@dataclass(kw_only=True)
class VelocityCommandCfg(CommandTermCfg):
    lin_vel_x: tuple[float, float] = (-0.65, 0.65)
    lin_vel_y: tuple[float, float] = (0.0, 0.0)
    ang_vel_z: tuple[float, float] = (-2.5, 2.5)
    rel_standing_envs: float = 0.15
    rel_straight_envs: float = 0.0
    ramp_rate: float = 0.0
    initial_phase_time: float = 0.0
    sensor_bias: bool = True
    wheel_error_velocity_thresholds: tuple[float, float] | None = (0.1, 0.15)
    wheel_error_moving_anchor: bool = True
    wheel_error_clip_m: float = 0.3

    def build(self, env):
        if not 0.0 <= self.rel_straight_envs <= 1.0:
            raise ValueError("Straight-command environment fraction must be in [0, 1]")
        thresholds = self.wheel_error_velocity_thresholds
        if thresholds is not None and (len(thresholds) != 2 or not all(math.isfinite(v) and v > 0 for v in thresholds)):
            raise ValueError("Stop latch requires positive planar/yaw velocity thresholds")
        if not math.isfinite(self.wheel_error_clip_m) or self.wheel_error_clip_m <= 0:
            raise ValueError("Wheel position clip must be positive and finite")
        return VelocityCommand(self, env)


class VelocityCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.target = torch.zeros(self.num_envs, 3, device=self.device)
        self._command = torch.zeros_like(self.target)
        self.heading_integral = torch.zeros(self.num_envs, 2, device=self.device)
        self.gyro_bias = torch.zeros(self.num_envs, device=self.device)
        self.gravity_bias = torch.zeros_like(self.target)
        self.angular_bias = torch.zeros_like(self.target)
        self.joint_bias = torch.zeros(self.num_envs, len(OBS_JOINTS), device=self.device)
        self.radius_scale = torch.ones(self.num_envs, device=self.device)
        self.wheel_previous = torch.zeros(self.num_envs, 2, device=self.device)
        self.wheel_error = torch.zeros(self.num_envs, device=self.device)
        self.wheel_stationary = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.position_latched = torch.zeros_like(self.wheel_stationary)
        self.position_anchor = torch.zeros_like(self.target)
        self.heading_anchor = torch.zeros(self.num_envs, device=self.device)
        self.anchor_set = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.initializing = torch.ones_like(self.anchor_set)
        self.wheel_integral = torch.zeros(self.num_envs, device=self.device)
        self._dt = 0.0
        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self):
        return self._command

    def _update_metrics(self):
        if isinstance(self._dt, (float, int)) and self._dt == 0:
            return
        d = data(self._env)
        divisor = self.cfg.resampling_time_range[1] / self._env.step_dt
        active = self._dt > 0 if torch.is_tensor(self._dt) else 1.0
        self.metrics["error_vel_xy"] += (self.command[:, :2] - d.root_link_lin_vel_b[:, :2]).norm(dim=1) * active / divisor
        self.metrics["error_vel_yaw"] += (self.command[:, 2] - d.root_link_ang_vel_b[:, 2]).abs() * active / divisor

    def _resample_command(self, env_ids):
        for i, bounds in enumerate((self.cfg.lin_vel_x, self.cfg.lin_vel_y, self.cfg.ang_vel_z)):
            self.target[env_ids, i] = torch.empty(len(env_ids), device=self.device).uniform_(*bounds)
        standing = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_standing_envs
        straight = env_ids < round(self.num_envs * self.cfg.rel_straight_envs)
        standing &= ~straight
        self.target[env_ids[straight], 1:] = 0.0
        self.target[env_ids[standing]] = 0.0

    def reset(self, env_ids):
        result = super().reset(env_ids)
        self._command[env_ids] = 0.0
        self.heading_integral[env_ids] = 0.0
        self.wheel_error[env_ids] = 0.0
        self.wheel_stationary[env_ids] = False
        self.position_latched[env_ids] = False
        self.wheel_integral[env_ids] = 0.0
        self.anchor_set[env_ids] = False
        self.initializing[env_ids] = True
        self.gyro_bias[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(-0.0014, 0.0014)
        self.radius_scale[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(0.97, 1.03)
        for buffer, width in ((self.gravity_bias, 0.05), (self.angular_bias, 0.05), (self.joint_bias, 0.02)):
            buffer[env_ids] = torch.empty_like(buffer[env_ids]).uniform_(-width, width) if self.cfg.sensor_bias else 0.0
        return result

    def compute(self, dt, env_ids=None):
        self._dt = dt
        super().compute(dt, env_ids)

    def _update_command(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        dt = self._dt if isinstance(self._dt, (float, int)) else self._dt[ids]
        elapsed = self._env.episode_length_buf[ids] * self._env.step_dt
        ready = elapsed >= self.cfg.initial_phase_time
        old = self._command[ids]
        target = self.target[ids]
        if self.cfg.ramp_rate > 0:
            limit = self.cfg.ramp_rate * dt
            if torch.is_tensor(limit):
                limit = limit[:, None]
            current = old + (target - old).clamp(-limit, limit)
        else:
            current = target.clone()
        self._command[ids] = torch.where(ready[:, None], current, 0.0)
        self.update_stop_state(env_ids)

    def update_stop_state(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        dt = self._dt if isinstance(self._dt, (float, int)) else self._dt[ids]
        d = data(self._env)
        q = d.joint_pos
        quat = d.root_link_quat_w
        pitch = torch.asin((2 * (quat[:, 0] * quat[:, 2] - quat[:, 3] * quat[:, 1])).clamp(-1, 1))
        joint_names = self._env.scene["robot"].joint_names
        wheel_ids = [joint_names.index(n) for n in WHEEL_JOINTS]
        sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
        leg_ids = [joint_names.index(n) for n in PASSIVE_LEG_JOINTS]
        # World wheel rolling angle includes 4-bar leg orientation (shoulder + leg) and base pitch.
        angle = q[:, wheel_ids] + q[:, sh_ids] + q[:, leg_ids] + pitch[:, None]
        initial = self.initializing[ids]
        delta = wrap_to_pi(angle[ids] - self.wheel_previous[ids]).mean(dim=1)
        near_zero = (self._command[ids].abs() <= self._command.new_tensor([0.02, 0.02, 0.03])).all(dim=1)
        wheel_hold = near_zero & ~initial
        if self.cfg.wheel_error_velocity_thresholds is not None:
            linear, angular = self.cfg.wheel_error_velocity_thresholds
            stationary = (
                wheel_hold
                & (d.root_link_lin_vel_b[ids, :2].norm(dim=1) < linear)
                & (d.root_link_ang_vel_b[ids, 2].abs() < angular)
            )
            wheel_hold &= stationary & self.wheel_stationary[ids]
            self.wheel_stationary[ids] = stationary
        self.wheel_error[ids] = torch.where(
            wheel_hold,
            self.wheel_error[ids] + delta * WHEEL_RADIUS * self.radius_scale[ids],
            0.0,
        )
        if self.cfg.wheel_error_moving_anchor:
            self.wheel_error[ids] = self.wheel_error[ids].clamp(-self.cfg.wheel_error_clip_m, self.cfg.wheel_error_clip_m)
        self.wheel_previous[ids] = angle[ids]
        yaw_rate = d.root_link_ang_vel_b[ids, 2]
        increment = torch.stack((yaw_rate + self.gyro_bias[ids], yaw_rate), dim=1)
        delta_t = dt if isinstance(dt, (float, int)) else dt[:, None]
        self.heading_integral[ids] = torch.where(
            (near_zero & ~initial)[:, None],
            self.heading_integral[ids] + increment * delta_t,
            0.0,
        )
        self.initializing[ids] = False


def observation(env, kind: str, critic: bool = False):
    d, v = data(env), velocity(env)
    if kind == "base_lin_vel":
        return d.root_link_lin_vel_b
    if kind == "base_ang_vel":
        return d.root_link_ang_vel_b + (0 if critic else v.angular_bias)
    if kind == "projected_gravity":
        return d.projected_gravity_b + (0 if critic else v.gravity_bias)
    if kind == "velocity_commands":
        return env.command_manager.get_command("base_velocity")
    if kind in ("joint_pos", "joint_vel"):
        joint_names = env.scene["robot"].joint_names
        indices = [joint_names.index(n) for n in OBS_JOINTS]
        if kind == "joint_vel":
            return (d.joint_vel - d.default_joint_vel)[:, indices]
        value = (d.joint_pos - d.default_joint_pos)[:, indices].clone()
        if not critic:
            value += v.joint_bias
        # Zero continuous wheel encoder angles in relative position obs (matches TITA contract).
        value[:, [2, 3]] = 0.0
        return value
    if kind == "actions":
        return env.action_manager.action
    if kind == "wheel_position_error":
        return v.wheel_error.clamp(-v.cfg.wheel_error_clip_m, v.cfg.wheel_error_clip_m)[:, None]
    if kind == "heading_error":
        return v.heading_integral[:, 1 if critic else 0].clamp(-0.5, 0.5)[:, None]
    if kind == "heading_drift_error":
        return torch.where(v.anchor_set, wrap_to_pi(d.heading_w - v.heading_anchor), 0.0)[:, None]
    raise ValueError(kind)


def randomize_motors(env, env_ids, kp_range=(0.8, 1.2), kd_range=(0.8, 1.2), max_lag=4):
    for motor in env.scene["robot"].actuators:
        shape = motor.stiffness[env_ids].shape
        sample = lambda bounds: torch.empty(shape, device=env.device).uniform_(*map(math.log, bounds)).exp_()
        kp, kd = sample(kp_range), sample(kd_range)
        motor.set_gains(env_ids, motor.default_stiffness[env_ids] * kp, motor.default_damping[env_ids] * kd)
        motor.set_lags(torch.randint(max_lag + 1, (len(env_ids),), device=env.device), env_ids)


def reset_joints(env, env_ids, shoulder_offset_range=(-0.06, 0.06)):
    """Reset actuated shoulders and closed-loop 4-bar passive joints consistently."""
    robot = env.scene["robot"]
    joint_names = robot.joint_names
    q = robot.data.default_joint_pos[env_ids].clone()
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    leg_ids = [joint_names.index(n) for n in PASSIVE_LEG_JOINTS]
    up_ids = [joint_names.index(n) for n in PASSIVE_UPPER_JOINTS]

    offset = torch.empty((len(env_ids), 2), device=env.device).uniform_(*shoulder_offset_range)
    q_sh = (q[:, sh_ids] + offset).clamp(-0.72, -0.25)
    q_leg, q_up = four_bar_passive_angles(q_sh)
    q[:, sh_ids] = q_sh
    q[:, leg_ids] = q_leg
    q[:, up_ids] = q_up
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_base_mass_and_inertia(
    env,
    env_ids,
    mass_add_range=(3.0, 5.0),
    inertia_scale_range=(0.85, 1.15),
):
    """Add real-robot base mass (+3..+5 kg -> ~8.2..10.2 kg total) and scale inertia consistently."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    robot = env.scene["robot"]
    ids = robot.indexing.body_ids
    base_local = robot.body_names.index("base_link")
    base_id = ids[base_local]

    default_mass = env.sim.get_default_field("body_mass")[base_id]
    dm = torch.empty(len(env_ids), device=env.device).uniform_(*mass_add_range)
    new_mass = (default_mass + dm).clamp_min(0.5)
    env.sim.model.body_mass[env_ids, base_id] = new_mass

    default_inertia = env.sim.get_default_field("body_inertia")[ids]
    scale = torch.empty(len(env_ids), len(ids), 1, device=env.device).uniform_(*inertia_scale_range)
    scale[:, base_local, 0] *= new_mass / default_mass.clamp_min(1e-6)
    env.sim.model.body_inertia[env_ids[:, None], ids] = default_inertia * scale


def contacts(env, sensor, history=True):
    sensed = env.scene[sensor].data
    forces = sensed.force_history if history else sensed.force
    return forces.norm(dim=-1).amax(dim=-1) if history else forces.norm(dim=-1)


def illegal_contact(env, sensor, threshold=1.0):
    return (contacts(env, sensor) > threshold).any(dim=1)


def bad_orientation(env, min_cos_tilt: float = 0.55):
    return data(env).projected_gravity_b[:, 2] > -min_cos_tilt


def timeout(env):
    return env.episode_length_buf >= env.max_episode_length


def update_hold(env):
    """Update stationary position/heading anchor once per step before hold rewards."""
    v, d = velocity(env), data(env)
    zero = v.command.norm(dim=1) <= 0
    start = zero & ~v.anchor_set
    position_active = zero
    if v.cfg.wheel_error_velocity_thresholds is None:
        v.position_anchor[start] = d.root_link_pos_w[start]
    else:
        linear, angular = v.cfg.wheel_error_velocity_thresholds
        position_active = (v.command.abs() <= v.command.new_tensor([0.02, 0.02, 0.03])).all(dim=1)
        position_active &= (d.root_link_lin_vel_b[:, :2].norm(dim=1) < linear) & (d.root_link_ang_vel_b[:, 2].abs() < angular)
        follow = ~position_active | ~v.position_latched
        v.position_anchor[follow] = d.root_link_pos_w[follow]
        if v.cfg.wheel_error_moving_anchor:
            displacement = d.root_link_pos_w[:, :2] - v.position_anchor[:, :2]
            scale = (v.cfg.wheel_error_clip_m / displacement.norm(dim=1).clamp_min(1e-9)).clamp(max=1.0)
            v.position_anchor[:, :2] = d.root_link_pos_w[:, :2] - displacement * scale[:, None]
        v.position_latched[:] = position_active
    v.heading_anchor[start] = d.heading_w[start]
    v.anchor_set[:] = zero
    return position_active


def reward(env, kind: str, std: float = 0.5, axis: int = 0, target_height: float = NOMINAL_BASE_HEIGHT):
    d, v, up = data(env), velocity(env), upright(env)
    if kind == "track_lin_vel_xy_exp":
        return torch.exp(-(v.command[:, :2] - d.root_link_lin_vel_b[:, :2]).square().sum(1) / std**2) * up
    if kind == "flat_ground_airborne":
        # Penalize simultaneous two-wheel hopping on flat only (never normal single-wheel load shift).
        c = contacts(env, "feet", history=False) > 3.0
        both_airborne = ((~c[:, 0]) & (~c[:, 1])).float()
        wheel_ids = [env.scene["robot"].body_names.index(w) for w in WHEELS]
        wheel_z = d.body_link_pos_w[:, wheel_ids, 2] - env.scene.env_origins[:, 2:3]
        lift = (wheel_z - WHEEL_RADIUS - 0.020).clamp(min=0.0).mean(dim=1) * 10.0
        return (both_airborne + lift) * up
    if kind == "track_ang_vel_z_exp":
        return torch.exp(-(v.command[:, 2] - d.root_link_ang_vel_b[:, 2]).square() / std**2) * up
    if kind == "lin_vel_z_l2":
        return d.root_link_lin_vel_b[:, 2].square() * up
    if kind == "ang_vel_xy_l2":
        return d.root_link_ang_vel_b[:, :2].square().sum(1) * up
    if kind == "ang_vel_axis_l2":
        if axis not in (0, 1):
            raise ValueError("axis must be 0 or 1")
        return d.root_link_ang_vel_b[:, axis].square() * up
    if kind == "flat_orientation_l2":
        return d.projected_gravity_b[:, :2].square().sum(1) * up
    if kind == "base_height_l2":
        return (d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] - target_height).square() * up
    if kind == "joint_acc_l2":
        act_ids = [env.scene["robot"].joint_names.index(n) for n in OBS_JOINTS]
        return d.joint_acc[:, act_ids].square().sum(1)
    if kind == "joint_torques_l2":
        act_ids = [env.scene["robot"].joint_names.index(n) for n in OBS_JOINTS]
        v_adr = env.scene["robot"].indexing.joint_v_adr[act_ids]
        return env.sim.data.qfrc_actuator[:, v_adr].square().sum(1)
    if kind == "action_rate_l2":
        return (env.action_manager.action - env.action_manager.prev_action).square().sum(1) * up
    if kind == "joint_deviation_shoulder":
        sh_ids = [env.scene["robot"].joint_names.index(n) for n in SHOULDER_JOINTS]
        return (d.joint_pos - d.default_joint_pos)[:, sh_ids].abs().sum(1)
    if kind == "joint_mirror":
        sh_ids = [env.scene["robot"].joint_names.index(n) for n in SHOULDER_JOINTS]
        q = d.joint_pos[:, sh_ids]
        return (q[:, 0] - q[:, 1]).square() * up
    if kind == "undesired_contacts":
        return (contacts(env, "legs") > 1.0).float().sum(1) * up
    if kind == "base_contact_penalty":
        return (contacts(env, "base") > 2.0).any(dim=1).float()
    if kind == "zero_command_position_drift":
        zero = update_hold(env)
        return torch.exp(-8.0 * (d.root_link_pos_w[:, :2] - v.position_anchor[:, :2]).norm(dim=1)) * zero
    if kind == "zero_command_heading_drift":
        return torch.exp(-5.0 * wrap_to_pi(d.heading_w - v.heading_anchor).abs()) * v.anchor_set
    if kind == "zero_command_wheel_action":
        zero = v.command.norm(dim=1) <= 0
        error = env.action_manager.action[:, [2, 3]].abs().pow(4).sum(1) * up
        v.wheel_integral[:] = torch.where(zero, v.wheel_integral + error * env.step_dt, 0.0)
        return v.wheel_integral.sqrt()
    if kind == "termination":
        return env.termination_manager.terminated.float()
    raise ValueError(kind)
