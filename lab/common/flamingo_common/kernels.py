"""Canonical flat-task kernels, extracted from the existing mjlab implementation.
Only simulator tensor adapters differ; these functions are shared by all backends.
"""

import math

import torch

NOMINAL_BASE_HEIGHT = 0.269
DEFAULT_SHOULDER_Q = -0.62
SHOULDER_TARGET_LIMITS = (-0.77, 0.07)
SHOULDER_JOINTS = ("left_shoulder_joint", "right_shoulder_joint")
WHEEL_JOINTS = ("left_wheel_joint", "right_wheel_joint")
OBS_JOINTS = SHOULDER_JOINTS + WHEEL_JOINTS
PASSIVE_LEG_JOINTS = ("left_leg_joint", "right_leg_joint")
WHEELS = ("left_wheel_link", "right_wheel_link")
WHEEL_RADIUS = 0.076


def wrap_to_pi(x):
    return torch.remainder(x + math.pi, 2 * math.pi) - math.pi


def data(env):
    return env.scene["robot"].data


def velocity(env):
    return env.command_manager.get_term("base_velocity")


def upright(env):
    return (-data(env).projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7


def observation(env, kind: str, critic: bool = False):
    d, v = (data(env), velocity(env))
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
        value[:, [2, 3]] = 0.0
        return value
    if kind == "actions":
        return env.action_manager.action
    if kind == "wheel_position_error":
        return v.wheel_error.clamp(-v.cfg.wheel_error_clip_m, v.cfg.wheel_error_clip_m)[
            :, None
        ]
    if kind == "heading_error":
        return v.heading_integral[:, 1 if critic else 0].clamp(-0.5, 0.5)[:, None]
    if kind == "heading_drift_error":
        return torch.where(
            v.anchor_set, wrap_to_pi(d.heading_w - v.heading_anchor), 0.0
        )[:, None]
    raise ValueError(kind)


def contacts(env, sensor, history=True):
    sensed = env.scene[sensor].data
    forces = sensed.force_history if history else sensed.force
    return forces.norm(dim=-1).amax(dim=-1) if history else forces.norm(dim=-1)


def update_hold(env):
    """Update stationary position/heading anchor once per step before hold rewards."""
    v, d = (velocity(env), data(env))
    zero = v.command.norm(dim=1) <= 0
    start = zero & ~v.anchor_set
    position_active = zero
    if v.cfg.wheel_error_velocity_thresholds is None:
        v.position_anchor[start] = d.root_link_pos_w[start]
    else:
        linear, angular = v.cfg.wheel_error_velocity_thresholds
        position_active = (
            v.command.abs() <= v.command.new_tensor([0.02, 0.02, 0.03])
        ).all(dim=1)
        position_active &= (d.root_link_lin_vel_b[:, :2].norm(dim=1) < linear) & (
            d.root_link_ang_vel_b[:, 2].abs() < angular
        )
        follow = ~position_active | ~v.position_latched
        v.position_anchor[follow] = d.root_link_pos_w[follow]
        if v.cfg.wheel_error_moving_anchor:
            displacement = d.root_link_pos_w[:, :2] - v.position_anchor[:, :2]
            scale = (
                v.cfg.wheel_error_clip_m / displacement.norm(dim=1).clamp_min(1e-09)
            ).clamp(max=1.0)
            v.position_anchor[:, :2] = (
                d.root_link_pos_w[:, :2] - displacement * scale[:, None]
            )
        v.position_latched[:] = position_active
    v.heading_anchor[start] = d.heading_w[start]
    v.anchor_set[:] = zero
    return position_active


def reward(
    env,
    kind: str,
    std: float = 0.5,
    axis: int = 0,
    target_height: float = NOMINAL_BASE_HEIGHT,
):
    d, v, up = (data(env), velocity(env), upright(env))
    if kind == "track_lin_vel_xy_exp":
        return (
            torch.exp(
                -(v.command[:, :2] - d.root_link_lin_vel_b[:, :2]).square().sum(1)
                / std**2
            )
            * up
        )
    if kind == "flat_ground_airborne":
        c = contacts(env, "feet", history=False) > 3.0
        both_airborne = (~c[:, 0] & ~c[:, 1]).float()
        wheel_ids = [env.scene["robot"].body_names.index(w) for w in WHEELS]
        wheel_z = d.body_link_pos_w[:, wheel_ids, 2] - env.scene.env_origins[:, 2:3]
        lift = (wheel_z - WHEEL_RADIUS - 0.02).clamp(min=0.0).mean(dim=1) * 10.0
        return (both_airborne + lift) * up
    if kind == "track_ang_vel_z_exp":
        return (
            torch.exp(
                -(v.command[:, 2] - d.root_link_ang_vel_b[:, 2]).square() / std**2
            )
            * up
        )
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
        return (
            d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] - target_height
        ).square() * up
    if kind == "joint_acc_l2":
        act_ids = [env.scene["robot"].joint_names.index(n) for n in OBS_JOINTS]
        return d.joint_acc[:, act_ids].square().sum(1)
    if kind == "joint_torques_l2":
        act_ids = [env.scene["robot"].joint_names.index(n) for n in OBS_JOINTS]
        v_adr = env.scene["robot"].indexing.joint_v_adr[act_ids]
        return env.sim.data.qfrc_actuator[:, v_adr].square().sum(1)
    if kind == "action_rate_l2":
        return (
            env.action_manager.action - env.action_manager.prev_action
        ).square().sum(1) * up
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
        return (
            torch.exp(
                -8.0 * (d.root_link_pos_w[:, :2] - v.position_anchor[:, :2]).norm(dim=1)
            )
            * zero
        )
    if kind == "zero_command_heading_drift":
        return (
            torch.exp(-5.0 * wrap_to_pi(d.heading_w - v.heading_anchor).abs())
            * v.anchor_set
        )
    if kind == "zero_command_wheel_action":
        zero = v.command.norm(dim=1) <= 0
        error = env.action_manager.action[:, [2, 3]].abs().pow(4).sum(1) * up
        v.wheel_integral[:] = torch.where(
            zero, v.wheel_integral + error * env.step_dt, 0.0
        )
        return v.wheel_integral.sqrt()
    if kind == "termination":
        return env.termination_manager.terminated.float()
    raise ValueError(kind)


def moving_flat_caster_contact(
    env, always_flat: bool = True, force_threshold: float = 1.0
) -> torch.Tensor:
    """Keep fixed-axis casters off the ground on flat zones (both standstill and driving); free on stairs."""
    touching = contacts(env, "casters") > force_threshold
    any_touch = touching.any(dim=1).float()
    frac_touch = touching.float().mean(dim=1)
    pen = (0.7 * any_touch + 0.3 * frac_touch) * upright(env)
    if not always_flat:
        raise ValueError("The common benchmark kernel supports flat terrain only")
    return pen


def moving_flat_standing_posture(
    env,
    default_sh: float = DEFAULT_SHOULDER_Q,
    target_height: float = NOMINAL_BASE_HEIGHT,
    always_flat: bool = True,
) -> torch.Tensor:
    """Enforce upright 2-wheel posture on flat zones (both standstill and driving); free on stairs."""
    d, up = (data(env), upright(env))
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    sh_err = (d.joint_pos[:, sh_ids] - default_sh).abs().sum(dim=1)
    if not always_flat:
        raise ValueError("The common benchmark kernel supports flat terrain only")
    rel_z = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    h_err_sq = ((rel_z - target_height) / 0.1).square()
    pen = (0.6 * sh_err + 0.8 * h_err_sq) * up
    return pen


def zero_command_stillness_exp(
    env, default_sh: float = DEFAULT_SHOULDER_Q, track_shoulder: bool = True
) -> torch.Tensor:
    d, v, up = (data(env), velocity(env), upright(env))
    near_zero = (v.command.abs() <= v.command.new_tensor([0.02, 0.02, 0.03])).all(dim=1)
    joint_names = env.scene["robot"].joint_names
    wh_ids = [joint_names.index(n) for n in WHEEL_JOINTS]
    v_xy_sq = d.root_link_lin_vel_b[:, :2].square().sum(dim=1)
    wz_sq = d.root_link_ang_vel_b[:, 2].square()
    wy_sq = d.root_link_ang_vel_b[:, 1].square()
    wh_sq = d.joint_vel[:, wh_ids].square().mean(dim=1)
    cost = 4.0 * v_xy_sq + 2.0 * wz_sq + 1.5 * wy_sq + 0.08 * wh_sq
    if track_shoulder:
        sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
        cost = cost + 6.0 * (d.joint_pos[:, sh_ids] - default_sh).square().sum(dim=1)
    return torch.where(near_zero, torch.exp(-cost) * up, torch.zeros_like(cost))


def zero_command_oscillation_l2(env) -> torch.Tensor:
    d, v, up = (data(env), velocity(env), upright(env))
    near_zero = (v.command.abs() <= v.command.new_tensor([0.02, 0.02, 0.03])).all(dim=1)
    joint_names = env.scene["robot"].joint_names
    wh_ids = [joint_names.index(n) for n in WHEEL_JOINTS]
    wy_sq = d.root_link_ang_vel_b[:, 1].square()
    wh_sq = d.joint_vel[:, wh_ids].square().mean(dim=1)
    act_rate = (
        (env.action_manager.action - env.action_manager.prev_action).square().sum(dim=1)
    )
    pen = (0.5 * wy_sq + 0.04 * wh_sq + 0.5 * act_rate) * up
    return torch.where(near_zero, pen, torch.zeros_like(pen))


def shoulder_limit_penalty(
    env,
    soft_lo: float = -0.755,
    soft_hi: float = 0.045,
    near_lo_start: float = -0.745,
    lo_margin: float = 0.015,
) -> torch.Tensor:
    d = data(env)
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    q = d.joint_pos[:, sh_ids]
    qd = d.joint_vel[:, sh_ids]
    lo_pen = ((soft_lo - q).clamp(min=0.0) / lo_margin).square()
    hi_pen = ((q - soft_hi).clamp(min=0.0) / 0.03).square()
    near_span = max(0.02, near_lo_start - SHOULDER_TARGET_LIMITS[0])
    near_lo = ((near_lo_start - q).clamp(min=0.0) / near_span).clamp(0.0, 1.5)
    fast_ext = ((-qd).clamp(min=0.0) / 5.0).square()
    return (lo_pen + hi_pen + 0.5 * near_lo * fast_ext).sum(dim=1)


def excessive_tilt_penalty(
    env, soft_rad: float = 0.5, scale: float = 0.1
) -> torch.Tensor:
    g_z = (-data(env).projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
    tilt = torch.acos(g_z)
    return ((tilt - soft_rad).clamp(min=0.0) / scale).square()


def update_stop_state(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    dt = self._dt if isinstance(self._dt, (float, int)) else self._dt[ids]
    d = data(self._env)
    q = d.joint_pos
    quat = d.root_link_quat_w
    pitch = torch.asin(
        (2 * (quat[:, 0] * quat[:, 2] - quat[:, 3] * quat[:, 1])).clamp(-1, 1)
    )
    joint_names = self._env.scene["robot"].joint_names
    wheel_ids = [joint_names.index(n) for n in WHEEL_JOINTS]
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    leg_ids = [joint_names.index(n) for n in PASSIVE_LEG_JOINTS]
    angle = q[:, wheel_ids] + q[:, sh_ids] + q[:, leg_ids] + pitch[:, None]
    initial = self.initializing[ids]
    delta = wrap_to_pi(angle[ids] - self.wheel_previous[ids]).mean(dim=1)
    near_zero = (
        self._command[ids].abs() <= self._command.new_tensor([0.02, 0.02, 0.03])
    ).all(dim=1)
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
        self.wheel_error[ids] = self.wheel_error[ids].clamp(
            -self.cfg.wheel_error_clip_m, self.cfg.wheel_error_clip_m
        )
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


def resample_flat_command(self, env_ids):
    if len(env_ids) == 0:
        return
    for i, bounds in enumerate(
        (self.cfg.lin_vel_x, self.cfg.lin_vel_y, self.cfg.ang_vel_z)
    ):
        self.target[env_ids, i] = torch.empty(
            len(env_ids), device=self.device
        ).uniform_(*bounds)
    straight = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_straight_envs
    standing = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_standing_envs
    self.target[env_ids[straight], 1:] = 0.0
    low = ~standing & (
        torch.rand(len(env_ids), device=self.device) < self.cfg.low_speed_prob
    )
    if low.any():
        l_ids = env_ids[low]
        self.target[l_ids, 0] = torch.empty(len(l_ids), device=self.device).uniform_(
            *self.cfg.low_speed_range
        )
        self.target[l_ids, 1:] = 0.0
    self.target[env_ids[standing]] = 0.0
