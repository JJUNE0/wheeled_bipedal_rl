"""Physical rear-leg bipedal rising and stationary standing MDP for Unitree Go2.

Ported from Wolf's bipedal standing task (`wolf/tasks/manager_based/locomotion/bipedal`)
to mjlab (MuJoCo Warp) and adapted for Go2 rear-leg support (nose +X up, pitch ~ -88 deg):
- Commanded 4-leg -> 2-leg physical rise via URDF/MJCF-derived reference pose table
  (`ReferenceJointPositionAction`) without ever modifying root pose/velocity at runtime.
- Reset-time pose curriculum (40% upright, 20% intermediate rise, 40% quadruped;
  0%/0%/100% in canonical evaluation/play).
- Nonsingular lateral-Y horizontal frame (`heading_velocity`) avoiding pitch -90 deg
  Euler yaw gimbal lock.
- Whole-body link-mass COM balance over rear support feet, true foot-sphere support vs
  non-foot shin/knee/hip/base contact penalties, zero-velocity drift suppression, and
  front-arm symmetry/tuck regularization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz

from .robot_cfg import DEFAULT_JOINT_POS, FOOT_GEOMS, FOOT_RADIUS, JOINTS


def stand_term(env) -> "RearStandCommand":
    return env.command_manager.get_term("stand")


def _foot_geom_ids(robot) -> list[int]:
    if not hasattr(robot, "_go2_foot_geom_ids"):
        robot._go2_foot_geom_ids = [robot.geom_names.index(name) for name in FOOT_GEOMS]
    return robot._go2_foot_geom_ids


def _foot_sensor_perm(env) -> list[int]:
    """Map ContactSensor('feet') primary-slot order (MJCF order FL,FR,RL,RR) -> FOOT_GEOMS (RL,RR,FL,FR)."""
    sensor = env.scene["feet"]
    if not hasattr(sensor, "_go2_foot_perm"):
        seen: list[str] = []
        for slot in sensor._slots:
            if slot.primary_name not in seen:
                seen.append(slot.primary_name)
        sensor._go2_foot_perm = [seen.index(name) for name in FOOT_GEOMS]
    return sensor._go2_foot_perm


def _actuator_joint_perm(robot) -> list[int]:
    """Map robot.actuator_names order -> canonical JOINTS order."""
    if not hasattr(robot, "_go2_actuator_perm"):
        act_names = list(robot.actuator_names)
        robot._go2_actuator_perm = [act_names.index(name) for name in JOINTS]
    return robot._go2_actuator_perm


def _joint_ids(robot) -> list[int]:
    if not hasattr(robot, "_go2_ordered_joint_ids"):
        robot._go2_ordered_joint_ids = [robot.joint_names.index(name) for name in JOINTS]
    return robot._go2_ordered_joint_ids


def _home_joints(env) -> torch.Tensor:
    if not hasattr(env, "_go2_home_joints"):
        vals = [DEFAULT_JOINT_POS[name] for name in JOINTS]
        env._go2_home_joints = torch.tensor(vals, dtype=torch.float32, device=env.device)
    return env._go2_home_joints


def feet_pos_w(env) -> torch.Tensor:
    """World-frame positions of (RL, RR, FL, FR) foot sphere centers. Shape (N, 4, 3)."""
    robot = env.scene["robot"]
    return robot.data.geom_pos_w[:, _foot_geom_ids(robot)]


def feet_vel_w(env) -> torch.Tensor:
    """World-frame linear velocities of (RL, RR, FL, FR) foot spheres. Shape (N, 4, 3)."""
    robot = env.scene["robot"]
    return robot.data.geom_lin_vel_w[:, _foot_geom_ids(robot)]


def _sensor_forces(env, sensor_name: str, history: bool = True) -> torch.Tensor:
    sensed = env.scene[sensor_name].data
    if history and sensed.force_history is not None:
        return sensed.force_history.norm(dim=-1).amax(dim=-1)
    return sensed.force.norm(dim=-1)


def contacts(env, threshold: float = 5.0) -> torch.Tensor:
    """Boolean ground contact mask for (RL, RR, FL, FR) foot spheres. Shape (N, 4)."""
    forces = _sensor_forces(env, "feet", history=True)[:, _foot_sensor_perm(env)]
    return forces > threshold


def foot_forces(env) -> torch.Tensor:
    """Instantaneous contact force magnitudes (N) for (RL, RR, FL, FR). Shape (N, 4)."""
    return _sensor_forces(env, "feet", history=False)[:, _foot_sensor_perm(env)]


def nonfoot_contacts(env, threshold: float = 5.0) -> torch.Tensor:
    """Boolean ground contact mask for all non-foot collision geoms (base/hip/thigh/calf-shin)."""
    return _sensor_forces(env, "nonfoot", history=True) > threshold


def height(env) -> torch.Tensor:
    """Root height above local terrain origin (m). Shape (N,)."""
    return env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def whole_body_com_w(env) -> torch.Tensor:
    """Exact mass-weighted whole-robot center of mass in world frame. Shape (N, 3)."""
    robot = env.scene["robot"]
    body_ids = robot.indexing.body_ids
    masses = env.sim.model.body_mass[:, body_ids]
    total_mass = masses.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return (robot.data.body_com_pos_w * masses[:, :, None]).sum(dim=1) / total_mass


def heading_velocity(env) -> torch.Tensor:
    """Construct nonsingular horizontal (v_forward, v_lateral, omega_world_z) from body +Y.

    When Go2 pitches -88 deg onto its rear legs, Euler yaw approaches gimbal lock, whereas
    body lateral +Y remains horizontal and well-conditioned at every pitch angle.
    """
    robot = env.scene["robot"]
    lateral = torch.zeros((env.num_envs, 3), device=env.device)
    lateral[:, 1] = 1.0
    y = quat_apply(robot.data.root_link_quat_w, lateral)[:, :2]
    y = y / y.norm(dim=-1, keepdim=True).clamp_min(0.1)
    x = torch.stack((y[:, 1], -y[:, 0]), dim=-1)
    vel_w = robot.data.root_link_lin_vel_w
    return torch.stack(
        (
            (vel_w[:, :2] * x).sum(dim=-1),
            (vel_w[:, :2] * y).sum(dim=-1),
            robot.data.root_link_ang_vel_w[:, 2],
        ),
        dim=-1,
    )


def is_upright(env) -> torch.Tensor:
    """Physical rear-leg upright check: torso vertical (-X_b down), front feet high & clear, rear supporting."""
    robot = env.scene["robot"]
    f_pos = feet_pos_w(env)
    front_h = f_pos[:, 2:, 2] - env.scene.env_origins[:, None, 2] - FOOT_RADIUS
    c = contacts(env)
    return (
        (robot.data.projected_gravity_b[:, 0] < -0.90)
        & (height(env) > 0.40)
        & (front_h > 0.20).all(dim=-1)
        & (~c[:, 2:].any(dim=-1))
        & c[:, :2].any(dim=-1)
    )


def standing_support(env) -> torch.Tensor:
    """Soft upright support weight in [0, 1] used to gate velocity/yaw stabilization smoothly."""
    c = contacts(env)
    g_x = env.scene["robot"].data.projected_gravity_b[:, 0]
    tilt = ((-g_x - 0.65) / 0.27).clamp(0.0, 1.0)
    return tilt * c[:, :2].any(dim=-1).float() * (~c[:, 2:].any(dim=-1)).float() * (height(env) > 0.36).float()


class RearStandCommand(CommandTerm):
    """Command schedule for quadruped hold -> physical rear-leg rise -> stationary upright stand."""

    cfg: "RearStandCommandCfg"

    def __init__(self, cfg: "RearStandCommandCfg", env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.joint_ids = _joint_ids(self.robot)
        self.table = torch.tensor(cfg.reference_joints, dtype=torch.float32, device=self.device)
        self.heights = torch.tensor(cfg.reference_heights, dtype=torch.float32, device=self.device)
        self.pitches = torch.tensor(cfg.reference_pitches, dtype=torch.float32, device=self.device)

        self.progress = torch.zeros(self.num_envs, device=self.device)
        self.start_progress = torch.zeros_like(self.progress)
        self.elapsed = torch.zeros_like(self.progress)
        self.delay = torch.zeros_like(self.progress)
        self.sit_time = torch.full_like(self.progress, 1.0e9)
        self.restand_time = torch.full_like(self.progress, 1.0e9)
        self.will_sit = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.will_restand = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.requested_mode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.mode_active = torch.zeros_like(self.requested_mode)
        self.ready_time = torch.zeros_like(self.progress)
        self.ever_ready = torch.zeros_like(self.requested_mode)
        self.ever_stood = torch.zeros_like(self.requested_mode)
        self.ever_landed_after_stand = torch.zeros_like(self.requested_mode)
        self.ever_restood = torch.zeros_like(self.requested_mode)
        self.external = torch.zeros_like(self.requested_mode)
        self._dt: float | torch.Tensor = 0.0

        for key in (
            "upright_fraction",
            "both_rear_fraction",
            "rear_only_fraction",
            "ready",
            "landed_after_stand",
            "restood",
            "height_error",
            "planar_speed",
            "yaw_rate",
        ):
            self.metrics[key] = torch.zeros_like(self.progress)

    @property
    def command(self) -> torch.Tensor:
        return torch.stack(
            (
                self.mode_active.float(),
                self.progress,
                self.ever_ready.float(),
                self.reference_height(),
            ),
            dim=-1,
        )

    def _interp_1d(self, values: torch.Tensor, progress: torch.Tensor | None = None) -> torch.Tensor:
        p = (self.progress if progress is None else progress).clamp(0.0, 1.0)
        coord = p * (len(values) - 1)
        idx = coord.long().clamp(0, len(values) - 2)
        mix = coord - idx.float()
        return values[idx] * (1.0 - mix) + values[idx + 1] * mix

    def reference(self, progress: torch.Tensor | None = None) -> torch.Tensor:
        p = (self.progress if progress is None else progress).clamp(0.0, 1.0)
        coord = p * (len(self.table) - 1)
        idx = coord.long().clamp(0, len(self.table) - 2)
        mix = (coord - idx.float())[:, None]
        return self.table[idx] * (1.0 - mix) + self.table[idx + 1] * mix

    def reference_height(self, progress: torch.Tensor | None = None) -> torch.Tensor:
        return self._interp_1d(self.heights, progress)

    def reference_pitch(self, progress: torch.Tensor | None = None) -> torch.Tensor:
        return self._interp_1d(self.pitches, progress)

    def compute(self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        self._dt = dt
        super().compute(dt, env_ids)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        reset_p = getattr(self._env, "_biped_reset_progress", None)
        if reset_p is None:
            self.start_progress[env_ids] = 0.0
        else:
            self.start_progress[env_ids] = reset_p[env_ids]
        self.progress[env_ids] = self.start_progress[env_ids]
        self.elapsed[env_ids] = 0.0
        self.requested_mode[env_ids] = torch.rand(n, device=self.device) > self.cfg.quadruped_fraction
        self.requested_mode[env_ids] |= self.start_progress[env_ids] > 0.0
        sampled_delay = torch.empty(n, device=self.device).uniform_(*self.cfg.mode_delay)
        self.delay[env_ids] = torch.where(self.start_progress[env_ids] > 0.0, 0.0, sampled_delay)

        # Schedule bidirectional stand -> sit-down (2->4 legs) -> re-stand (4->2 legs) transitions.
        will_sit = self.requested_mode[env_ids] & (torch.rand(n, device=self.device) < self.cfg.sit_fraction)
        stand_hold = torch.empty(n, device=self.device).uniform_(*self.cfg.stand_hold_before_sit)
        rise_needed = (1.0 - self.start_progress[env_ids]) * self.cfg.rise_time
        sit_t = self.delay[env_ids] + rise_needed + stand_hold
        self.will_sit[env_ids] = will_sit
        self.sit_time[env_ids] = torch.where(will_sit, sit_t, torch.full_like(sit_t, 1.0e9))

        will_restand = will_sit & (torch.rand(n, device=self.device) < self.cfg.restand_fraction)
        quad_hold = torch.empty(n, device=self.device).uniform_(*self.cfg.quad_hold_before_restand)
        restand_t = sit_t + self.cfg.rise_time + quad_hold
        self.will_restand[env_ids] = will_restand
        self.restand_time[env_ids] = torch.where(will_restand, restand_t, torch.full_like(restand_t, 1.0e9))

        self.ready_time[env_ids] = 0.0
        self.ever_ready[env_ids] = False
        self.ever_stood[env_ids] = False
        self.ever_landed_after_stand[env_ids] = False
        self.ever_restood[env_ids] = False
        self.external[env_ids] = False
        self.mode_active[env_ids] = self.requested_mode[env_ids] & (self.delay[env_ids] <= 0.0)

    def set_command(self, env_ids, stand: bool = True) -> None:
        """Runtime mode interface: switches quadruped <-> rear-stand without touching root state."""
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.external[ids] = True
        self.will_sit[ids] = False
        self.will_restand[ids] = False
        self.requested_mode[ids] = bool(stand)
        self.start_progress[ids] = self.progress[ids]
        self.delay[ids] = self.elapsed[ids]
        if not stand:
            self.ready_time[ids] = 0.0
            self.ever_ready[ids] = False
        prev_dt = self._dt
        self._dt = 0.0
        try:
            self._update_command(ids)
        finally:
            self._dt = prev_dt

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        dt = self._dt if isinstance(self._dt, (float, int)) else self._dt[ids]
        self.elapsed[ids] = self.elapsed[ids] + dt

        first_stand = self.requested_mode[ids] & (self.elapsed[ids] >= self.delay[ids])
        in_sit = (~self.external[ids]) & self.will_sit[ids] & (self.elapsed[ids] >= self.sit_time[ids])
        in_restand = (~self.external[ids]) & self.will_restand[ids] & (self.elapsed[ids] >= self.restand_time[ids])
        self.mode_active[ids] = (first_stand & (~in_sit)) | in_restand

        direction = torch.where(self.mode_active[ids], 1.0, -1.0)
        self.progress[ids] = (self.progress[ids] + direction * dt / self.cfg.rise_time).clamp(0.0, 1.0)

        c = contacts(self._env)[ids]
        nf = nonfoot_contacts(self._env, self.cfg.nonfoot_contact_threshold)[ids].any(dim=-1)
        up = is_upright(self._env)[ids]
        supported = up & c[:, :2].all(dim=-1) & (~c[:, 2:].any(dim=-1)) & (~nf) & self.mode_active[ids] & (self.progress[ids] > 0.98)
        self.ready_time[ids] = torch.where(supported, self.ready_time[ids] + dt, 0.0)
        self.ever_ready[ids] = (self.ever_ready[ids] | (self.ready_time[ids] >= self.cfg.ready_hold_s)) & self.mode_active[ids]
        self.ever_stood[ids] = self.ever_stood[ids] | self.ever_ready[ids]

        g_z = self.robot.data.projected_gravity_b[ids, 2]
        landed_4 = (~self.mode_active[ids]) & (self.progress[ids] < 0.08) & c.all(dim=-1) & (~nf) & (g_z < -0.90)
        self.ever_landed_after_stand[ids] = self.ever_landed_after_stand[ids] | (self.ever_stood[ids] & landed_4)
        self.ever_restood[ids] = self.ever_restood[ids] | (self.ever_landed_after_stand[ids] & self.ever_ready[ids])

    def _update_metrics(self) -> None:
        if isinstance(self._dt, (float, int)) and self._dt == 0:
            return
        active = self.mode_active.float()
        stance = (self.mode_active & (self.progress > 0.98)).float()
        c = contacts(self._env)
        nf_free = ~nonfoot_contacts(self._env, self.cfg.nonfoot_contact_threshold).any(dim=-1)
        weight = 1.0 / max(int(self._env.max_episode_length), 1)

        self.metrics["upright_fraction"] += is_upright(self._env).float() * weight
        self.metrics["rear_only_fraction"] += (c[:, :2].any(dim=-1) & (~c[:, 2:].any(dim=-1)) & nf_free).float() * active * weight
        self.metrics["both_rear_fraction"] += (c[:, :2].all(dim=-1) & (~c[:, 2:].any(dim=-1)) & nf_free & is_upright(self._env)).float() * stance * weight
        self.metrics["ready"][:] = self.ever_stood.float()
        self.metrics["landed_after_stand"][:] = self.ever_landed_after_stand.float()
        self.metrics["restood"][:] = self.ever_restood.float()
        self.metrics["height_error"] += (height(self._env) - self.reference_height()).abs() * stance * weight
        hv = heading_velocity(self._env)
        self.metrics["planar_speed"] += hv[:, :2].norm(dim=-1) * stance * weight
        self.metrics["yaw_rate"] += hv[:, 2].abs() * stance * weight


@dataclass(kw_only=True)
class RearStandCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    reference_joints: list[list[float]] = field(default_factory=list)
    reference_heights: list[float] = field(default_factory=list)
    reference_pitches: list[float] = field(default_factory=list)
    mode_delay: tuple[float, float] = (0.8, 2.2)
    quadruped_fraction: float = 0.10
    rise_time: float = 2.5
    ready_hold_s: float = 0.30
    nonfoot_contact_threshold: float = 5.0
    upright_reset_fraction: float = 0.40
    transition_reset_fraction: float = 0.20
    # Bidirectional sit-down (2->4 legs) and re-stand (4->2 legs) transition curriculum.
    sit_fraction: float = 0.65
    stand_hold_before_sit: tuple[float, float] = (2.0, 4.5)
    restand_fraction: float = 0.60
    quad_hold_before_restand: tuple[float, float] = (1.5, 2.5)

    def build(self, env) -> RearStandCommand:
        if len(self.reference_joints) < 2:
            raise ValueError("RearStandCommandCfg requires at least 2 reference poses")
        return RearStandCommand(self, env)


class ReferenceJointPositionAction(JointPositionAction):
    """Add bounded policy residuals around the scheduled rise/stand reference pose."""

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        stand = stand_term(self._env)
        residual = actions.clamp(-1.0, 1.0) * self._scale
        if getattr(stand.cfg, "clap_reference", ()):
            front_scale = 1.0 - stand.clap_alpha[:, None] * (1.0 - stand.cfg.clap_front_residual)
            residual = torch.cat((residual[:, :6] * front_scale, residual[:, 6:]), dim=-1)
        desired = stand.reference() + residual
        limits = self._entity.data.soft_joint_pos_limits[:, self._target_ids]
        self._processed_actions = torch.clamp(desired, min=limits[:, :, 0], max=limits[:, :, 1])


@dataclass(kw_only=True)
class ReferenceJointPositionActionCfg(JointPositionActionCfg):
    use_default_offset: bool = False

    def build(self, env) -> ReferenceJointPositionAction:
        return ReferenceJointPositionAction(self, env)


# ---------------------------------------------------------------------------
# Reset & Domain Randomization Events
# ---------------------------------------------------------------------------


def reset_robot(
    env,
    env_ids: torch.Tensor | None,
    xy_range: tuple[float, float] = (-0.35, 0.35),
    yaw_range: tuple[float, float] = (-3.14159, 3.14159),
    joint_noise: float = 0.03,
) -> None:
    """Reset-time pose curriculum (upright / intermediate transition / quadruped)."""
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    n = len(ids)
    if n == 0:
        return

    t = stand_term(env)
    draw = torch.rand(n, device=env.device)
    p = torch.where(draw < t.cfg.upright_reset_fraction, 1.0, 0.0)
    mid_mask = (draw >= t.cfg.upright_reset_fraction) & (
        draw < t.cfg.upright_reset_fraction + t.cfg.transition_reset_fraction
    )
    if mid_mask.any():
        p[mid_mask] = torch.empty(int(mid_mask.sum()), device=env.device).uniform_(0.15, 0.95)

    if not hasattr(env, "_biped_reset_progress"):
        env._biped_reset_progress = torch.zeros(env.num_envs, device=env.device)
    env._biped_reset_progress[ids] = p

    q_ref = t.reference(p)
    z_ref = t.reference_height(p)
    pitch_ref = t.reference_pitch(p)

    robot = env.scene["robot"]
    root_state = torch.zeros((n, 13), device=env.device)
    root_state[:, :3] = env.scene.env_origins[ids]
    root_state[:, 0] += torch.empty(n, device=env.device).uniform_(*xy_range)
    root_state[:, 1] += torch.empty(n, device=env.device).uniform_(*xy_range)
    root_state[:, 2] += z_ref + 0.006

    roll = torch.empty(n, device=env.device).uniform_(-0.03, 0.03) * (p == 1.0).float()
    pitch_jitter = torch.empty(n, device=env.device).uniform_(-0.03, 0.03) * (p == 1.0).float()
    yaw = torch.empty(n, device=env.device).uniform_(*yaw_range)
    root_state[:, 3:7] = quat_from_euler_xyz(roll, pitch_ref + pitch_jitter, yaw)

    positions = robot.data.default_joint_pos[ids].clone()
    if joint_noise > 0.0:
        noise = torch.empty_like(q_ref).uniform_(-joint_noise, joint_noise)
        # Keep intermediate transition states exact to prevent foot-floor clip on steep pitch.
        noise = noise * ((p == 0.0) | (p == 1.0))[:, None].float()
        q_ref = q_ref + noise
    limits = robot.data.soft_joint_pos_limits[ids][:, t.joint_ids]
    q_ref = torch.clamp(q_ref, min=limits[:, :, 0], max=limits[:, :, 1])
    positions[:, t.joint_ids] = q_ref

    robot.write_root_state_to_sim(root_state, env_ids=ids)
    robot.write_joint_state_to_sim(positions, torch.zeros_like(positions), env_ids=ids)
    robot.set_joint_position_target(positions, env_ids=ids)


def randomize_motors(
    env,
    env_ids: torch.Tensor | None,
    kp_range: tuple[float, float] = (0.85, 1.15),
    kd_range: tuple[float, float] = (0.80, 1.20),
    min_lag: int = 0,
    max_lag: int = 6,
) -> None:
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    elif len(env_ids) == 0:
        return
    # Sample one shared communication latency (in 5 ms physics substeps) per robot env
    # so all 12 joints of a robot share the same control-pipeline delay.
    lags = torch.randint(min_lag, max_lag + 1, (len(env_ids),), device=env.device, dtype=torch.long)
    actuators = env.scene["robot"].actuators
    for motor in actuators:
        shape = motor.stiffness[env_ids].shape
        kp = torch.empty(shape, device=env.device).uniform_(math.log(kp_range[0]), math.log(kp_range[1])).exp_()
        kd = torch.empty(shape, device=env.device).uniform_(math.log(kd_range[0]), math.log(kd_range[1])).exp_()
        motor.set_gains(env_ids, motor.default_stiffness[env_ids] * kp, motor.default_damping[env_ids] * kd)
    if actuators:
        actuators[0].set_lags(lags, env_ids)


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_base_mass(
    env,
    env_ids: torch.Tensor | None,
    mass_add_range: tuple[float, float] = (-0.5, 0.8),
    inertia_scale_range: tuple[float, float] = (0.90, 1.10),
) -> None:
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    robot = env.scene["robot"]
    body_ids = robot.indexing.body_ids
    base_local = robot.body_names.index("base")
    base_id = body_ids[base_local]

    default_mass = env.sim.get_default_field("body_mass")[base_id]
    dm = torch.empty(len(env_ids), device=env.device).uniform_(*mass_add_range)
    new_mass = (default_mass + dm).clamp_min(2.0)
    env.sim.model.body_mass[env_ids, base_id] = new_mass

    default_inertia = env.sim.get_default_field("body_inertia")[body_ids]
    scale = torch.empty(len(env_ids), len(body_ids), 1, device=env.device).uniform_(*inertia_scale_range)
    scale[:, base_local, 0] *= new_mass / default_mass.clamp_min(1e-6)
    env.sim.model.body_inertia[env_ids[:, None], body_ids] = default_inertia * scale


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def obs_joint_pos_rel(env) -> torch.Tensor:
    robot = env.scene["robot"]
    jids = _joint_ids(robot)
    return (robot.data.joint_pos - robot.data.default_joint_pos)[:, jids]


def obs_joint_vel(env) -> torch.Tensor:
    robot = env.scene["robot"]
    return robot.data.joint_vel[:, _joint_ids(robot)]


def obs_base_ang_vel(env) -> torch.Tensor:
    return env.scene["robot"].data.root_link_ang_vel_b


def obs_projected_gravity(env) -> torch.Tensor:
    return env.scene["robot"].data.projected_gravity_b


def obs_last_action(env) -> torch.Tensor:
    return env.action_manager.action


def obs_stand_command(env) -> torch.Tensor:
    return stand_term(env).command


def obs_reference_error(env) -> torch.Tensor:
    robot = env.scene["robot"]
    q = robot.data.joint_pos[:, _joint_ids(robot)]
    return stand_term(env).reference() - q


def obs_base_lin_vel(env) -> torch.Tensor:
    return env.scene["robot"].data.root_link_lin_vel_b


def obs_heading_velocity(env) -> torch.Tensor:
    return heading_velocity(env)


def obs_height_info(env) -> torch.Tensor:
    h = height(env)
    ref_h = stand_term(env).reference_height()
    return torch.stack((h, h - ref_h), dim=-1)


def obs_com_balance_offset(env) -> torch.Tensor:
    com_xy = whole_body_com_w(env)[:, :2]
    rear_center_xy = feet_pos_w(env)[:, :2, :2].mean(dim=1)
    return com_xy - rear_center_xy


def obs_contacts_privileged(env) -> torch.Tensor:
    c = contacts(env).float()
    f = (foot_forces(env) / 150.0).clamp(0.0, 2.0)
    nf = nonfoot_contacts(env).any(dim=-1, keepdim=True).float()
    return torch.cat((c, f, nf), dim=-1)


def obs_joint_torques(env) -> torch.Tensor:
    robot = env.scene["robot"]
    return robot.data.actuator_force[:, _actuator_joint_perm(robot)]


# ---------------------------------------------------------------------------
# Rewards (Wolf bipedal stand + height rewards adapted to Go2 rear-leg stand)
# ---------------------------------------------------------------------------


def posture_reward(env, std: float = 0.40) -> torch.Tensor:
    """Scheduled gravity orientation tracking from quadruped (0 deg) to rear stand (-88 deg)."""
    pitch = stand_term(env).reference_pitch()
    # R_y(pitch)^T @ [0, 0, -1] = [sin(pitch), 0, -cos(pitch)]
    target_g = torch.stack((pitch.sin(), torch.zeros_like(pitch), -pitch.cos()), dim=-1)
    err_sq = (env.scene["robot"].data.projected_gravity_b - target_g).square().sum(dim=-1)
    return torch.exp(-err_sq / (std * std))


def upright_reward(env) -> torch.Tensor:
    return is_upright(env).float() * stand_term(env).mode_active.float()


def height_tracking(env, std: float = 0.07) -> torch.Tensor:
    err = height(env) - stand_term(env).reference_height()
    return torch.exp(-(err * err) / (std * std))


def height_error_l1(env) -> torch.Tensor:
    t = stand_term(env)
    stance = (t.mode_active & (t.progress > 0.98)).float()
    return (height(env) - t.reference_height()).abs() * stance


def nominal_quadruped_hold(env, std: float = 0.15) -> torch.Tensor:
    """Hold nominal 4-leg stance cleanly before stand mode activates and after lowering back to 4 legs."""
    t = stand_term(env)
    robot = env.scene["robot"]
    q = robot.data.joint_pos[:, t.joint_ids]
    err = (q - _home_joints(env)[None, :]).square().mean(dim=-1)
    quad_settled = (~t.mode_active) & (t.progress < 0.08)
    return torch.exp(-err / (std * std)) * quad_settled.float()


def quadruped_landed_support(env) -> torch.Tensor:
    """Reward clean 4-foot ground contact with level torso and zero belly/shin hit in quadruped mode."""
    t = stand_term(env)
    c = contacts(env)
    nf = nonfoot_contacts(env, t.cfg.nonfoot_contact_threshold).any(dim=-1)
    level = env.scene["robot"].data.projected_gravity_b[:, 2] < -0.90
    quad_settled = (~t.mode_active) & (t.progress < 0.08)
    return (c.all(dim=-1) & (~nf) & level & quad_settled).float()


def support_balance(env, std: float = 0.08) -> torch.Tensor:
    """Align actual link-mass whole-body COM horizontally over the rear support feet midpoint."""
    t = stand_term(env)
    com_xy = whole_body_com_w(env)[:, :2]
    rear_center_xy = feet_pos_w(env)[:, :2, :2].mean(dim=1)
    err_sq = (com_xy - rear_center_xy).square().sum(dim=-1)
    return torch.exp(-err_sq / (std * std)) * (t.progress > 0.65).float()


def both_rear_support(env) -> torch.Tensor:
    """Reward standing cleanly on BOTH rear foot spheres with zero front or non-foot contact."""
    t = stand_term(env)
    c = contacts(env)
    nf = nonfoot_contacts(env, t.cfg.nonfoot_contact_threshold).any(dim=-1)
    supported = c[:, :2].all(dim=-1) & (~c[:, 2:].any(dim=-1)) & (~nf) & is_upright(env)
    return supported.float() * t.mode_active.float() * (t.progress > 0.95).float()


def missing_rear_support(env) -> torch.Tensor:
    """Penalize lifting either rear foot once the rise completes (prevents hopping)."""
    t = stand_term(env)
    missing = ~contacts(env)[:, :2].all(dim=-1)
    return missing.float() * t.mode_active.float() * (t.progress > 0.98).float()


def front_clearance(env, max_clearance: float = 0.35) -> torch.Tensor:
    """Reward true vertical clearance of both front feet during and after rising."""
    t = stand_term(env)
    front_h = feet_pos_w(env)[:, 2:, 2] - env.scene.env_origins[:, None, 2] - FOOT_RADIUS
    clearance = front_h.min(dim=-1).values.clamp(0.0, max_clearance) / max_clearance
    no_front_contact = ~contacts(env)[:, 2:].any(dim=-1)
    return clearance * t.mode_active.float() * (t.progress > 0.55).float() * no_front_contact.float()


def front_contact_penalty(env) -> torch.Tensor:
    t = stand_term(env)
    return contacts(env)[:, 2:].float().sum(dim=-1) * t.mode_active.float() * (t.progress > 0.55).float()


def nonfoot_contact_penalty(env, threshold: float = 5.0, progress_threshold: float = 0.45) -> torch.Tensor:
    """Penalize resting on rear calves/shins, thighs, hips, or base during rise, stand, or sit-down."""
    t = stand_term(env)
    nf = nonfoot_contacts(env, threshold).float().sum(dim=-1)
    active_rise_or_stand = t.mode_active & (t.progress > progress_threshold)
    active_sit_or_land = ~t.mode_active
    return nf * (active_rise_or_stand | active_sit_or_land).float()


def zero_velocity_tracking(env, std: float = 0.10) -> torch.Tensor:
    """Stationary planar hold reward in the nonsingular horizontal frame."""
    t = stand_term(env)
    hv = heading_velocity(env)
    score = torch.exp(-hv[:, :2].square().sum(dim=-1) / (std * std))
    return score * standing_support(env) * t.mode_active.float()


def zero_yaw_tracking(env, std: float = 0.25) -> torch.Tensor:
    """Stationary world-Z yaw hold reward."""
    t = stand_term(env)
    hv = heading_velocity(env)
    score = torch.exp(-(hv[:, 2].square()) / (std * std))
    return score * standing_support(env) * t.mode_active.float()


def stance_reference(env, std: float = 0.35) -> torch.Tensor:
    """Keep rear supporting legs near natural symmetric standing geometry."""
    t = stand_term(env)
    q_rear = env.scene["robot"].data.joint_pos[:, t.joint_ids[6:]]
    ref_rear = t.reference()[:, 6:]
    err = (q_rear - ref_rear).square().mean(dim=-1)
    stance = (t.mode_active & (t.progress > 0.95)).float()
    return torch.exp(-err / (std * std)) * stance * both_rear_support(env)


def arms_deviation(env) -> torch.Tensor:
    """Regularize lifted front legs toward their symmetric chest-tucked reference pose."""
    t = stand_term(env)
    q_front = env.scene["robot"].data.joint_pos[:, t.joint_ids[:6]]
    ref_front = t.reference()[:, :6]
    return (q_front - ref_front).square().sum(dim=-1) * t.progress


def feet_slide(env) -> torch.Tensor:
    """Penalize planar tangential sliding of any contacting foot sphere."""
    v_xy = feet_vel_w(env)[:, :, :2].norm(dim=-1)
    return (v_xy * contacts(env).float()).sum(dim=-1)


def angular_quiet(env) -> torch.Tensor:
    """Damp torso angular oscillation once upright standing is latched."""
    t = stand_term(env)
    ang_sq = env.scene["robot"].data.root_link_ang_vel_w.square().sum(dim=-1)
    return ang_sq * t.ever_ready.float() * t.mode_active.float()


def vertical_velocity_penalty(env) -> torch.Tensor:
    vz_sq = env.scene["robot"].data.root_link_lin_vel_w[:, 2].square()
    t = stand_term(env)
    damping_phase = (t.ever_ready & t.mode_active) | ((~t.mode_active) & (t.progress > 0.02))
    weight = torch.where(damping_phase, 1.0, 0.25)
    return vz_sq * weight


# ---------------------------------------------------------------------------
# Terminations
# ---------------------------------------------------------------------------


def base_illegal_contact(env, threshold: float = 5.0) -> torch.Tensor:
    return (_sensor_forces(env, "base", history=True) > threshold).any(dim=-1)


def fall(env) -> torch.Tensor:
    """Terminate on belly collapse, excessive roll, nose-dive, or tipping backward past vertical."""
    g = env.scene["robot"].data.projected_gravity_b
    t = stand_term(env)
    h = height(env)
    # At quadruped pitch=0: g=(0,0,-1); at rear-stand pitch=-88 deg: g=(-0.999,0,-0.035).
    # Tipping over backward onto the spine makes pitch < -110 deg -> g_z = -cos(pitch) > +0.35.
    tipped_backward = g[:, 2] > 0.35
    rolled_sideways = g[:, 1].abs() > 0.80
    nose_dived = g[:, 0] > 0.45
    collapsed_low = h < 0.18
    dropped_from_stand = t.ever_ready & t.mode_active & (t.progress > 0.98) & ((g[:, 0] > -0.50) | (h < 0.32))
    return collapsed_low | rolled_sideways | tipped_backward | nose_dived | dropped_from_stand
