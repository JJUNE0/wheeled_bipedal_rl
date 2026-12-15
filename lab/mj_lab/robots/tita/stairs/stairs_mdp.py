"""TRAINING_SIM: stair runway terrain, perceptive scan, curriculum, and hop/pitch rewards."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np
import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.utils.color import brand_ramp, darken_rgba
from mjlab.utils.lab_api.math import euler_xyz_from_quat, wrap_to_pi

from ..common import mdp
from ..common.robot_cfg import JOINTS

_STAIR_BLUE = (0.20, 0.45, 0.95)
_WHEEL_RADIUS = 0.0925


@dataclass(kw_only=True)
class StairVelocityCommandCfg(mdp.VelocityCommandCfg):
    """Sim-to-real joystick velocity envelope with climb-biased forward sampling."""

    climb_lin_vel_x: tuple[float, float] = (0.55, 0.85)

    def build(self, env):
        cmd = super().build(env)
        return StairVelocityCommand(self, env) if type(cmd) is mdp.VelocityCommand else cmd


class StairVelocityCommand(mdp.VelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if len(env_ids) == 0:
            return
        moving = self.target[env_ids, 0].abs() > 1e-6
        if moving.any():
            m_ids = env_ids[moving]
            self.target[m_ids, 0] = torch.empty(len(m_ids), device=self.device).uniform_(*self.cfg.climb_lin_vel_x)


@dataclass
class StairScanPatternCfg:
    """Yaw-aligned 2-track wheel-line scan (-0.15m..+0.60m at 5cm spacing, 32 rays)."""

    x_points: tuple[float, ...] = tuple(round(-0.15 + 0.05 * i, 4) for i in range(16))
    y_points: tuple[float, ...] = (-0.28, 0.28)
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)

    def generate_rays(self, mj_model: mujoco.MjModel | None, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        del mj_model
        xs = torch.tensor(self.x_points, device=device, dtype=torch.float32)
        ys = torch.tensor(self.y_points, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        num_rays = grid_x.numel()
        offsets = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
        offsets[:, 0] = grid_x.reshape(-1)
        offsets[:, 1] = grid_y.reshape(-1)
        direction = torch.tensor(self.direction, device=device, dtype=torch.float32)
        direction = direction / direction.norm()
        return offsets, direction.unsqueeze(0).expand(num_rays, 3).clone()


@dataclass(kw_only=True)
class BoxLinearStairsTerrainCfg(SubTerrainCfg):
    """Unidirectional ascending staircase: flat approach -> solid steps -> top landing."""

    step_height_range: tuple[float, float] = (0.02, 0.16)
    step_width_range: tuple[float, float] = (0.34, 0.40)
    num_steps: int = 9
    approach_length: float = 3.0
    spawn_x: float = 1.6
    base_thickness: float = 0.40
    wall_width: float = 0.15
    wall_height: float = 0.50

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        geometries: list[TerrainGeometry] = []
        length_x, width_y = self.size

        step_h = self.step_height_range[0] + difficulty * (self.step_height_range[1] - self.step_height_range[0])
        if self.step_width_range[0] == self.step_width_range[1]:
            step_w = self.step_width_range[0]
        else:
            step_w = float(rng.uniform(self.step_width_range[0], self.step_width_range[1]))

        inner_y = width_y - 2.0 * self.wall_width
        flat_rgba = darken_rgba(brand_ramp(_STAIR_BLUE, 0.0), 0.85)

        # Solid flat approach pad (top surface flush at z = 0).
        approach = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.approach_length / 2.0, inner_y / 2.0, self.base_thickness / 2.0),
            pos=(self.approach_length / 2.0, width_y / 2.0, -self.base_thickness / 2.0),
        )
        geometries.append(TerrainGeometry(geom=approach, color=flat_rgba))

        # Ascending solid step blocks extending from -base_thickness up to (k + 1) * step_h.
        x_cursor = self.approach_length
        for k in range(self.num_steps):
            if x_cursor + step_w > length_x - 1.0:
                break
            top_z = (k + 1) * step_h
            total_h = top_z + self.base_thickness
            z_center = (top_z - self.base_thickness) / 2.0
            rgba = brand_ramp(_STAIR_BLUE, (k + 1) / max(self.num_steps, 1))
            step_box = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(step_w / 2.0, inner_y / 2.0, total_h / 2.0),
                pos=(x_cursor + step_w / 2.0, width_y / 2.0, z_center),
            )
            geometries.append(TerrainGeometry(geom=step_box, color=rgba))
            x_cursor += step_w

        # Top flat landing platform.
        landing_len = max(0.5, length_x - x_cursor)
        top_z = self.num_steps * step_h
        landing_h = top_z + self.base_thickness
        landing = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(landing_len / 2.0, inner_y / 2.0, landing_h / 2.0),
            pos=(x_cursor + landing_len / 2.0, width_y / 2.0, (top_z - self.base_thickness) / 2.0),
        )
        geometries.append(TerrainGeometry(geom=landing, color=brand_ramp(_STAIR_BLUE, 1.0)))

        # Side guardrails and backstop so rollouts stay inside their lane.
        guard_top = top_z + self.wall_height
        guard_h = guard_top + self.base_thickness
        guard_z = (guard_top - self.base_thickness) / 2.0
        wall_rgba = (0.25, 0.28, 0.32, 1.0)
        for y_center in (self.wall_width / 2.0, width_y - self.wall_width / 2.0):
            wall = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(length_x / 2.0, self.wall_width / 2.0, guard_h / 2.0),
                pos=(length_x / 2.0, y_center, guard_z),
            )
            geometries.append(TerrainGeometry(geom=wall, color=wall_rgba))
        back_wall = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.wall_width / 2.0, inner_y / 2.0, (self.wall_height + self.base_thickness) / 2.0),
            pos=(self.wall_width / 2.0, width_y / 2.0, (self.wall_height - self.base_thickness) / 2.0),
        )
        geometries.append(TerrainGeometry(geom=back_wall, color=wall_rgba))

        origin = np.array([self.spawn_x, width_y / 2.0, 0.0], dtype=np.float64)
        return TerrainOutput(origin=origin, geometries=geometries)


def _scan_hit_z(env, sensor_name: str = "terrain_scan") -> tuple[torch.Tensor, torch.Tensor]:
    """Return (frame_z [B, 1], hit_z [B, N]) with misses clamped conservatively."""
    sensor: RayCastSensor = env.scene[sensor_name]
    raw = sensor.data
    b = raw.distances.shape[0]
    frame_z = raw.frame_pos_w[:, 0, 2:3]
    hit_z = raw.hit_pos_w[..., 2].reshape(b, -1)
    miss = raw.distances.reshape(b, -1) < 0
    fallback = frame_z - sensor.cfg.max_distance
    return frame_z, torch.where(miss, fallback.expand_as(hit_z), hit_z)


def stair_observation(
    env,
    kind: str,
    critic: bool = False,
    sensor_name: str = "terrain_scan",
    nominal_height: float = 0.385,
) -> torch.Tensor:
    if kind == "terrain_scan":
        frame_z, hit_z = _scan_hit_z(env, sensor_name)
        # Positive when terrain drops below nominal standing plane; negative on upcoming steps.
        return frame_z - hit_z - nominal_height
    if kind == "wheel_clearance":
        sensor: TerrainHeightSensor = env.scene[sensor_name]
        return (sensor.data.heights - _WHEEL_RADIUS).clamp(-0.2, 1.0)
    if kind == "foot_contact":
        sensor_c: ContactSensor = env.scene[sensor_name]
        return (sensor_c.data.force.norm(dim=-1) > 5.0).float()
    if kind == "foot_air_time":
        sensor_c = env.scene[sensor_name]
        return sensor_c.data.current_air_time.clamp(0.0, 2.0)
    if kind == "foot_contact_forces":
        sensor_c = env.scene[sensor_name]
        forces = sensor_c.data.force.reshape(env.num_envs, -1)
        return torch.sign(forces) * torch.log1p(forces.abs())
    return mdp.observation(env, kind=kind, critic=critic)


def _horizontal_forward_speed(env) -> torch.Tensor:
    d = mdp.data(env)
    yaw = d.heading_w
    return yaw.cos() * d.root_link_lin_vel_w[:, 0] + yaw.sin() * d.root_link_lin_vel_w[:, 1]


def _wheel_contacts(env, threshold: float = 5.0) -> torch.Tensor:
    return env.scene["feet"].data.force.norm(dim=-1) > threshold


def _step_ahead_height(env, sensor_name: str = "terrain_scan") -> torch.Tensor:
    """Height rise (m) within the immediate lookahead window [-0.15m, +0.50m]."""
    _, hit_z = _scan_hit_z(env, sensor_name)
    # Pattern is [2, 16] with x = -0.15 .. +0.60 at 0.05m spacing; indices 0..14 span [-0.15, +0.55].
    grid = hit_z.reshape(env.num_envs, 2, 16)[:, :, :15]
    under = grid[:, :, :4].amin(dim=(1, 2))
    ahead = grid[:, :, 4:].amax(dim=(1, 2))
    return (ahead - under).clamp(min=0.0, max=0.30)


def track_horiz_vel_exp(env, std: float = 0.25) -> torch.Tensor:
    d, v, up = mdp.data(env), mdp.velocity(env), mdp.upright(env)
    vx_h = _horizontal_forward_speed(env)
    yaw = d.heading_w
    vy_h = -yaw.sin() * d.root_link_lin_vel_w[:, 0] + yaw.cos() * d.root_link_lin_vel_w[:, 1]
    err_sq = (v.command[:, 0] - vx_h).square() + (v.command[:, 1] - vy_h).square()
    return torch.exp(-err_sq / (std * std)) * up


def forward_stair_progress(env) -> torch.Tensor:
    """Eliminate stopping before tall risers: linear credit up to commanded forward speed."""
    v, up = mdp.velocity(env), mdp.upright(env)
    cmd_vx = v.command[:, 0]
    moving = cmd_vx > 0.05
    vx_h = _horizontal_forward_speed(env)
    ratio = (vx_h / cmd_vx.clamp_min(0.1)).clamp(-0.5, 1.1)
    return torch.where(moving, ratio * up, torch.zeros_like(ratio))


def lane_and_heading_hold(env) -> torch.Tensor:
    """Keep yaw perpendicular to stair risers (+x) when straight, and centered in lane."""
    d, v, up = mdp.data(env), mdp.velocity(env), mdp.upright(env)
    yaw_err = wrap_to_pi(d.heading_w).abs()
    y_err = (d.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]).abs()
    straight = v.command[:, 2].abs() < 0.03
    yaw_term = torch.where(straight, torch.exp(-6.0 * yaw_err), torch.ones_like(yaw_err))
    return (yaw_term * 0.7 + torch.exp(-3.0 * y_err) * 0.3) * up


def sync_foot_contact_penalty(env) -> torch.Tensor:
    """Penalize single-leg support so both wheels leave and touch the stairs together."""
    contacts = _wheel_contacts(env).float()
    return (contacts[:, 0] - contacts[:, 1]).abs() * mdp.upright(env)


def bilateral_leg_symmetry(env) -> torch.Tensor:
    """Penalize left-right leg angle and velocity asymmetry (enforce bunny-hop symmetry)."""
    d = mdp.data(env)
    ids = [env.scene["robot"].joint_names.index(n) for n in JOINTS]
    q = d.joint_pos[:, ids]
    qd = d.joint_vel[:, ids]
    pos_asym = (q[:, 0] + q[:, 4]).square() + (q[:, 1] - q[:, 5]).square() + (q[:, 2] - q[:, 6]).square()
    vel_asym = 0.02 * ((qd[:, 1] - qd[:, 5]).square() + (qd[:, 2] - qd[:, 6]).square())
    return (pos_asym + vel_asym) * mdp.upright(env)


def stair_jump_clearance(
    env,
    clearance_sensor: str = "wheel_height_scan",
    require_forward_vel: bool = True,
) -> torch.Tensor:
    """Reward simultaneous two-foot airborne clearance when approaching/crossing a stair step."""
    v, up = mdp.velocity(env), mdp.upright(env)
    moving = v.command[:, 0] > 0.1
    if require_forward_vel:
        moving = moving & (_horizontal_forward_speed(env) > 0.2)
    contacts = _wheel_contacts(env)
    both_airborne = (~contacts[:, 0]) & (~contacts[:, 1])
    step_rise = _step_ahead_height(env)
    near_step = step_rise > 0.012

    sensor: TerrainHeightSensor = env.scene[clearance_sensor]
    clear = (sensor.data.heights - _WHEEL_RADIUS).clamp(min=0.0)
    both_clear = torch.minimum(clear[:, 0], clear[:, 1])
    target_clear = (step_rise + 0.04).clamp(0.05, 0.30)  # cap only binds above 26 cm risers
    shaped = (both_clear / target_clear).clamp(0.0, 1.2)
    return torch.where(moving & both_airborne & near_step, shaped * up, torch.zeros_like(shaped))


def flat_airborne_penalty(env, clearance_sensor: str = "wheel_height_scan") -> torch.Tensor:
    """Keep smooth wheel rolling on flat pads/landings so blind policies only hop at steps."""
    step_rise = _step_ahead_height(env)
    on_flat = step_rise < 0.01
    contacts = _wheel_contacts(env)
    both_airborne = ((~contacts[:, 0]) & (~contacts[:, 1])).float()
    sensor: TerrainHeightSensor = env.scene[clearance_sensor]
    lift = (sensor.data.heights - _WHEEL_RADIUS - 0.025).clamp(min=0.0).mean(dim=1) * 10.0
    return torch.where(on_flat, (both_airborne + lift) * mdp.upright(env), torch.zeros_like(both_airborne))


def riser_horizontal_impact_l2(env, force_threshold_n: float = 25.0) -> torch.Tensor:
    """Penalize slamming wheels horizontally into vertical stair risers (anti-wheel-scrape)."""
    forces_w = env.scene["feet"].data.force
    d = mdp.data(env)
    yaw = d.heading_w
    # Project contact force along robot heading; hitting a front riser pushes backward (-x).
    fx_heading = yaw.cos().unsqueeze(1) * forces_w[:, :, 0] + yaw.sin().unsqueeze(1) * forces_w[:, :, 1]
    scrape = (-fx_heading - force_threshold_n).clamp(min=0.0)
    return (scrape / 50.0).square().sum(dim=1)


def pitch_flat_exp(env, sharpness: float = 25.0) -> torch.Tensor:
    """Sharp reward around zero pitch to suppress small oscillations that L2 ignores."""
    _, pitch, _ = euler_xyz_from_quat(mdp.data(env).root_link_quat_w)
    return torch.exp(-sharpness * pitch.square()) * mdp.upright(env)


def pitch_gravity_l2(env) -> torch.Tensor:
    return mdp.data(env).projected_gravity_b[:, 0].square() * mdp.upright(env)


def roll_gravity_l2(env) -> torch.Tensor:
    return mdp.data(env).projected_gravity_b[:, 1].square() * mdp.upright(env)


def air_wheel_speed_match_l2(env) -> torch.Tensor:
    """Match airborne wheel tangential speed (r * omega) to forward speed for pitch-jerk-free landing."""
    d = mdp.data(env)
    wheel_ids = [env.scene["robot"].joint_names.index(n) for n in (JOINTS[3], JOINTS[7])]
    wheel_v = d.joint_vel[:, wheel_ids] * _WHEEL_RADIUS
    vx_h = _horizontal_forward_speed(env).unsqueeze(1)
    airborne = (~_wheel_contacts(env)).float()
    return ((wheel_v - vx_h).square() * airborne).sum(dim=1) * mdp.upright(env)


def terrain_envelope_height_l2(env, target_height: float = 0.37, sensor_name: str = "terrain_scan",
                               command_name: str | None = None) -> torch.Tensor:
    """Track a smooth torso trajectory above the local stair slope envelope.

    With ``command_name`` the target is that pose command's (ramped) height instead of ``target_height``.
    """
    d = mdp.data(env)
    _, hit_z = _scan_hit_z(env, sensor_name)
    # Indices 0..13 cover x in [-0.15, +0.50]m across both wheel tracks -> smooth ramp reference.
    envelope_z = hit_z.reshape(env.num_envs, 2, 16)[:, :, :14].mean(dim=(1, 2))
    rel_h = d.root_link_pos_w[:, 2] - envelope_z
    if command_name is not None:
        target_height = env.command_manager.get_command(command_name)[:, 2]
    return (rel_h - target_height).square() * mdp.upright(env)


def excessive_vertical_speed_l2(env) -> torch.Tensor:
    """Allow normal jump takeoff/landing vz (~1.2 m/s) while damping violent vertical spikes."""
    vz = mdp.data(env).root_link_lin_vel_w[:, 2]
    excess = (vz.abs() - 1.3).clamp(min=0.0)
    return excess.square() * mdp.upright(env)


def bad_orientation(env, min_cos_tilt: float = 0.55) -> torch.Tensor:
    return mdp.data(env).projected_gravity_b[:, 2] > -min_cos_tilt


def stairs_terrain_levels(
    env,
    env_ids: torch.Tensor,
    promote_dx: float = 4.6,
    demote_dx: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> dict[str, torch.Tensor]:
    """Promote envs that climb past most of the staircase; demote envs that stall early."""
    asset = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    assert terrain is not None and terrain.cfg.terrain_generator is not None

    dx = asset.data.root_link_pos_w[env_ids, 0] - env.scene.env_origins[env_ids, 0]
    cmd_vx = mdp.velocity(env).target[env_ids, 0]
    move_up = dx > promote_dx
    move_down = (dx < demote_dx) & (~move_up) & (cmd_vx >= 0.40)

    if env.common_step_counter == 0:
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)

    terrain.update_env_origins(env_ids, move_up, move_down)
    levels = terrain.terrain_levels.float()
    max_rows = max(terrain.cfg.terrain_generator.num_rows - 1, 1)
    if hasattr(env, "cfg"):
        env.cfg.preview_terrain_level = max(2, int(round(float(levels.mean()))))
    low, high = next(iter(terrain.cfg.terrain_generator.sub_terrains.values())).step_height_range
    mean_step_cm = (low + (levels / max_rows) * (high - low)).mean() * 100.0
    return {
        "terrain_level_mean": levels.mean(),
        "terrain_level_max": levels.max(),
        "step_height_mean_cm": mean_step_cm,
    }


def metric_pitch_deg(env) -> torch.Tensor:
    _, pitch, _ = euler_xyz_from_quat(mdp.data(env).root_link_quat_w)
    return pitch.abs() * (180.0 / math.pi)


def metric_pitch_rate_deg_s(env) -> torch.Tensor:
    return mdp.data(env).root_link_ang_vel_b[:, 1].abs() * (180.0 / math.pi)


def metric_sync_air_fraction(env) -> torch.Tensor:
    c = _wheel_contacts(env)
    return ((~c[:, 0]) & (~c[:, 1])).float()


def metric_climbed_dx(env) -> torch.Tensor:
    return mdp.data(env).root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
