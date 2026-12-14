"""TRAINING_SIM: Flamingo Light stair terrain, terrain scan, curriculum, and hop/pitch rewards."""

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

from ...common import mdp
from ...common.robot_cfg import (
    NOMINAL_BASE_HEIGHT,
    SHOULDER_JOINTS,
    WHEEL_JOINTS,
    WHEEL_RADIUS,
    WHEEL_TRACK_HALF_Y,
)

_STAIR_BLUE = (0.20, 0.45, 0.95)
_WHEEL_CONTACT_FORCE_N = 3.0


@dataclass(kw_only=True)
class StairVelocityCommandCfg(mdp.VelocityCommandCfg):
    """Sim-to-real joystick velocity envelope with climb-biased forward sampling."""

    climb_lin_vel_x: tuple[float, float] = (0.40, 0.62)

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
    y_points: tuple[float, ...] = (-WHEEL_TRACK_HALF_Y, WHEEL_TRACK_HALF_Y)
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
    num_steps: int = 10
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

        approach = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.approach_length / 2.0, inner_y / 2.0, self.base_thickness / 2.0),
            pos=(self.approach_length / 2.0, width_y / 2.0, -self.base_thickness / 2.0),
        )
        geometries.append(TerrainGeometry(geom=approach, color=flat_rgba))

        x_cursor = self.approach_length
        built_steps = 0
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
            built_steps += 1

        landing_len = max(0.5, length_x - x_cursor)
        top_z = built_steps * step_h
        landing_h = top_z + self.base_thickness
        landing = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(landing_len / 2.0, inner_y / 2.0, landing_h / 2.0),
            pos=(x_cursor + landing_len / 2.0, width_y / 2.0, (top_z - self.base_thickness) / 2.0),
        )
        geometries.append(TerrainGeometry(geom=landing, color=brand_ramp(_STAIR_BLUE, 1.0)))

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
    """Return (frame_z [B, 1], hit_z [B, N]) with misses and non-finite hits clamped safely."""
    sensor: RayCastSensor = env.scene[sensor_name]
    raw = sensor.data
    b = raw.distances.shape[0]
    frame_z = torch.nan_to_num(raw.frame_pos_w[:, 0, 2:3], nan=0.0, posinf=0.0, neginf=0.0)
    hit_z = torch.nan_to_num(raw.hit_pos_w[..., 2].reshape(b, -1), nan=0.0, posinf=0.0, neginf=0.0)
    miss = (raw.distances.reshape(b, -1) < 0) | (~torch.isfinite(raw.distances.reshape(b, -1)))
    fallback = frame_z - sensor.cfg.max_distance
    return frame_z, torch.where(miss, fallback.expand_as(hit_z), hit_z)


def stair_observation(
    env,
    kind: str,
    critic: bool = False,
    sensor_name: str = "terrain_scan",
    nominal_height: float = NOMINAL_BASE_HEIGHT,
) -> torch.Tensor:
    if kind == "terrain_scan":
        frame_z, hit_z = _scan_hit_z(env, sensor_name)
        return (frame_z - hit_z - nominal_height).clamp(-2.0, 2.0)
    if kind == "wheel_clearance":
        sensor: TerrainHeightSensor = env.scene[sensor_name]
        heights = torch.nan_to_num(sensor.data.heights, nan=1.0, posinf=1.0, neginf=0.0)
        return (heights - WHEEL_RADIUS).clamp(-0.2, 1.0)
    if kind == "foot_contact":
        sensor_c: ContactSensor = env.scene[sensor_name]
        forces = torch.nan_to_num(sensor_c.data.force, nan=0.0, posinf=1e6, neginf=-1e6)
        return (forces.norm(dim=-1) > _WHEEL_CONTACT_FORCE_N).float()
    if kind == "foot_air_time":
        sensor_c = env.scene[sensor_name]
        return torch.nan_to_num(sensor_c.data.current_air_time, nan=0.0, posinf=2.0, neginf=0.0).clamp(0.0, 2.0)
    if kind == "foot_contact_forces":
        sensor_c = env.scene[sensor_name]
        forces = torch.nan_to_num(sensor_c.data.force.reshape(env.num_envs, -1), nan=0.0, posinf=1e6, neginf=-1e6)
        return torch.sign(forces) * torch.log1p(forces.abs().clamp_max(1e6))
    return mdp.observation(env, kind=kind, critic=critic)


def _horizontal_forward_speed(env) -> torch.Tensor:
    d = mdp.data(env)
    yaw = d.heading_w
    return yaw.cos() * d.root_link_lin_vel_w[:, 0] + yaw.sin() * d.root_link_lin_vel_w[:, 1]


def _is_straight_climb(env) -> torch.Tensor:
    v = mdp.velocity(env)
    return (v.command[:, 0] > 0.1) & (v.command[:, 2].abs() < 0.03)


def _climb_forward_speed(env) -> torch.Tensor:
    """World +x velocity when commanded straight up the stairs; body-x when turning."""
    d = mdp.data(env)
    return torch.where(_is_straight_climb(env), d.root_link_lin_vel_w[:, 0], _horizontal_forward_speed(env))


def _wheel_contacts(env, threshold: float = _WHEEL_CONTACT_FORCE_N) -> torch.Tensor:
    return env.scene["feet"].data.force.norm(dim=-1) > threshold


def _step_ahead_height(
    env,
    sensor_name: str = "terrain_scan",
    max_ahead_idx: int = 15,
) -> torch.Tensor:
    """Height rise (m) in lookahead window [-0.15m, x[max_ahead_idx-1]] (idx 8 -> +0.20m, idx 15 -> +0.55m)."""
    _, hit_z = _scan_hit_z(env, sensor_name)
    grid = hit_z.reshape(env.num_envs, 2, 16)[:, :, :max_ahead_idx]
    under = grid[:, :, :4].amin(dim=(1, 2))
    ahead = grid[:, :, 4:].amax(dim=(1, 2))
    return (ahead - under).clamp(min=0.0, max=0.30)


def track_horiz_vel_exp(env, std: float = 0.25) -> torch.Tensor:
    d, v, up = mdp.data(env), mdp.velocity(env), mdp.upright(env)
    straight = _is_straight_climb(env)
    yaw = d.heading_w
    vx_b = yaw.cos() * d.root_link_lin_vel_w[:, 0] + yaw.sin() * d.root_link_lin_vel_w[:, 1]
    vy_b = -yaw.sin() * d.root_link_lin_vel_w[:, 0] + yaw.cos() * d.root_link_lin_vel_w[:, 1]
    # For straight stair climbs, enforce world +x velocity so turning sideways cannot farm speed reward.
    vx = torch.where(straight, d.root_link_lin_vel_w[:, 0], vx_b)
    vy = torch.where(straight, d.root_link_lin_vel_w[:, 1], vy_b)
    err_sq = (v.command[:, 0] - vx).square() + (v.command[:, 1] - vy).square()
    return torch.exp(-err_sq / (std * std)) * up


def forward_stair_progress(env) -> torch.Tensor:
    """Linear progress credit up to commanded forward speed along world +x when climbing straight."""
    v, up = mdp.velocity(env), mdp.upright(env)
    cmd_vx = v.command[:, 0]
    moving = cmd_vx > 0.05
    vx_prog = _climb_forward_speed(env)
    ratio = (vx_prog / cmd_vx.clamp_min(0.1)).clamp(-0.5, 1.1)
    return torch.where(moving, ratio * up, torch.zeros_like(ratio))


def _moving_progress_gate(env) -> torch.Tensor:
    """Prevent sit-still or sideways reward farming before risers when commanded forward."""
    cmd_vx = mdp.velocity(env).command[:, 0]
    vx_prog = _climb_forward_speed(env)
    moving_cmd = cmd_vx > 0.1
    gate = (vx_prog / (0.35 * cmd_vx.clamp_min(0.1))).clamp(0.15, 1.0)
    return torch.where(moving_cmd, gate, torch.ones_like(gate))


def lane_and_heading_hold(env) -> torch.Tensor:
    """Keep yaw perpendicular to stair risers (+x) when straight, and centered in lane."""
    d, v, up = mdp.data(env), mdp.velocity(env), mdp.upright(env)
    yaw_err = wrap_to_pi(d.heading_w).abs()
    y_err = (d.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]).abs()
    straight = v.command[:, 2].abs() < 0.03
    yaw_term = torch.where(straight, torch.exp(-6.0 * yaw_err), torch.ones_like(yaw_err))
    return (yaw_term * 0.7 + torch.exp(-3.0 * y_err) * 0.3) * up * _moving_progress_gate(env)


def lane_deviation_l2(env) -> torch.Tensor:
    """Penalize drifting sideways off the stair lane centerline when climbing straight."""
    d = mdp.data(env)
    y_err = (d.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]).abs()
    return torch.where(_is_straight_climb(env), y_err.square(), torch.zeros_like(y_err))


class StairClimbProgress:
    """Credit strictly new peak world +x climb distance so stalling/oscillating/sidestepping earns 0."""

    def __init__(self, cfg, env):
        del cfg
        self.max_dx = torch.zeros(env.num_envs, device=env.device)
        self.initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.max_dx[ids] = 0.0
        self.initialized[ids] = False

    def __call__(self, env, stair_start_dx: float = 1.30, stair_end_dx: float = 6.00, stair_bonus: float = 2.5):
        d, up = mdp.data(env), mdp.upright(env)
        dx = torch.nan_to_num(
            d.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0],
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        first = ~self.initialized
        self.max_dx = torch.where(first, dx, self.max_dx)
        self.initialized[:] = True

        delta = (dx - self.max_dx).clamp(0.0, 0.25)
        self.max_dx = torch.maximum(self.max_dx, dx)

        on_stairs = (dx >= stair_start_dx) & (dx <= stair_end_dx)
        mult = torch.where(on_stairs, stair_bonus, 1.0)
        rate = (delta / env.step_dt) * mult * up
        return torch.where(_is_straight_climb(env) & ~first, rate, torch.zeros_like(rate))


def sync_foot_contact_penalty(env) -> torch.Tensor:
    """Penalize single-leg support so both wheels leave and touch stairs together (bunny-hop)."""
    contacts = _wheel_contacts(env).float()
    return (contacts[:, 0] - contacts[:, 1]).abs() * mdp.upright(env)


def bilateral_leg_symmetry(env) -> torch.Tensor:
    """Penalize left-right shoulder angle and velocity asymmetry (enforce bunny-hop symmetry)."""
    d = mdp.data(env)
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    q = d.joint_pos[:, sh_ids]
    qd = d.joint_vel[:, sh_ids]
    pos_asym = (q[:, 0] - q[:, 1]).square()
    vel_asym = 0.02 * (qd[:, 0] - qd[:, 1]).square()
    return (pos_asym + vel_asym) * mdp.upright(env)


def stair_jump_clearance(
    env,
    clearance_sensor: str = "wheel_height_scan",
    require_forward_vel: bool = True,
    max_ahead_idx: int = 15,
) -> torch.Tensor:
    """Reward simultaneous two-foot airborne clearance when approaching/crossing a stair step."""
    v, up = mdp.velocity(env), mdp.upright(env)
    moving = v.command[:, 0] > 0.1
    if require_forward_vel:
        moving = moving & (_horizontal_forward_speed(env) > 0.2)
    contacts = _wheel_contacts(env)
    both_airborne = (~contacts[:, 0]) & (~contacts[:, 1])
    step_rise = _step_ahead_height(env, max_ahead_idx=max_ahead_idx)
    near_step = step_rise > 0.012

    sensor: TerrainHeightSensor = env.scene[clearance_sensor]
    clear = (sensor.data.heights - WHEEL_RADIUS).clamp(min=0.0)
    both_clear = torch.minimum(clear[:, 0], clear[:, 1])
    target_clear = (step_rise + 0.03).clamp(0.04, 0.26)
    shaped = (both_clear / target_clear).clamp(0.0, 1.2)
    return torch.where(moving & both_airborne & near_step, shaped * up, torch.zeros_like(shaped))


def flat_airborne_penalty(
    env,
    clearance_sensor: str = "wheel_height_scan",
    max_ahead_idx: int = 15,
) -> torch.Tensor:
    """Keep smooth wheel rolling on flat pads/landings so blind policies only hop at steps."""
    step_rise = _step_ahead_height(env, max_ahead_idx=max_ahead_idx)
    on_flat = step_rise < 0.01
    contacts = _wheel_contacts(env)
    both_airborne = ((~contacts[:, 0]) & (~contacts[:, 1])).float()
    sensor: TerrainHeightSensor = env.scene[clearance_sensor]
    lift = (sensor.data.heights - WHEEL_RADIUS - 0.020).clamp(min=0.0).mean(dim=1) * 10.0
    return torch.where(on_flat, (both_airborne + lift) * mdp.upright(env), torch.zeros_like(both_airborne))


def riser_horizontal_impact_l2(env, force_threshold_n: float = 18.0) -> torch.Tensor:
    """Penalize slamming wheels horizontally into vertical stair risers (scaled for ~8-10 kg mass)."""
    forces_w = env.scene["feet"].data.force
    d = mdp.data(env)
    yaw = d.heading_w
    fx_heading = yaw.cos().unsqueeze(1) * forces_w[:, :, 0] + yaw.sin().unsqueeze(1) * forces_w[:, :, 1]
    scrape = (-fx_heading - force_threshold_n).clamp(min=0.0)
    return (scrape / 25.0).square().sum(dim=1)


def pitch_flat_exp(env, sharpness: float = 25.0) -> torch.Tensor:
    """Sharp reward around zero pitch, gated by forward progress during climb commands."""
    _, pitch, _ = euler_xyz_from_quat(mdp.data(env).root_link_quat_w)
    return torch.exp(-sharpness * pitch.square()) * mdp.upright(env) * _moving_progress_gate(env)


def pitch_gravity_l2(env) -> torch.Tensor:
    return mdp.data(env).projected_gravity_b[:, 0].square() * mdp.upright(env)


def roll_gravity_l2(env) -> torch.Tensor:
    return mdp.data(env).projected_gravity_b[:, 1].square() * mdp.upright(env)


def air_wheel_speed_match_l2(env) -> torch.Tensor:
    """Match airborne wheel tangential speed (r * omega) to forward speed for smooth landing."""
    d = mdp.data(env)
    joint_names = env.scene["robot"].joint_names
    wheel_ids = [joint_names.index(n) for n in WHEEL_JOINTS]
    wheel_v = d.joint_vel[:, wheel_ids] * WHEEL_RADIUS
    vx_h = _horizontal_forward_speed(env).unsqueeze(1)
    airborne = (~_wheel_contacts(env)).float()
    return ((wheel_v - vx_h).square() * airborne).sum(dim=1) * mdp.upright(env)


def terrain_envelope_height_l2(
    env,
    target_height: float = NOMINAL_BASE_HEIGHT,
    sensor_name: str = "terrain_scan",
) -> torch.Tensor:
    """Track a smooth torso trajectory above the local stair slope envelope."""
    d = mdp.data(env)
    _, hit_z = _scan_hit_z(env, sensor_name)
    envelope_z = hit_z.reshape(env.num_envs, 2, 16)[:, :, :14].mean(dim=(1, 2))
    rel_h = d.root_link_pos_w[:, 2] - envelope_z
    return (rel_h - target_height).square() * mdp.upright(env)


def excessive_vertical_speed_l2(env, max_vz: float = 1.5) -> torch.Tensor:
    """Allow normal jump takeoff/landing vz (including up to 22 cm risers) while damping violent spikes."""
    vz = mdp.data(env).root_link_lin_vel_w[:, 2]
    excess = (vz.abs() - max_vz).clamp(min=0.0)
    return excess.square() * mdp.upright(env)


def bad_orientation(env, min_cos_tilt: float = 0.55) -> torch.Tensor:
    return mdp.data(env).projected_gravity_b[:, 2] > -min_cos_tilt


def stairs_terrain_levels(
    env,
    env_ids: torch.Tensor,
    promote_dx: float = 4.8,
    demote_dx: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    require_landing: bool = False,
    promotion_landings: int = 1,
    challenge_stride: int = 0,
    challenge_min_height: float = 0.15,
) -> dict[str, torch.Tensor]:
    """Advance terrain difficulty after forward progress or verified landings."""
    asset = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    assert terrain is not None and terrain.cfg.terrain_generator is not None
    generator = terrain.cfg.terrain_generator
    low, high = next(iter(generator.sub_terrains.values())).step_height_range
    max_rows = max(generator.num_rows - 1, 1)
    height_increment = (high - low) / max_rows

    dx = asset.data.root_link_pos_w[env_ids, 0] - env.scene.env_origins[env_ids, 0]
    cmd_vx = mdp.velocity(env).target[env_ids, 0]
    move_up = dx > promote_dx
    if require_landing:
        landing = env.reward_manager.get_term_cfg("stair_landing").func
        landed_rise = landing.last_top[env_ids] - env.scene.env_origins[env_ids, 2]
        if promotion_landings > 1:
            riser = low + terrain.terrain_levels[env_ids] * height_increment
            move_up = landed_rise >= (promotion_landings - 0.25) * riser
        else:
            move_up &= landed_rise > 0.035
    move_down = (dx < demote_dx) & (~move_up) & (cmd_vx >= 0.30)

    if env.common_step_counter == 0:
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)

    terrain.update_env_origins(env_ids, move_up, move_down)
    if challenge_stride:
        # A fixed subset keeps seeing tall risers even while the main curriculum is at low levels.
        challenge_ids = env_ids[env_ids.remainder(challenge_stride) == 0]
        first_row = (
            min(generator.num_rows - 1, max(0, math.ceil((challenge_min_height - low) / height_increment)))
            if height_increment > 0.0 else 0
        )
        sampled = torch.randint_like(challenge_ids, first_row, generator.num_rows)
        terrain.terrain_levels[challenge_ids] = sampled
        terrain.env_origins[challenge_ids] = terrain.terrain_origins[
            sampled, terrain.terrain_types[challenge_ids]
        ]
    levels = terrain.terrain_levels.float()
    if hasattr(env, "cfg"):
        env.cfg.preview_terrain_level = max(2, int(round(float(levels.mean()))))
    mean_step_cm = (low + levels * height_increment).mean() * 100.0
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
