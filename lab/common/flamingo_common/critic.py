"""The original mjlab flat_s2 75-dimensional privileged observation contract."""

import torch

from . import kernels

# Order, pre-scale clipping, and scales match the saved flat_s2 mjlab_env.yaml.
CRITIC_TERMS = (
    ("base_lin_vel", 3, 2.0, (-100, 100), None),
    ("base_ang_vel", 3, 0.25, (-100, 100), None),
    ("projected_gravity", 3, 1.0, (-100, 100), None),
    ("velocity_commands", 3, (2.0, 2.0, 0.25), (-100, 100), None),
    ("joint_pos", 4, 1.0, (-100, 100), None),
    ("joint_vel", 4, 0.05, (-100, 100), None),
    ("actions", 4, 1.0, (-100, 100), None),
    ("wheel_position_error", 1, 5.0, (-100, 100), None),
    ("heading_drift_error", 1, 2.0, (-3.2, 3.2), None),
    ("heading_error", 1, 2.0, (-100, 100), None),
    ("terrain_scan", 32, 2.0, (-2.0, 2.0), "terrain_scan"),
    ("wheel_clearance", 2, 1.0, (-10.0, 10.0), "wheel_height_scan"),
    ("foot_contact", 2, 1.0, (-10.0, 10.0), "feet"),
    ("foot_air_time", 2, 1.0, (-10.0, 10.0), "feet"),
    ("foot_contact_forces", 6, 1.0, (-10.0, 10.0), "feet"),
    ("caster_load", 4, 1.0, (-10.0, 10.0), "casters"),
)
CRITIC_DIM = sum(term[1] for term in CRITIC_TERMS)


def privileged_obs(env, kind, sensor_name):
    """Same transformations and miss handling as stair_cfg.privileged_obs."""
    sensor = env.scene[sensor_name]
    raw = sensor.data
    if kind == "terrain_scan":
        b = raw.distances.shape[0]
        frame_z = torch.nan_to_num(
            raw.frame_pos_w[:, 0, 2:3], nan=0.0, posinf=0.0, neginf=0.0
        )
        hit_z = torch.nan_to_num(
            raw.hit_pos_w[..., 2].reshape(b, -1), nan=0.0, posinf=0.0, neginf=0.0
        )
        distances = raw.distances.reshape(b, -1)
        miss = (distances < 0) | ~torch.isfinite(distances)
        hit_z = torch.where(
            miss, (frame_z - sensor.cfg.max_distance).expand_as(hit_z), hit_z
        )
        return (frame_z - hit_z - kernels.NOMINAL_BASE_HEIGHT).clamp(-2.0, 2.0)
    if kind == "wheel_clearance":
        heights = torch.nan_to_num(raw.heights, nan=1.0, posinf=1.0, neginf=0.0)
        return (heights - kernels.WHEEL_RADIUS).clamp(-0.2, 1.0)
    if kind == "foot_contact":
        forces = torch.nan_to_num(raw.force, nan=0.0, posinf=1e6, neginf=-1e6)
        return (forces.norm(dim=-1) > 3.0).float()
    if kind == "foot_air_time":
        return torch.nan_to_num(
            raw.current_air_time, nan=0.0, posinf=2.0, neginf=0.0
        ).clamp(0.0, 2.0)
    if kind == "foot_contact_forces":
        forces = torch.nan_to_num(
            raw.force.reshape(env.num_envs, -1), nan=0.0, posinf=1e6, neginf=-1e6
        )
        return torch.sign(forces) * torch.log1p(forces.abs().clamp_max(1e6))
    if kind == "caster_load":
        up_fz = (-torch.nan_to_num(raw.force[..., 2], nan=0.0)).clamp(0.0, 1e6)
        return torch.log1p(up_fz)
    raise ValueError(kind)


def observation(env):
    parts = []
    for name, width, scale, clip, sensor in CRITIC_TERMS:
        raw = (
            kernels.observation(env, name, critic=True)
            if sensor is None
            else privileged_obs(env, name, sensor)
        )
        if raw.shape != (env.num_envs, width):
            raise RuntimeError(
                f"Critic {name}: expected {(env.num_envs, width)}, got {raw.shape}"
            )
        parts.append(raw.clamp(*clip) * torch.as_tensor(scale, device=raw.device))
    return torch.cat(parts, 1)
