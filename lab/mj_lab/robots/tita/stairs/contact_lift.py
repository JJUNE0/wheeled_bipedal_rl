"""TRAINING_SIM: contact-triggered wheel lift shaping for blind stair fine-tuning."""
import torch
from mjlab.managers import RewardTermCfg

from ..common import mdp
from ..common.robot_cfg import WHEELS
from .stairs_mdp import _step_ahead_height


class RiserContactLift:
    """Credit new peak wheel height during a short window after a riser impact."""

    def __init__(self, cfg, env):
        self.ids = [env.scene["robot"].body_names.index(name) for name in WHEELS]
        shape = (env.num_envs, len(self.ids))
        self.remaining = torch.zeros(shape, dtype=torch.long, device=env.device)
        self.start_z = torch.zeros(shape, device=env.device)
        self.peak = torch.zeros_like(self.start_z)
        self.was_pressed = torch.zeros_like(self.remaining, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.remaining[ids] = 0
        self.was_pressed[ids] = False
        self.peak[ids] = 0

    def __call__(self, env, force_n, window_s, lift_m):
        data = mdp.data(env)
        forces = env.scene["feet"].data.force_history
        yaw = data.heading_w[:, None, None]
        backward = -(forces[..., 0] * yaw.cos() + forces[..., 1] * yaw.sin())
        pressed = backward.amax(dim=2) >= force_n
        moving = mdp.velocity(env).command[:, 0:1] > 0.1
        at_step = _step_ahead_height(env)[:, None] > 0.012
        trigger = pressed & ~self.was_pressed & (self.remaining == 0) & moving & at_step
        z = data.body_link_pos_w[:, self.ids, 2]
        self.start_z = torch.where(trigger, z, self.start_z)
        self.peak = torch.where(trigger, 0., self.peak)
        self.remaining = torch.where(trigger, round(window_s / env.step_dt), self.remaining)
        active = (self.remaining > 0) & moving
        lift = ((z - self.start_z) / lift_m).clamp(0., 1.)
        progress = torch.where(active, (lift - self.peak).clamp_min(0.), 0.)
        self.peak = self.peak + progress
        self.remaining = (self.remaining - 1).clamp_min(0)
        self.was_pressed = pressed
        return progress.mean(dim=1) * mdp.upright(env)


def configure_contact_lift(cfg):
    cfg.commands["base_velocity"].climb_lin_vel_x = (0.55, 0.55)
    cfg.rewards["riser_contact_lift"] = RewardTermCfg(
        func=RiserContactLift, weight=10.0,
        params={"force_n": 25.0, "window_s": 0.30, "lift_m": 0.16},
    )
