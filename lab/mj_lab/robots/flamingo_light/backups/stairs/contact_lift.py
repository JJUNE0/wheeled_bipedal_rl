"""TRAINING_SIM: contact-triggered wheel lift shaping for Flamingo Light blind stair climbing."""

import torch
from mjlab.managers import RewardTermCfg

from ...common import mdp
from ...common.robot_cfg import WHEELS
from .stairs_mdp import _step_ahead_height


class RiserContactLift:
    """Credit new peak wheel height during a short window after a riser impact."""

    def __init__(self, cfg, env):
        del cfg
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
        self.peak[ids] = 0.0

    def __call__(self, env, force_n, window_s, lift_m, require_both: bool = False):
        data = mdp.data(env)
        forces = env.scene["feet"].data.force_history
        yaw = data.heading_w[:, None, None]
        backward = -(forces[..., 0] * yaw.cos() + forces[..., 1] * yaw.sin())
        pressed = backward.amax(dim=2) >= force_n
        moving = mdp.velocity(env).command[:, 0:1] > 0.1
        at_step = _step_ahead_height(env, max_ahead_idx=15)[:, None] > 0.012
        z = data.body_link_pos_w[:, self.ids, 2]
        if require_both:
            # Trigger both wheels together on riser impact and credit ONLY simultaneous lift of
            # the lower wheel (prevents 1-leg tuck cheating and forces symmetric two-foot hops).
            hit_any = pressed.any(dim=1, keepdim=True)
            was_any = self.was_pressed.any(dim=1, keepdim=True)
            trigger = hit_any & ~was_any & (self.remaining[:, :1] == 0) & moving & at_step
            self.start_z = torch.where(trigger, z, self.start_z)
            self.peak = torch.where(trigger, 0.0, self.peak)
            self.remaining = torch.where(trigger, round(window_s / env.step_dt), self.remaining)
            active = (self.remaining[:, 0] > 0) & moving[:, 0]
            both_lift = ((z - self.start_z) / lift_m).clamp(0.0, 1.0).amin(dim=1)
            peak_both = self.peak[:, 0]
            progress = torch.where(active, (both_lift - peak_both).clamp_min(0.0), 0.0)
            self.peak = (peak_both + progress)[:, None].expand_as(self.peak).clone()
            self.remaining = (self.remaining - 1).clamp_min(0)
            self.was_pressed = hit_any.expand_as(self.was_pressed).clone()
            return progress * mdp.upright(env)
        trigger = pressed & ~self.was_pressed & (self.remaining == 0) & moving & at_step
        self.start_z = torch.where(trigger, z, self.start_z)
        self.peak = torch.where(trigger, 0.0, self.peak)
        self.remaining = torch.where(trigger, round(window_s / env.step_dt), self.remaining)
        active = (self.remaining > 0) & moving
        lift = ((z - self.start_z) / lift_m).clamp(0.0, 1.0)
        progress = torch.where(active, (lift - self.peak).clamp_min(0.0), 0.0)
        self.peak = self.peak + progress
        self.remaining = (self.remaining - 1).clamp_min(0)
        self.was_pressed = pressed
        return progress.mean(dim=1) * mdp.upright(env)


def configure_contact_lift(
    cfg,
    force_n: float = 8.0,
    window_s: float = 0.45,
    lift_m: float = 0.16,
    weight: float = 15.0,
    require_both: bool = False,
):
    params = {"force_n": force_n, "window_s": window_s, "lift_m": lift_m}
    if require_both:
        params["require_both"] = True
    cfg.rewards["riser_contact_lift"] = RewardTermCfg(
        func=RiserContactLift,
        weight=weight,
        params=params,
    )
