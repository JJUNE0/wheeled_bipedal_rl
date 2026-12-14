"""Physical rear-leg bipedal walking (vx, wz) + 4<->2 leg sit/stand MDP for Unitree Go2.

Extends `mj_lab.robots.go2.mdp` with Wolf's bipedal walking architecture
(`wolf/tasks/manager_based/locomotion/bipedal/walk_mdp.py`):
- Seamless 4-leg hold -> rear-leg physical rise -> velocity-commanded bipedal walking
  (forward/backward vx in [-0.4, +0.6] m/s, yaw wz in [-0.8, +0.8] rad/s) -> smooth
  deceleration -> 2->4 leg safe landing (and re-stand).
- Zero-at-still centered velocity tracking, phase-clocked alternating gait contact
  advantage, swing-foot vertical clearance, biped air-time shaping, and automatic
  transition between two-foot quiet standing (at zero command) and alternating stepping
  (at nonzero command).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from . import mdp
from .robot_cfg import FOOT_RADIUS


def walk_term(env) -> "RearWalkCommand":
    return env.command_manager.get_term("stand")


def walking_support(env) -> torch.Tensor:
    """Soft upright support weight in [0, 1] permitting forward/backward lean while stepping."""
    c = mdp.contacts(env)
    nf_free = ~mdp.nonfoot_contacts(env, walk_term(env).cfg.nonfoot_contact_threshold).any(dim=-1)
    g_x = env.scene["robot"].data.projected_gravity_b[:, 0]
    # Rear-leg stand has g_x ~ -1.0; allow slight pitch lean (down to ~-0.70, ~45 deg) while stepping.
    tilt = ((-g_x - 0.70) / 0.24).clamp(0.0, 1.0)
    return (
        tilt
        * c[:, :2].any(dim=-1).float()
        * (~c[:, 2:].any(dim=-1)).float()
        * nf_free.float()
        * (mdp.height(env) > 0.36).float()
    )


class RearWalkCommand(mdp.RearStandCommand):
    """Unified quadruped <-> rear-leg stand + velocity-tracked bipedal walking command."""

    cfg: "RearWalkCommandCfg"

    def __init__(self, cfg: "RearWalkCommandCfg", env):
        super().__init__(cfg, env)
        self.sampled_velocity = torch.zeros((self.num_envs, 3), device=self.device)
        self.velocity = torch.zeros((self.num_envs, 3), device=self.device)
        self.phase = torch.zeros(self.num_envs, device=self.device)
        self.walking_time = torch.zeros(self.num_envs, device=self.device)
        self.velocity_age = torch.zeros(self.num_envs, device=self.device)
        self.velocity_deadline = torch.zeros(self.num_envs, device=self.device)
        self.eval_profile = False
        if cfg.clap_reference:
            self.clap_reference = torch.tensor(cfg.clap_reference, device=self.device)
            self.clap_pending = torch.zeros_like(self.ever_ready)
            self.clap_sent = torch.zeros_like(self.ever_ready)
            self.clap_held = torch.zeros_like(self.ever_ready)
            self.clap_released = torch.zeros_like(self.ever_ready)
            self.clap_alpha = torch.zeros_like(self.progress)
            self.clap_remaining = torch.zeros_like(self.progress)
            self.clap_stable = torch.zeros_like(self.progress)
            self.clap_contact_time = torch.zeros_like(self.progress)

        for key in (
            "vx_error",
            "wz_error",
            "walk_speed",
            "command_speed",
        ):
            self.metrics[key] = torch.zeros_like(self.progress)

    @property
    def command(self) -> torch.Tensor:
        return torch.cat(
            (
                self.mode_active[:, None].float(),
                self.progress[:, None],
                self.ever_ready[:, None].float(),
                self.reference_height()[:, None],
                self.velocity,
            ),
            dim=-1,
        )

    def _sample_velocity_rows(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        vx = torch.empty(n, device=self.device).uniform_(*self.cfg.vx_range)
        vy = torch.empty(n, device=self.device).uniform_(*self.cfg.vy_range)
        wz = torch.empty(n, device=self.device).uniform_(*self.cfg.yaw_range)

        # Clean deadbands so tiny commands become crisp standstill or pure straight/turn.
        vx = torch.where(vx.abs() < 0.08, torch.zeros_like(vx), vx)
        vy = torch.where(vy.abs() < 0.05, torch.zeros_like(vy), vy)
        wz = torch.where(wz.abs() < 0.12, torch.zeros_like(wz), wz)

        vel = torch.stack((vx, vy, wz), dim=-1)
        # Dedicated standing-still fraction preserves crisp stationary balance.
        standing = torch.rand(n, device=self.device) < self.cfg.standing_fraction
        vel[standing] = 0.0
        # Pure straight-line fraction helps clean forward/backward gait without yaw bias.
        straight = (~standing) & (torch.rand(n, device=self.device) < 0.35)
        vel[straight, 2] = 0.0
        # Ensure non-standing rows actually request motion.
        still_after_deadband = (~standing) & (vel[:, 0].abs() < 0.08) & (vel[:, 2].abs() < 0.12)
        if still_after_deadband.any():
            k = int(still_after_deadband.sum())
            sign = torch.where(torch.rand(k, device=self.device) < 0.70, 1.0, -1.0)
            vel[still_after_deadband, 0] = sign * torch.empty(k, device=self.device).uniform_(0.20, 0.45)

        self.sampled_velocity[env_ids] = vel
        self.velocity_age[env_ids] = 0.0
        self.velocity_deadline[env_ids] = torch.empty(n, device=self.device).uniform_(
            *self.cfg.velocity_change_interval
        )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self._sample_velocity_rows(env_ids)
        self.velocity[env_ids] = 0.0
        self.phase[env_ids] = 0.0
        self.walking_time[env_ids] = 0.0
        if self.cfg.clap_reference:
            self.clap_pending[env_ids] = self.eval_profile or (
                torch.rand(len(env_ids), device=self.device) < self.cfg.clap_fraction
            )
            for buf in (self.clap_sent, self.clap_held, self.clap_released, self.clap_alpha,
                        self.clap_remaining, self.clap_stable, self.clap_contact_time):
                buf[env_ids] = 0

    def reference(self, progress: torch.Tensor | None = None) -> torch.Tensor:
        base = super().reference(progress)
        if self.cfg.clap_reference and progress is None:
            front = torch.lerp(base[:, :6], self.clap_reference, self.clap_alpha[:, None])
            return torch.cat((front, base[:, 6:]), dim=-1)
        return base

    def _update_clap(self, ids, dt, armed: torch.Tensor, decel_for_sit: torch.Tensor) -> torch.Tensor:
        safe = armed & (self.progress[ids] > 0.98) & (mdp.height(self._env)[ids] > 0.37)
        safe &= self.robot.data.projected_gravity_b[ids, 0] < -0.85
        available = ~self.will_sit[ids] | (
            self.sit_time[ids] - self.elapsed[ids]
            > self.cfg.clap_hold_s + self.cfg.clap_blend_s + self.cfg.sit_decel_lead_s
        )
        hv = mdp.heading_velocity(self._env)[ids]
        quiet = (hv[:, :2].norm(dim=-1) < 0.12) & (hv[:, 2].abs() < 0.25)
        stable = safe & quiet & (self.ready_time[ids] > 0.0)
        self.clap_stable[ids] = torch.where(stable, self.clap_stable[ids] + dt, 0.0)
        start = self.clap_pending[ids] & available & (self.clap_stable[ids] >= self.cfg.ready_hold_s)
        self.clap_pending[ids] &= available & ~start
        self.clap_sent[ids] |= start
        remaining = torch.where(start, self.cfg.clap_hold_s, (self.clap_remaining[ids] - dt).clamp_min(0.0))
        remaining = torch.where(safe & ~decel_for_sit, remaining, 0.0)
        self.clap_remaining[ids] = remaining

        alpha = self.clap_alpha[ids]
        active = (remaining > 0.0) & (alpha > 0.95)
        touch = self._env.scene["front_pair"].data.found[ids, 0] > 0
        self.clap_contact_time[ids] = torch.where(active & touch, self.clap_contact_time[ids] + dt, 0.0)
        self.clap_held[ids] |= self.clap_contact_time[ids] >= 0.30
        off = torch.where(remaining > 0.0, 1.0, -1.0)
        self.clap_alpha[ids] = (alpha + off * (dt / self.cfg.clap_blend_s)).clamp(0.0, 1.0)
        gap = front_foot_gap(self._env)[ids]
        q_front = self.robot.data.joint_pos[ids][:, self.joint_ids[:6]]
        home = (q_front - self.table[-1, :6]).abs().amax(dim=-1) < 0.30
        self.clap_released[ids] |= safe & self.clap_held[ids] & (self.clap_alpha[ids] == 0.0) & (gap > 0.04) & home
        return self.clap_pending[ids] | (remaining > 0.0) | (self.clap_alpha[ids] > 0.0)
    def set_command(self, env_ids, stand: bool = True, velocity: tuple[float, float, float] | None = None) -> None:
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if velocity is not None:
            v = torch.as_tensor(velocity, device=self.device, dtype=torch.float32)
            self.sampled_velocity[ids] = v
            if not stand:
                self.velocity[ids] = 0.0
        super().set_command(ids, stand=stand)

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        dt = self._dt if isinstance(self._dt, (float, int)) else self._dt[ids]
        old_vel = self.velocity[ids].clone()
        old_phase = self.phase[ids].clone()

        super()._update_command(env_ids)

        armed = self.ever_ready[ids] & self.mode_active[ids]
        # Before a scheduled sit-down, smoothly decelerate to zero velocity for 1.5s first
        # so the robot comes to a clean stop before lowering back onto 4 legs.
        decel_for_sit = (
            (~self.external[ids])
            & self.will_sit[ids]
            & (self.elapsed[ids] >= self.sit_time[ids] - self.cfg.sit_decel_lead_s)
            & (self.elapsed[ids] < self.restand_time[ids])
        )
        walk_allowed = armed & (~decel_for_sit)
        if self.cfg.clap_reference:
            walk_allowed &= ~self._update_clap(ids, dt, armed, decel_for_sit)

        if self.eval_profile:
            # Deterministic 20s evaluation profile:
            # 1.5..4.0s rise -> 4.3..10.0s walk +0.45 m/s -> 10.0..13.5s turn (+0.25 m/s, +0.55 rad/s)
            # -> 13.5..15.0s decelerate to 0 -> 15.0..17.5s sit down -> 17.5..20.0s 4-leg hold
            t_el = self.elapsed[ids]
            ev = torch.zeros_like(self.sampled_velocity[ids])
            seg1 = (t_el >= 4.0) & (t_el < 10.0)
            seg2 = (t_el >= 10.0) & (t_el < 13.5)
            ev[:, 0] = torch.where(seg1, 0.45, torch.where(seg2, 0.25, 0.0))
            ev[:, 2] = torch.where(seg2, 0.55, 0.0)
            self.sampled_velocity[ids] = ev
        else:
            # Periodic mid-episode velocity resampling while walking.
            self.velocity_age[ids] = torch.where(walk_allowed, self.velocity_age[ids] + dt, 0.0)
            due_local = (
                walk_allowed
                & (~self.external[ids])
                & (self.velocity_age[ids] >= self.velocity_deadline[ids])
            )
            if isinstance(dt, (float, int)):
                due_local = due_local & (dt > 0.0)
            if due_local.any():
                if isinstance(ids, slice):
                    due_ids = due_local.nonzero(as_tuple=False).flatten()
                else:
                    due_ids = ids[due_local]
                self._sample_velocity_rows(due_ids)

        self.walking_time[ids] = torch.where(walk_allowed, self.walking_time[ids] + dt, 0.0)
        ramp = (self.walking_time[ids] / max(self.cfg.velocity_ramp_s, 1e-3)).clamp(0.0, 1.0)
        desired = torch.where(
            walk_allowed[:, None],
            self.sampled_velocity[ids] * ramp[:, None],
            torch.zeros_like(old_vel),
        )
        max_step = self.cfg.velocity_slew_rate * (dt if isinstance(dt, (float, int)) else dt[:, None])
        delta = (desired - old_vel).clamp(-max_step, max_step)
        new_vel = torch.where(armed[:, None], old_vel + delta, torch.zeros_like(old_vel))
        self.velocity[ids] = new_vel

        moving_now = armed & ((new_vel[:, :2].norm(dim=-1) > 0.06) | (new_vel[:, 2].abs() > 0.12))
        self.phase[ids] = torch.where(moving_now, (old_phase + dt * self.cfg.gait_frequency) % 1.0, 0.0)

    def _update_metrics(self) -> None:
        super()._update_metrics()
        if isinstance(self._dt, (float, int)) and self._dt == 0:
            return
        weight = 1.0 / max(int(self._env.max_episode_length), 1)
        armed = (self.ever_ready & self.mode_active).float()
        hv = mdp.heading_velocity(self._env)
        self.metrics["vx_error"] += (hv[:, 0] - self.velocity[:, 0]).abs() * armed * weight
        self.metrics["wz_error"] += (hv[:, 2] - self.velocity[:, 2]).abs() * armed * weight
        self.metrics["walk_speed"] += hv[:, 0].abs() * armed * weight
        self.metrics["command_speed"] += self.velocity[:, 0].abs() * armed * weight


@dataclass(kw_only=True)
class RearWalkCommandCfg(mdp.RearStandCommandCfg):
    quadruped_fraction: float = 0.08
    upright_reset_fraction: float = 0.40
    transition_reset_fraction: float = 0.15
    sit_fraction: float = 0.40
    stand_hold_before_sit: tuple[float, float] = (7.5, 11.5)
    restand_fraction: float = 0.35
    quad_hold_before_restand: tuple[float, float] = (1.5, 2.5)
    sit_decel_lead_s: float = 1.5

    vx_range: tuple[float, float] = (-0.40, 0.60)
    vy_range: tuple[float, float] = (0.0, 0.0)
    yaw_range: tuple[float, float] = (-0.80, 0.80)
    standing_fraction: float = 0.25
    velocity_ramp_s: float = 0.80
    velocity_slew_rate: float = 0.70
    velocity_change_interval: tuple[float, float] = (4.0, 7.0)
    gait_frequency: float = 1.6
    clap_reference: tuple[float, ...] = ()
    clap_fraction: float = 0.60
    clap_hold_s: float = 2.0
    clap_blend_s: float = 0.40
    clap_front_residual: float = 0.20

    def build(self, env) -> RearWalkCommand:
        if len(self.reference_joints) < 2:
            raise ValueError("RearWalkCommandCfg requires at least 2 reference poses")
        return RearWalkCommand(self, env)


# ---------------------------------------------------------------------------
# Observations (adds gait clock sin/cos)
# ---------------------------------------------------------------------------


def obs_gait_clock(env) -> torch.Tensor:
    """2-dim gait phase clock [sin(2*pi*phase), cos(2*pi*phase)] gated to zero when stationary."""
    t = walk_term(env)
    moving = is_moving_cmd(env).float()
    angle = t.phase * (2.0 * math.pi)
    return torch.stack((angle.sin(), angle.cos()), dim=-1) * moving[:, None]


def front_foot_gap(env) -> torch.Tensor:
    feet = mdp.feet_pos_w(env)
    return (feet[:, 2] - feet[:, 3]).norm(dim=-1) - 2.0 * FOOT_RADIUS


def clap_contact_reward(env) -> torch.Tensor:
    stand = walk_term(env)
    gap = front_foot_gap(env).clamp_min(0.0)
    force = env.scene["front_pair"].data.force[:, 0].norm(dim=-1)
    gentle = torch.exp(-0.5 * (gap / 0.02).square()) - ((force - 8.0).clamp(0.0, 20.0) / 20.0).square()
    return gentle * (stand.clap_remaining > 0.0) * stand.clap_alpha * mdp.standing_support(env)


# ---------------------------------------------------------------------------
# Walking & Standing State Helpers
# ---------------------------------------------------------------------------


def is_moving_cmd(env) -> torch.Tensor:
    t = walk_term(env)
    return (
        t.ever_ready
        & t.mode_active
        & ((t.velocity[:, :2].norm(dim=-1) > 0.06) | (t.velocity[:, 2].abs() > 0.12))
    )


def movement_requested(env) -> torch.Tensor:
    t = walk_term(env)
    cmd_now = (t.velocity[:, :2].norm(dim=-1) > 0.06) | (t.velocity[:, 2].abs() > 0.12)
    cmd_req = (t.sampled_velocity[:, :2].norm(dim=-1) > 0.06) | (t.sampled_velocity[:, 2].abs() > 0.12)
    return t.ever_ready & t.mode_active & (cmd_now | cmd_req)


# ---------------------------------------------------------------------------
# Wolf-style Bipedal Walking Rewards (adapted for Go2 rear-leg support)
# ---------------------------------------------------------------------------


def track_lin_vel(env, std: float = 0.18) -> torch.Tensor:
    """Zero-at-still centered planar velocity tracking in nonsingular horizontal frame."""
    t = walk_term(env)
    hv = mdp.heading_velocity(env)
    err_sq = (hv[:, :2] - t.velocity[:, :2]).square().sum(dim=-1)
    score = torch.exp(-err_sq / (std * std))
    target_sq = t.velocity[:, :2].square().sum(dim=-1)
    baseline = torch.exp(-target_sq / (std * std))
    centered = (score - baseline) / (1.0 - baseline).clamp_min(1.0e-4)
    score = torch.where(target_sq > 0.01, centered, score)
    return score * walking_support(env) * t.mode_active.float() * t.ever_ready.float()


def velocity_error_l2(env) -> torch.Tensor:
    t = walk_term(env)
    hv = mdp.heading_velocity(env)
    err_sq = (hv[:, :2] - t.velocity[:, :2]).square().sum(dim=-1)
    return err_sq * walking_support(env) * t.mode_active.float() * t.ever_ready.float()


def track_yaw_vel(env, std: float = 0.35) -> torch.Tensor:
    """World-Z yaw rate tracking (works cleanly at pitch -88 deg without gimbal lock)."""
    t = walk_term(env)
    hv = mdp.heading_velocity(env)
    err_sq = (hv[:, 2] - t.velocity[:, 2]).square()
    score = torch.exp(-err_sq / (std * std))
    target_sq = t.velocity[:, 2].square()
    baseline = torch.exp(-target_sq / (std * std))
    centered = (score - baseline) / (1.0 - baseline).clamp_min(1.0e-4)
    score = torch.where(target_sq > 0.02, centered, score)
    return score * walking_support(env) * t.mode_active.float()


def yaw_rate_error_l2(env) -> torch.Tensor:
    t = walk_term(env)
    hv = mdp.heading_velocity(env)
    return (hv[:, 2] - t.velocity[:, 2]).square() * t.mode_active.float() * (t.progress > 0.50).float()


def moving_idle_penalty(env) -> torch.Tensor:
    """Penalize standing motionless when a linear forward/backward walking speed is commanded."""
    t = walk_term(env)
    req_vx = t.velocity[:, 0]
    req_mag = req_vx.abs()
    act_proj = mdp.heading_velocity(env)[:, 0] * req_vx.sign()
    ratio = act_proj / req_mag.clamp_min(0.10)
    return ((0.5 - ratio) / 0.5).clamp(0.0, 1.0) * (req_mag > 0.12).float() * t.ever_ready.float() * t.mode_active.float()


def both_rear_standing(env) -> torch.Tensor:
    """Reward both rear feet firmly planted ONLY during stationary standing (released during walking)."""
    return mdp.both_rear_support(env) * (~is_moving_cmd(env)).float()


def missing_rear_walk(env) -> torch.Tensor:
    """Penalize lifting either rear foot when standing still, or losing BOTH feet (hopping) while walking."""
    t = walk_term(env)
    c_rear = mdp.contacts(env)[:, :2]
    missing = torch.where(is_moving_cmd(env), ~c_rear.any(dim=-1), ~c_rear.all(dim=-1))
    return missing.float() * t.mode_active.float() * (t.progress > 0.98).float()


def stance_reference_standing(env, std: float = 0.35) -> torch.Tensor:
    """Keep rear legs near symmetric standing geometry when stationary (not fighting walk stride)."""
    return mdp.stance_reference(env, std=std) * (~is_moving_cmd(env)).float()


def balance_standing(env, std: float = 0.10) -> torch.Tensor:
    """Keep whole-body COM centered between rear feet when stationary (released for lateral weight shift while stepping)."""
    return mdp.support_balance(env, std=std) * (~is_moving_cmd(env)).float()


def lateral_velocity_penalty(env) -> torch.Tensor:
    """Penalize sideways crabbing velocity (vy) during bipedal walking."""
    t = walk_term(env)
    hv = mdp.heading_velocity(env)
    return (hv[:, 1] - t.velocity[:, 1]).square() * t.ever_ready.float() * t.mode_active.float()


def gait_contact(env, duty_factor: float = 0.55) -> torch.Tensor:
    """Strict alternating bipedal contact shaping: strongly penalizes keeping the swing foot planted (anti-shuffle)."""
    t = walk_term(env)
    phase = torch.stack((t.phase, (t.phase + 0.5) % 1.0), dim=-1)
    stance = phase < duty_factor
    stance_win = (phase > 0.04) & (phase < duty_factor - 0.04)
    swing_win = (phase > duty_factor + 0.04) & (phase < 0.96)
    actual = mdp.contacts(env)[:, :2]
    # Stance window: +0.5 planted, -0.5 lifted.
    # Swing window:  +1.0 cleanly lifted, -1.0 glued to floor (kills double-support shuffling).
    stance_score = torch.where(actual, 0.5, -0.5) * stance_win.float()
    swing_score = torch.where(~actual, 1.0, -1.0) * swing_win.float()
    return (stance_score + swing_score).mean(dim=-1) * is_moving_cmd(env).float() * walking_support(env)


def swing_clearance(env, target_height: float = 0.075, duty_factor: float = 0.55) -> torch.Tensor:
    """Reward vertical foot lift of the scheduled swing foot ONLY while the opposite rear foot supports."""
    t = walk_term(env)
    phase = torch.stack((t.phase, (t.phase + 0.5) % 1.0), dim=-1)
    swing = (phase > duty_factor + 0.04) & (phase < 0.96)
    c_rear = mdp.contacts(env)[:, :2]
    opp_contact = torch.stack((c_rear[:, 1], c_rear[:, 0]), dim=-1)
    feet_h = (mdp.feet_pos_w(env)[:, :2, 2] - env.scene.env_origins[:, None, 2] - FOOT_RADIUS).clamp_min(0.0)
    clearance = (feet_h / target_height).clamp(0.0, 1.0)
    return (clearance * swing.float() * opp_contact.float()).sum(dim=-1) * is_moving_cmd(env).float() * walking_support(env)


def biped_air_time(env, min_air: float = 0.05, target_air: float = 0.25) -> torch.Tensor:
    """Non-negative reward on touchdown for genuine alternating swing steps (never penalizes short early lifts)."""
    sensor = env.scene["feet"]
    perm = mdp._foot_sensor_perm(env)[:2]  # rear feet (RL, RR)
    last_air = sensor.data.last_air_time[:, perm]
    cur_contact = sensor.data.current_contact_time[:, perm]
    first_contact = (cur_contact > 0.0) & (cur_contact <= env.step_dt * 1.5)
    span = max(target_air - min_air, 1.0e-3)
    rew = (((last_air - min_air) / span).clamp(0.0, 1.0) * first_contact.float()).sum(dim=-1)
    return rew * is_moving_cmd(env).float() * walking_support(env)


def walk_angular_quiet(env) -> torch.Tensor:
    """Damp roll/pitch wobble and yaw oscillation around commanded world-Z yaw rate."""
    t = walk_term(env)
    ang_w = env.scene["robot"].data.root_link_ang_vel_w
    roll_pitch_sq = ang_w[:, :2].square().sum(dim=-1)
    yaw_err_sq = (ang_w[:, 2] - t.velocity[:, 2]).square()
    return (roll_pitch_sq + 1.5 * yaw_err_sq) * t.ever_ready.float() * t.mode_active.float()


def pre_walk_drift_penalty(env) -> torch.Tensor:
    """Suppress drifting before upright standing is latched."""
    t = walk_term(env)
    hv = mdp.heading_velocity(env)
    return hv[:, :2].square().sum(dim=-1) * t.mode_active.float() * (t.progress > 0.65).float() * (~t.ever_ready).float()


def walk_fall(env) -> torch.Tensor:
    """Slightly more permissive pitch lean during active stepping while preserving strict safety."""
    g = env.scene["robot"].data.projected_gravity_b
    t = walk_term(env)
    h = mdp.height(env)
    tipped_backward = g[:, 2] > 0.40
    rolled_sideways = g[:, 1].abs() > 0.80
    nose_dived = g[:, 0] > 0.45
    collapsed_low = h < 0.18
    dropped_from_stand = t.ever_ready & t.mode_active & (t.progress > 0.98) & ((g[:, 0] > -0.45) | (h < 0.30))
    return collapsed_low | rolled_sideways | tipped_backward | nose_dived | dropped_from_stand
