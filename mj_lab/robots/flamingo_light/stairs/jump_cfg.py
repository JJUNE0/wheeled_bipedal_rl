"""TRAINING_SIM: Flamingo Light v7.3 flat driving + binary button-triggered in-place & running jump.

Hardware & deployment contract (100% compatible with existing 69-dim SDK / sim2sim):
- XML: flamingo_light_v01_2_2.xml (front nose pins ON, simulated shoulder stops disabled).
- Actuators: PacketPd (effective kp=86.3 / kd=1.2 / 30 Nm shoulder, kd=0.92 / 17 Nm wheel,
  10..30 ms delay DR) + real-hardware wheel friction/damping DR + widened shoulder DR for safe
  pre-SysID real-hardware jump testing.
- Actions (4-dim): BrakedShoulderAction clip(-0.40 + 0.48*a, -0.77, +0.07) + wheel velocity (+/-10 rad/s).
- Actor obs (69-dim = 23 x 3 history): reuses the unused command[1] (vy) slot as a binary jump button:
    * command[1] == 0.0: flat standstill / driving / braking (flat_s2 quality)
    * command[1] == 1.0: instantaneous jump trigger (in-place when vx=0, forward running jump when vx>0)
  Matches sdk/flamingo_light/f4_light_sdk/extensions/observation.py bit-for-bit (near_zero already
  checks abs(command[1]) <= 0.02 so wheel_position_error auto-releases during jumps).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as native
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer.viewer_config import ViewerConfig

from ..common import mdp
from ..common.robot_cfg import (
    DEFAULT_SHOULDER_Q,
    NOMINAL_BASE_HEIGHT,
    SHOULDER_JOINTS,
    WHEEL_JOINTS,
    WHEEL_RADIUS,
    WHEELS,
)
from .stair_cfg import (
    DELAY_LAGS,
    SHOULDER_EFFORT,
    SHOULDER_KD_EFF,
    SHOULDER_KP_EFF,
    WHEEL_EFFORT,
    WHEEL_KD_EFF,
    _make_v73_terminations,
    build_critic_obs,
    build_policy_obs,
    excessive_tilt_penalty,
    make_sensors,
    make_v73_actions,
    make_v73_robot_cfg,
    moving_flat_caster_contact,
    moving_flat_standing_posture,
    randomize_mass_and_inertia_v9,
    randomize_motors_v73,
    shoulder_limit_penalty,
    zero_command_oscillation_l2,
    zero_command_stillness_exp,
)

__all__ = [
    "JumpVelocityCommandCfg",
    "JumpVelocityCommand",
    "JumpCycleReward",
    "FlamingoJumpEnvCfg",
]


# ---------------------------------------------------------------------------
# 1. Command Generator: command[1] (vy slot) = binary jump button (0.0 or 1.0)
# ---------------------------------------------------------------------------

@dataclass(kw_only=True)
class JumpVelocityCommandCfg(mdp.VelocityCommandCfg):
    """Flat driving + braking + button-triggered in-place & forward running jump command generator.

    - command[:, 0]: vx (ramped at ramp_rate = 1.0 m/s^2)
    - command[:, 1]: jump_cmd in {0.0, 1.0} (STEPPED instantaneously like a gamepad button)
    - command[:, 2]: wz (ramped at yaw_ramp_rate = 2.0 rad/s^2)
    """

    yaw_ramp_rate: float = 2.0
    jump_trigger_value: float = 1.0
    in_place_jump_prob: float = 0.42
    running_jump_prob: float = 0.33
    running_jump_vx_range: tuple[float, float] = (0.15, 0.55)
    low_speed_prob: float = 0.25
    low_speed_range: tuple[float, float] = (0.06, 0.22)
    pulse_delay_range: tuple[float, float] = (0.7, 1.4)
    pulse_duration_range: tuple[float, float] = (0.36, 0.48)
    long_hold_prob: float = 0.0
    long_hold_duration_range: tuple[float, float] = (1.5, 2.4)

    def build(self, env):
        cmd = super().build(env)
        return JumpVelocityCommand(self, env) if type(cmd) is mdp.VelocityCommand else cmd


class JumpVelocityCommand(mdp.VelocityCommand):
    def __init__(self, cfg: JumpVelocityCommandCfg, env):
        super().__init__(cfg, env)
        n = self.num_envs
        dev = self.device
        self.pending_jump_h = torch.zeros(n, device=dev)
        self.pulse_delay_s = torch.zeros(n, device=dev)
        self.pulse_dur_s = torch.zeros(n, device=dev)
        self.segment_elapsed_s = torch.zeros(n, device=dev)
        self.manual_override = False

    def _update_metrics(self):
        if isinstance(self._dt, (float, int)) and self._dt == 0:
            return
        d = mdp.data(self._env)
        divisor = self.cfg.resampling_time_range[1] / self._env.step_dt
        active = self._dt > 0 if torch.is_tensor(self._dt) else 1.0
        target_xy = torch.stack((self.command[:, 0], torch.zeros_like(self.command[:, 0])), dim=1)
        self.metrics["error_vel_xy"] += (target_xy - d.root_link_lin_vel_b[:, :2]).norm(dim=1) * active / divisor
        self.metrics["error_vel_yaw"] += (self.command[:, 2] - d.root_link_ang_vel_b[:, 2]).abs() * active / divisor

    def reset(self, env_ids):
        self.pending_jump_h[env_ids] = 0.0
        self.pulse_delay_s[env_ids] = 0.0
        self.pulse_dur_s[env_ids] = 0.0
        self.segment_elapsed_s[env_ids] = 0.0
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        u = torch.rand(n, device=dev)
        p_in = self.cfg.in_place_jump_prob
        p_run = self.cfg.running_jump_prob

        is_in_place = u < p_in
        is_running = (u >= p_in) & (u < p_in + p_run)
        is_flat = ~(is_in_place | is_running)

        vx = torch.zeros(n, device=dev)
        wz = torch.zeros(n, device=dev)
        jump_h = torch.zeros(n, device=dev)

        # 1) Pure flat driving / braking / standing (jump_cmd = 0)
        if is_flat.any():
            nf = int(is_flat.sum().item())
            f_vx = torch.empty(nf, device=dev).uniform_(*self.cfg.lin_vel_x)
            f_wz = torch.empty(nf, device=dev).uniform_(*self.cfg.ang_vel_z)
            f_straight = torch.rand(nf, device=dev) < self.cfg.rel_straight_envs
            f_standing = torch.rand(nf, device=dev) < self.cfg.rel_standing_envs
            f_wz = torch.where(f_straight, torch.zeros_like(f_wz), f_wz)
            f_low = (~f_standing) & (torch.rand(nf, device=dev) < self.cfg.low_speed_prob)
            if f_low.any():
                f_vx = torch.where(f_low, torch.empty(nf, device=dev).uniform_(*self.cfg.low_speed_range), f_vx)
                f_wz = torch.where(f_low, torch.zeros_like(f_wz), f_wz)
            f_vx = torch.where(f_standing, torch.zeros_like(f_vx), f_vx)
            f_wz = torch.where(f_standing, torch.zeros_like(f_wz), f_wz)
            vx[is_flat] = f_vx
            wz[is_flat] = f_wz

        # 2) In-place vertical jump (vx = 0, wz = 0, binary button pulse jump_cmd = 1.0)
        if is_in_place.any():
            jump_h[is_in_place] = self.cfg.jump_trigger_value

        # 3) Forward running jump (vx in [0.15, 0.55], wz = 0, binary button pulse jump_cmd = 1.0)
        if is_running.any():
            nr = int(is_running.sum().item())
            vx[is_running] = torch.empty(nr, device=dev).uniform_(*self.cfg.running_jump_vx_range)
            jump_h[is_running] = self.cfg.jump_trigger_value

        self.target[env_ids, 0] = vx
        self.target[env_ids, 1] = 0.0  # Instantaneous pulse is driven by pending_jump_h below
        self.target[env_ids, 2] = wz

        self.pending_jump_h[env_ids] = jump_h
        self.pulse_delay_s[env_ids] = torch.empty(n, device=dev).uniform_(*self.cfg.pulse_delay_range)
        short_dur = torch.empty(n, device=dev).uniform_(*self.cfg.pulse_duration_range)
        long_dur = torch.empty(n, device=dev).uniform_(*self.cfg.long_hold_duration_range)
        is_long = torch.rand(n, device=dev) < self.cfg.long_hold_prob
        self.pulse_dur_s[env_ids] = torch.where(is_long, long_dur, short_dur)
        self.segment_elapsed_s[env_ids] = 0.0

    def _update_command(self, env_ids=None):
        if self.manual_override:
            self.update_stop_state(env_ids)
            return
        ids = slice(None) if env_ids is None else env_ids
        dt = self._dt if isinstance(self._dt, (float, int)) else self._dt[ids]
        elapsed = self._env.episode_length_buf[ids] * self._env.step_dt
        ready = elapsed >= self.cfg.initial_phase_time

        self.segment_elapsed_s[ids] = torch.where(
            ready, self.segment_elapsed_s[ids] + dt, torch.zeros_like(self.segment_elapsed_s[ids])
        )

        old = self._command[ids]
        target = self.target[ids]
        if self.cfg.ramp_rate > 0:
            lim_x = self.cfg.ramp_rate * dt
            lim_z = self.cfg.yaw_ramp_rate * dt
            vx_cur = old[:, 0] + (target[:, 0] - old[:, 0]).clamp(-lim_x, lim_x)
            wz_cur = old[:, 2] + (target[:, 2] - old[:, 2]).clamp(-lim_z, lim_z)
        else:
            vx_cur = target[:, 0].clone()
            wz_cur = target[:, 2].clone()

        # Instantaneous button-style jump pulse on command[:, 1] (zero ramp, matches real gamepad).
        seg_t = self.segment_elapsed_s[ids]
        dly = self.pulse_delay_s[ids]
        dur = self.pulse_dur_s[ids]
        pulse_on = ready & (self.pending_jump_h[ids] > 0.5) & (seg_t >= dly) & (seg_t < dly + dur)
        jump_cur = torch.where(pulse_on, self.pending_jump_h[ids], torch.zeros_like(vx_cur))

        new_cmd = torch.stack((vx_cur, jump_cur, wz_cur), dim=1)
        self._command[ids] = torch.where(ready[:, None], new_cmd, 0.0)
        self.update_stop_state(env_ids)


# ---------------------------------------------------------------------------
# 2. Jump State Machine & Gated Flat Rewards
# ---------------------------------------------------------------------------

def _both_wheel_clearance(env) -> torch.Tensor:
    """Minimum ground clearance across BOTH wheels (m). Strictly 0 unless BOTH wheels leave ground."""
    d = mdp.data(env)
    wheel_ids = [env.scene["robot"].body_names.index(w) for w in WHEELS]
    wheel_z = d.body_link_pos_w[:, wheel_ids, 2] - env.scene.env_origins[:, 2:3]
    return (wheel_z - WHEEL_RADIUS).clamp_min(0.0).amin(dim=1)


def _in_jump_window(env) -> torch.Tensor:
    if "jump_cycle" in env.reward_manager._term_names:
        return env.reward_manager.get_term_cfg("jump_cycle").func.in_jump_window
    return mdp.velocity(env).command[:, 1] > 0.5


def _in_flight_window(env) -> torch.Tensor:
    """True only while jump button is held or jump is in active pre-touchdown flight (NOT during post-landing absorb)."""
    if "jump_cycle" in env.reward_manager._term_names:
        return env.reward_manager.get_term_cfg("jump_cycle").func.in_flight_window
    return mdp.velocity(env).command[:, 1] > 0.5


class JumpCycleReward:
    """Simple button-triggered counter-movement 2-wheel jump state machine (in-place and running).

    Per button trigger (command[:, 1] > 0.5):
    1. Crouch bootstrap (+0.50 one-time monotonic crouch depth, caster-free).
    2. Explosive upward takeoff speed (+1.50 one-time monotonic vz up to 2.0 m/s).
    3. True CoM vertical launch (+4.00 one-time monotonic base_z rise above 0.285 m -> 0.42+ m;
       prevents lazy knee-tuck hops that keep base_z flat at 0.287 m).
    4. Both-wheel ground clearance (+5.00 one-time monotonic min(wheel_L, wheel_R) up to 0.27 m).
    5. Clean upright 2-wheel landing completion (+10.0 * jump_quality * spot_factor), scaling
       monotonically with both CoM apex rise and both-wheel clearance (no narrow height-matching cliff).
    6. Keeps in_jump_window active through 0.40s landing absorption so flat penalties never fight takeoff/landing.
    """

    def __init__(self, cfg, env):
        del cfg
        n = env.num_envs
        dev = env.device
        self.cycle_active = torch.zeros(n, dtype=torch.bool, device=dev)
        self.cycle_done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_launched = torch.zeros(n, dtype=torch.bool, device=dev)
        self.air_ticks = torch.zeros(n, dtype=torch.long, device=dev)
        self.has_touched_down = torch.zeros(n, dtype=torch.bool, device=dev)
        self.crouch_peak = torch.zeros(n, device=dev)
        self.vz_peak = torch.zeros(n, device=dev)
        self.apex_peak_frac = torch.zeros(n, device=dev)
        self.apex_peak_rise_m = torch.zeros(n, device=dev)
        self.clr_peak_frac = torch.zeros(n, device=dev)
        self.clr_peak_m = torch.zeros(n, device=dev)
        self.landing_ticks = torch.zeros(n, dtype=torch.long, device=dev)
        self.off_s = torch.zeros(n, device=dev)
        self.hold_cooldown_s = torch.zeros(n, device=dev)
        self.post_cmd_s = torch.zeros(n, device=dev)
        self.absorb_s = torch.zeros(n, device=dev)
        self.in_jump_window = torch.zeros(n, dtype=torch.bool, device=dev)
        self.in_flight_window = torch.zeros(n, dtype=torch.bool, device=dev)
        self.takeoff_xy = torch.zeros((n, 2), device=dev)
        self.in_place_jump = torch.zeros(n, dtype=torch.bool, device=dev)
        # Live metrics
        self.jumps_completed = torch.zeros(n, dtype=torch.long, device=dev)
        self.last_peak_m = torch.zeros(n, device=dev)
        self.last_apex_rise_m = torch.zeros(n, device=dev)
        self.airborne_now = torch.zeros(n, dtype=torch.bool, device=dev)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.cycle_active[ids] = False
        self.cycle_done[ids] = False
        self.has_launched[ids] = False
        self.air_ticks[ids] = 0
        self.has_touched_down[ids] = False
        self.crouch_peak[ids] = 0.0
        self.vz_peak[ids] = 0.0
        self.apex_peak_frac[ids] = 0.0
        self.apex_peak_rise_m[ids] = 0.0
        self.clr_peak_frac[ids] = 0.0
        self.clr_peak_m[ids] = 0.0
        self.landing_ticks[ids] = 0
        self.off_s[ids] = 0.0
        self.hold_cooldown_s[ids] = 0.0
        self.post_cmd_s[ids] = 0.0
        self.absorb_s[ids] = 0.0
        self.in_jump_window[ids] = False
        self.in_flight_window[ids] = False
        self.takeoff_xy[ids] = 0.0
        self.in_place_jump[ids] = False
        self.jumps_completed[ids] = 0
        self.last_peak_m[ids] = 0.0
        self.last_apex_rise_m[ids] = 0.0
        self.airborne_now[ids] = False

    def __call__(self, env) -> torch.Tensor:
        dt = env.step_dt
        d, v = mdp.data(env), mdp.velocity(env)
        cmd = v.command
        cmd_on = cmd[:, 1] > 0.5
        up = mdp.upright(env)
        g_z = (-d.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
        tilt = torch.acos(g_z)

        joint_names = env.scene["robot"].joint_names
        sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
        q_sh = d.joint_pos[:, sh_ids]
        q_mean = q_sh.mean(dim=1)
        wheel_fz = (-torch.nan_to_num(env.scene["feet"].data.force[..., 2], nan=0.0)).clamp_min(0.0)
        caster_fz = (-torch.nan_to_num(env.scene["casters"].data.force[..., 2], nan=0.0)).clamp_min(0.0).sum(dim=1)
        both_clr = _both_wheel_clearance(env)
        base_z = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        vz_w = d.root_link_lin_vel_w[:, 2]

        # Cooldown logic: release cycle_done after button release (0.30s) or long continuous hold (1.2s).
        self.off_s = torch.where(cmd_on, torch.zeros_like(self.off_s), self.off_s + dt)
        self.hold_cooldown_s = torch.where(
            self.cycle_done & cmd_on, self.hold_cooldown_s + dt, torch.zeros_like(self.hold_cooldown_s)
        )
        rearm = (self.off_s >= 0.30) | (self.hold_cooldown_s >= 1.20)
        self.cycle_done = torch.where(rearm, False, self.cycle_done)
        self.absorb_s = (self.absorb_s - dt).clamp_min(0.0)

        # Start a new jump cycle when jump button turns on and previous cycle is re-armed.
        newly_started = cmd_on & (~self.cycle_active) & (~self.cycle_done)
        self.cycle_active = self.cycle_active | newly_started
        self.has_launched = torch.where(newly_started, False, self.has_launched)
        self.air_ticks = torch.where(newly_started, 0, self.air_ticks)
        self.has_touched_down = torch.where(newly_started, False, self.has_touched_down)
        self.crouch_peak = torch.where(newly_started, 0.0, self.crouch_peak)
        self.vz_peak = torch.where(newly_started, 0.0, self.vz_peak)
        self.apex_peak_frac = torch.where(newly_started, 0.0, self.apex_peak_frac)
        self.apex_peak_rise_m = torch.where(newly_started, 0.0, self.apex_peak_rise_m)
        self.clr_peak_frac = torch.where(newly_started, 0.0, self.clr_peak_frac)
        self.clr_peak_m = torch.where(newly_started, 0.0, self.clr_peak_m)
        self.landing_ticks = torch.where(newly_started, 0, self.landing_ticks)
        self.post_cmd_s = torch.where(newly_started, 0.0, self.post_cmd_s)
        self.takeoff_xy = torch.where(newly_started[:, None], d.root_link_pos_w[:, :2], self.takeoff_xy)
        self.in_place_jump = torch.where(newly_started, cmd[:, 0].abs() <= 0.03, self.in_place_jump)

        # Abort stale cycle if button turned off > 1.4s ago without completing a jump.
        self.post_cmd_s = torch.where(
            self.cycle_active & (~cmd_on), self.post_cmd_s + dt, torch.zeros_like(self.post_cmd_s)
        )
        timed_out = self.cycle_active & (self.post_cmd_s >= 1.40)
        self.cycle_active = self.cycle_active & (~timed_out)

        active = self.cycle_active & (up > 0.0)

        # 1) One-time monotonic GROUNDED crouch depth bootstrap (both wheels loaded -> blocks free-fall leg yank!).
        # DEFAULT_SHOULDER_Q = -0.62; casters touch ground near q_sh = 0.00 -> target deep crouch at -0.06 (+0.56 rad)
        # so takeoff crouch (q ~ -0.06) is well separated from landing knee absorption (q ~ -0.32).
        both_wheels_grounded = (wheel_fz[:, 0] >= 5.0) & (wheel_fz[:, 1] >= 5.0)
        in_flight_phase = active & (~self.has_touched_down)

        crouch_frac = ((q_mean - DEFAULT_SHOULDER_Q) / 0.56).clamp(0.0, 1.0)
        crouch_ok = in_flight_phase & (~self.has_launched) & both_wheels_grounded & (caster_fz < 3.0)
        crouch_gain = torch.where(crouch_ok, (crouch_frac - self.crouch_peak).clamp_min(0.0), 0.0)
        self.crouch_peak = self.crouch_peak + crouch_gain

        # 2) One-time monotonic explosive upward takeoff speed THROUGH standing height (base_z >= 0.255 m).
        # Calibrated to real CHN4 SysID physics (vz ceiling ~1.65-1.85 m/s with arm=0.04 & 4-Q Back-EMF).
        vz_frac = ((vz_w - 0.30) / 1.45).clamp(0.0, 1.10)
        vz_ok = in_flight_phase & (base_z >= 0.255) & (caster_fz < 3.0)
        vz_gain = torch.where(vz_ok, (vz_frac - self.vz_peak).clamp_min(0.0), 0.0)
        self.vz_peak = self.vz_peak + vz_gain

        # 3) One-time monotonic true CoM apex rise with strict 0.295 m floor (exact v4 gate!).
        # Shallow +3.5 cm hop (0.305 m) scores only 0.12, forcing deep crouch for full real CHN4 apex (0.34-0.38 m).
        apex_rise = (base_z - NOMINAL_BASE_HEIGHT).clamp_min(0.0)
        apex_frac = ((base_z - 0.295) / 0.085).clamp(0.0, 1.25)
        apex_gain = torch.where(in_flight_phase, (apex_frac - self.apex_peak_frac).clamp_min(0.0), 0.0)
        self.apex_peak_frac = self.apex_peak_frac + apex_gain
        self.apex_peak_rise_m = torch.where(in_flight_phase, torch.maximum(self.apex_peak_rise_m, apex_rise), self.apex_peak_rise_m)

        # 4) One-time monotonic BOTH-wheel ground clearance ONLY during true single-hop flight (base_z >= 0.285 m).
        true_flight = in_flight_phase & ((base_z >= 0.285) | self.has_launched)
        clr_frac = ((both_clr - 0.04) / 0.21).clamp(0.0, 1.15)
        clr_gain = torch.where(true_flight, (clr_frac - self.clr_peak_frac).clamp_min(0.0), 0.0)
        self.clr_peak_frac = self.clr_peak_frac + clr_gain
        self.clr_peak_m = torch.where(true_flight, torch.maximum(self.clr_peak_m, both_clr), self.clr_peak_m)

        # Latch launch & track clear air ticks; strict 0.295 m / 4.5 cm gate blocks lazy shallow-crouch hops.
        self.has_launched = self.has_launched | (in_flight_phase & (base_z >= 0.295) & (both_clr >= 0.045))
        self.air_ticks = torch.where(
            active & self.has_launched & (~both_wheels_grounded), self.air_ticks + 1, self.air_ticks
        )
        self.has_touched_down = self.has_touched_down | (
            active & self.has_launched & (self.air_ticks >= 3) & both_wheels_grounded
        )
        # Penalize bouncing back into the air or blasting upward (vz > 0.55 m/s) during post-landing recovery.
        rebound_pen = torch.where(
            active & self.has_touched_down & (~both_wheels_grounded), 6.0, 0.0
        )
        post_land_blast = torch.where(
            (self.absorb_s > 0.0) & (~cmd_on),
            (vz_w - 0.55).clamp_min(0.0).square() * 4.0,
            0.0,
        )
        self.airborne_now = (both_clr >= 0.025) & (base_z >= 0.285)

        # 5) Convex clean upright 2-wheel landing completion bonus (strongly favors 22-25cm full jump over 14cm hop).
        clean_touch = (
            active
            & self.has_launched
            & both_wheels_grounded
            & (caster_fz < 3.0)
            & (tilt < 0.38)
        )
        self.landing_ticks = torch.where(clean_touch, self.landing_ticks + 1, 0)
        completed = active & (self.landing_ticks >= 5)

        jump_quality = (
            0.45 * self.apex_peak_frac.clamp(0.0, 1.15) + 0.55 * self.clr_peak_frac.clamp(0.0, 1.15)
        ).clamp(0.0, 1.15)
        land_xy_err = (d.root_link_pos_w[:, :2] - self.takeoff_xy).norm(dim=1)
        spot_acc = torch.where(self.in_place_jump, torch.exp(-(land_xy_err / 0.28).square()), torch.ones_like(land_xy_err))
        complete_bonus = torch.where(completed, 14.0 * jump_quality.pow(1.5) * (0.75 + 0.25 * spot_acc), 0.0)

        # Record metrics & close cycle cleanly with 0.40s landing absorption window.
        self.jumps_completed = self.jumps_completed + completed.long()
        self.last_peak_m = torch.where(completed, self.clr_peak_m, self.last_peak_m)
        self.last_apex_rise_m = torch.where(completed, self.apex_peak_rise_m, self.last_apex_rise_m)
        self.cycle_active = torch.where(completed, False, self.cycle_active)
        self.cycle_done = torch.where(completed, True, self.cycle_done)
        self.absorb_s = torch.where(completed, 0.40, self.absorb_s)

        self.in_jump_window = cmd_on | self.cycle_active | (self.absorb_s > 0.0)
        self.in_flight_window = cmd_on | (self.cycle_active & (~self.has_touched_down))

        event_rew = (
            1.20 * crouch_gain
            + 2.00 * vz_gain
            + 6.00 * apex_gain
            + 7.00 * clr_gain
            + complete_bonus
        ) / dt
        return event_rew - rebound_pen - post_land_blast


def jump_track_lin_vel_x_exp(env, std: float = 0.5) -> torch.Tensor:
    """Track command[:, 0] forward speed and 0.0 lateral speed (command[:, 1] is jump_cmd, NOT vy!)."""
    d, v, up = mdp.data(env), mdp.velocity(env), mdp.upright(env)
    vx_err_sq = (v.command[:, 0] - d.root_link_lin_vel_b[:, 0]).square()
    vy_err_sq = d.root_link_lin_vel_b[:, 1].square()
    return torch.exp(-(vx_err_sq + vy_err_sq) / (std * std)) * up


def jump_orientation_l2(env, jump_pitch_scale: float = 0.35) -> torch.Tensor:
    """Keep roll flat at all times; relax pitch slightly during crouch/launch/landing."""
    g = mdp.data(env).projected_gravity_b
    in_jump = _in_jump_window(env)
    pitch_scale = torch.where(in_jump, jump_pitch_scale, 1.0)
    return (pitch_scale * g[:, 0].square() + g[:, 1].square()) * mdp.upright(env)


def jump_ang_vel_xy_l2(env, jump_scale: float = 0.30) -> torch.Tensor:
    """Strong flat roll/pitch rate damping; relaxed during dynamic jump launch/landing."""
    w = mdp.data(env).root_link_ang_vel_b[:, :2].square().sum(dim=1)
    scale = torch.where(_in_jump_window(env), jump_scale, 1.0)
    return w * scale * mdp.upright(env)


def jump_action_rate_l2(env, jump_scale: float = 0.25) -> torch.Tensor:
    """Smooth flat standstill; allow crisp explosive shoulder push-off during jumps."""
    rate = (env.action_manager.action - env.action_manager.prev_action).square().sum(dim=1)
    scale = torch.where(_in_jump_window(env), jump_scale, 1.0)
    return rate * scale


def flat_only_reward(env, kind: str, target_height: float = NOMINAL_BASE_HEIGHT) -> torch.Tensor:
    """Apply flat-ground posture/height penalties ONLY outside active jump + landing-absorb windows."""
    val = mdp.reward(env, kind=kind, target_height=target_height)
    return torch.where(_in_jump_window(env), torch.zeros_like(val), val)


def non_flight_airborne_penalty(env) -> torch.Tensor:
    """Penalize leaving the ground on flat AND on post-landing rebounds (active immediately after touchdown)."""
    val = mdp.reward(env, kind="flat_ground_airborne")
    return torch.where(_in_flight_window(env), torch.zeros_like(val), val)


def flat_only_standing_posture(env) -> torch.Tensor:
    val = moving_flat_standing_posture(env, always_flat=True)
    return torch.where(_in_jump_window(env), torch.zeros_like(val), val)


def flat_only_zero_oscillation(env) -> torch.Tensor:
    """Suppress standstill oscillation penalty during airborne flight & 0.40s landing absorption."""
    val = zero_command_oscillation_l2(env)
    return torch.where(_in_jump_window(env), torch.zeros_like(val), val)


def flat_only_zero_wheel_action(env) -> torch.Tensor:
    """Suppress standstill wheel-action integral penalty during jump flight & landing absorption."""
    v = mdp.velocity(env)
    in_jump = _in_jump_window(env)
    v.wheel_integral[:] = torch.where(in_jump, 0.0, v.wheel_integral)
    val = mdp.reward(env, kind="zero_command_wheel_action")
    return torch.where(in_jump, torch.zeros_like(val), val)


def metric_jumps_completed(env) -> torch.Tensor:
    return env.reward_manager.get_term_cfg("jump_cycle").func.jumps_completed.float()


def metric_peak_jump_cm(env) -> torch.Tensor:
    fn = env.reward_manager.get_term_cfg("jump_cycle").func
    done = fn.jumps_completed > 0
    if done.any():
        mean_cm = fn.last_peak_m[done].mean() * 100.0
        return torch.where(done, fn.last_peak_m * 100.0, mean_cm)
    return torch.zeros_like(fn.last_peak_m)


def metric_peak_apex_cm(env) -> torch.Tensor:
    fn = env.reward_manager.get_term_cfg("jump_cycle").func
    done = fn.jumps_completed > 0
    if done.any():
        mean_cm = fn.last_apex_rise_m[done].mean() * 100.0
        return torch.where(done, fn.last_apex_rise_m * 100.0, mean_cm)
    return torch.zeros_like(fn.last_apex_rise_m)


def metric_jump_airborne_frac(env) -> torch.Tensor:
    return env.reward_manager.get_term_cfg("jump_cycle").func.airborne_now.float()


# ---------------------------------------------------------------------------
# 3. Domain Randomization (flat_s2 real-hw wheel DR + widened shoulder DR)
# ---------------------------------------------------------------------------

def _make_jump_events(play: bool) -> dict:
    """Real CHN4 hardware DR centered on SysID from run_20261215_012830 (wheel) & 144731 (19 jumps)."""
    events = {
        "physics_material": EventTermCfg(
            func=dr.geom_friction,
            mode="startup",
            params={"ranges": (0.40, 1.30) if not play else (0.90, 0.90)},
        ),
        "base_mass_and_inertia": EventTermCfg(
            func=randomize_mass_and_inertia_v9,
            mode="startup",
            params={
                # Real CHN4 robot is ~8.73 kg (base_link +3.5 kg over 5.23 kg URDF; DR 7.7..10.0 kg).
                "mass_add_range": (2.5, 4.8) if not play else (3.5, 3.5),
                "link_mass_scale_range": (0.88, 1.12) if not play else (1.0, 1.0),
                "inertia_scale_range": (0.88, 1.12) if not play else (1.0, 1.0),
            },
        ),
        "add_base_com": EventTermCfg(
            func=dr.body_ipos,
            mode="startup",
            params={
                "ranges": (-0.02, 0.02) if not play else (0.0, 0.0),
                "operation": "add",
                "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            },
        ),
        "reset_base": EventTermCfg(
            func=native.reset_root_state_uniform,
            mode="reset",
            params=(
                {
                    "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
                    "velocity_range": {axis: (-0.2, 0.2) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
                }
                if not play
                else {
                    "pose_range": {},
                    "velocity_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
                }
            ),
        ),
        "reset_joints": EventTermCfg(
            func=mdp.reset_joints,
            mode="reset",
            params={"shoulder_offset_range": (-0.06, 0.08) if not play else (0.0, 0.0)},
        ),
        "randomize_motors": EventTermCfg(
            func=randomize_motors_v73,
            mode="reset",
            params={
                # Real CHN4 SysID centered (play=exact CHN4) with wider lower edge for light/cool motors:
                # sh_kp=81.5 (DR 75..94), sh_kd=1.12 (DR 0.95..1.55), 4-Q Back-EMF=1.65 (DR 0.8..2.2),
                # wh_kd=0.84 (DR 0.70..1.39), delay=15ms (DR 10..25ms).
                "sh_kp_range": (0.92, 1.15) if not play else (1.0, 1.0),
                "sh_kd_range": (0.85, 1.38) if not play else (1.0, 1.0),
                "wh_kd_range": (0.83, 1.65) if not play else (1.0, 1.0),
                "sh_emf_range": (0.80, 2.20) if not play else (1.65, 1.65),
                "min_lag": 2 if not play else 3,
                "max_lag": 5 if not play else 3,
            },
        ),
        "wheel_frictionloss": EventTermCfg(
            func=dr.joint_friction,
            mode="startup",
            params={
                "ranges": (0.0, 0.28) if not play else (0.15, 0.15),
                "operation": "abs",
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
            },
        ),
        "wheel_damping": EventTermCfg(
            func=dr.joint_damping,
            mode="startup",
            params={
                "ranges": (0.0, 0.08) if not play else (0.042, 0.042),
                "operation": "abs",
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
            },
        ),
        "shoulder_armature": EventTermCfg(
            func=dr.joint_armature,
            mode="startup",
            params={
                # Measured real CHN4 mid-air reflected inertia: arm ~ 0.040 kg*m^2 (DR 0.018..0.052).
                "ranges": (0.018, 0.052) if not play else (0.040, 0.040),
                "operation": "abs",
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_shoulder_joint"),
            },
        ),
        "shoulder_frictionloss": EventTermCfg(
            func=dr.joint_friction,
            mode="startup",
            params={
                # Measured real CHN4 shoulder gearbox friction: ~2.0 Nm (DR 0.3..3.5 Nm cold->warm).
                "ranges": (0.3, 3.5) if not play else (2.0, 2.0),
                "operation": "abs",
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_shoulder_joint"),
            },
        ),
        "shoulder_damping": EventTermCfg(
            func=dr.joint_damping,
            mode="startup",
            params={
                # Measured real CHN4 shoulder viscous drag: ~0.45 Nm*s/rad (DR 0.10..0.80).
                "ranges": (0.10, 0.80) if not play else (0.45, 0.45),
                "operation": "abs",
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_shoulder_joint"),
            },
        ),
    }
    if not play:
        events["push_robot"] = EventTermCfg(
            func=native.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(10.0, 15.0),
            params={"velocity_range": {"x": (-0.35, 0.35), "y": (-0.35, 0.35)}},
        )
    return events


# ---------------------------------------------------------------------------
# 4. FlamingoJumpEnvCfg (mjlab:flamingo_v73_jump)
# ---------------------------------------------------------------------------

class FlamingoJumpEnvCfg(ManagerBasedRlEnvCfg):
    """Flamingo Light v7.3 flat driving + height-controlled in-place & running jump."""

    def __init__(
        self,
        num_envs: int = 4096,
        play: bool = False,
        *,
        shoulder_kp: float = 81.5,
        shoulder_kd: float = 1.12,
        shoulder_effort: float = 35.0,
        shoulder_armature: float = 0.040,
        shoulder_back_emf_slope: float = 1.65,
        wheel_kd: float = 0.84,
        wheel_effort: float = WHEEL_EFFORT,
        with_nose_pins: bool = True,
    ):
        decimation = 4
        rewards = {
            # 1. Jump state machine (evaluates first to update in_jump_window for gated flat terms)
            "jump_cycle": RewardTermCfg(func=JumpCycleReward, weight=1.0),
            # 2. Velocity tracking (tracks vx & vy=0; command[1] is jump_cmd!)
            "track_lin_vel_x_exp": RewardTermCfg(func=jump_track_lin_vel_x_exp, weight=2.0, params={"std": math.sqrt(0.25)}),
            "track_lin_vel_x_exp_2": RewardTermCfg(func=jump_track_lin_vel_x_exp, weight=0.5, params={"std": math.sqrt(0.0625)}),
            "track_lin_vel_x_exp_3": RewardTermCfg(func=jump_track_lin_vel_x_exp, weight=0.5, params={"std": math.sqrt(0.03125)}),
            "track_ang_vel_z_exp": RewardTermCfg(func=mdp.reward, weight=1.8, params={"kind": "track_ang_vel_z_exp", "std": 0.30}),
            "track_ang_vel_z_exp_tight": RewardTermCfg(func=mdp.reward, weight=0.8, params={"kind": "track_ang_vel_z_exp", "std": 0.12}),
            # 3. Gated flat posture/grounding terms (flat_ground_airborne turns back ON right after touchdown!)
            "lin_vel_z_l2": RewardTermCfg(func=flat_only_reward, weight=-3.0, params={"kind": "lin_vel_z_l2"}),
            "flat_ground_airborne": RewardTermCfg(func=non_flight_airborne_penalty, weight=-6.0),
            "base_height_l2": RewardTermCfg(func=flat_only_reward, weight=-12.0, params={"kind": "base_height_l2", "target_height": NOMINAL_BASE_HEIGHT}),
            "joint_deviation_shoulder": RewardTermCfg(func=flat_only_reward, weight=-0.6, params={"kind": "joint_deviation_shoulder"}),
            "moving_flat_posture": RewardTermCfg(func=flat_only_standing_posture, weight=-2.5),
            # 4. Always-active symmetry, uprightness, and pure 2-wheel takeoff/landing
            "ang_vel_xy_l2": RewardTermCfg(func=jump_ang_vel_xy_l2, weight=-0.50, params={"jump_scale": 0.30}),
            "flat_orientation_l2": RewardTermCfg(func=jump_orientation_l2, weight=-8.0, params={"jump_pitch_scale": 0.35}),
            "joint_mirror": RewardTermCfg(func=mdp.reward, weight=-2.5, params={"kind": "joint_mirror"}),
            "moving_caster_contact": RewardTermCfg(func=moving_flat_caster_contact, weight=-5.0, params={"always_flat": True}),
            # 5. Standstill stability (cmd == [0, 0, 0] only; oscillation/wheel-action gated off during landing absorb)
            "zero_command_position_drift": RewardTermCfg(func=mdp.reward, weight=2.0, params={"kind": "zero_command_position_drift"}),
            "zero_command_heading_drift": RewardTermCfg(func=mdp.reward, weight=1.5, params={"kind": "zero_command_heading_drift"}),
            "zero_command_wheel_action": RewardTermCfg(func=flat_only_zero_wheel_action, weight=-0.05),
            "zero_command_stillness": RewardTermCfg(
                func=zero_command_stillness_exp,
                weight=2.5,
                params={"default_sh": DEFAULT_SHOULDER_Q, "track_shoulder": True},
            ),
            "zero_command_oscillation": RewardTermCfg(func=flat_only_zero_oscillation, weight=-3.0),
            # 6. Hardware safety & smoothness
            "shoulder_limit_penalty": RewardTermCfg(func=shoulder_limit_penalty, weight=-4.5),
            "excessive_tilt": RewardTermCfg(func=excessive_tilt_penalty, weight=-4.0, params={"soft_rad": 0.50, "scale": 0.10}),
            "base_contact": RewardTermCfg(func=mdp.reward, weight=-6.0, params={"kind": "base_contact_penalty"}),
            "undesired_contacts": RewardTermCfg(func=mdp.reward, weight=-1.0, params={"kind": "undesired_contacts"}),
            "action_rate_l2": RewardTermCfg(func=jump_action_rate_l2, weight=-0.045, params={"jump_scale": 0.25}),
            "dof_torques_l2": RewardTermCfg(func=mdp.reward, weight=-2e-5, params={"kind": "joint_torques_l2"}),
            "dof_acc_l2": RewardTermCfg(func=mdp.reward, weight=-2.0e-7, params={"kind": "joint_acc_l2"}),
            "termination": RewardTermCfg(func=mdp.reward, weight=-200.0, params={"kind": "termination"}),
        }

        super().__init__(
            scene=SceneCfg(
                num_envs=num_envs,
                env_spacing=2.5,
                entities={
                    "robot": make_v73_robot_cfg(
                        shoulder_kp=shoulder_kp,
                        shoulder_kd=shoulder_kd,
                        shoulder_effort=shoulder_effort,
                        shoulder_armature=shoulder_armature,
                        shoulder_back_emf_slope=shoulder_back_emf_slope,
                        wheel_kd=wheel_kd,
                        wheel_effort=wheel_effort,
                        decimation=decimation,
                        with_nose_pins=with_nose_pins,
                    ),
                },
                terrain=TerrainEntityCfg(terrain_type="plane"),
                sensors=make_sensors(decimation=decimation),
            ),
            decimation=decimation,
            episode_length_s=18.0,
            auto_reset=False,
            sim=SimulationCfg(
                mujoco=MujocoCfg(timestep=0.005, cone="elliptic", iterations=30, ls_iterations=10),
                nconmax=64,
                njmax=256,
            ),
            viewer=ViewerConfig(
                height=540,
                width=720,
                distance=1.5,
                elevation=-15.0,
                azimuth=110.0,
                origin_type=ViewerConfig.OriginType.ASSET_ROOT,
                entity_name="robot",
            ),
            observations={
                "policy": build_policy_obs(play=play),
                "critic": build_critic_obs(),
            },
            actions=make_v73_actions(),
            rewards=rewards,
            events=_make_jump_events(play=play),
            commands={
                "base_velocity": JumpVelocityCommandCfg(
                    lin_vel_x=(-0.50, 0.60),
                    lin_vel_y=(0.0, 0.0),
                    ang_vel_z=(-1.20, 1.20),
                    rel_standing_envs=0.0 if play else 0.35,
                    rel_straight_envs=0.0 if play else 0.35,
                    initial_phase_time=0.0 if play else 0.8,
                    ramp_rate=1.0,
                    yaw_ramp_rate=2.0,
                    resampling_time_range=(3.5, 5.5),
                    sensor_bias=not play,
                ),
            },
            terminations=_make_v73_terminations(),
            metrics={
                "jumps_completed": MetricsTermCfg(func=metric_jumps_completed),
                "peak_jump_cm": MetricsTermCfg(func=metric_peak_jump_cm),
                "peak_apex_cm": MetricsTermCfg(func=metric_peak_apex_cm),
                "airborne_frac": MetricsTermCfg(func=metric_jump_airborne_frac),
            },
        )
