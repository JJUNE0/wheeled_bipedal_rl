"""Batched PacketPd and command state shared by the IsaacLab backends."""

import math
from types import SimpleNamespace

import torch

from . import kernels as k


def update_command_ramp(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    dt = self._dt if isinstance(self._dt, (int, float)) else self._dt[ids, None]
    limits = (
        self._command.new_tensor([self.cfg.ramp_rate, self.cfg.ramp_rate, 2.0]) * dt
    )
    current = self._command[ids] + (self.target[ids] - self._command[ids]).clamp(
        -limits, limits
    )
    ready = (
        self._env.episode_length_buf[ids] * self._env.step_dt
        >= self.cfg.initial_phase_time
    )
    self._command[ids] = torch.where(ready[:, None], current, 0.0)
    self.update_stop_state(env_ids)


class Command:
    update_stop_state = k.update_stop_state
    _resample_command = k.resample_flat_command
    _update_command = update_command_ramp

    @property
    def command(self):
        return self._command

    def __init__(self, env):
        self._env = env
        self.num_envs = env.num_envs
        self.device = env.device
        self._dt = 0.02
        self.cfg = SimpleNamespace(
            lin_vel_x=(-0.55, 0.60),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-1.2, 1.2),
            rel_standing_envs=0.30,
            rel_straight_envs=0.35,
            low_speed_prob=0.28,
            low_speed_range=(0.06, 0.22),
            ramp_rate=1.0,
            initial_phase_time=0.8,
            wheel_error_velocity_thresholds=(0.1, 0.15),
            wheel_error_moving_anchor=True,
            wheel_error_clip_m=0.3,
        )
        n = env.num_envs
        d = env.device
        self.target = torch.zeros(n, 3, device=d)
        self._command = torch.zeros_like(self.target)
        self.gravity_bias = torch.zeros_like(self.target)
        self.angular_bias = torch.zeros_like(self.target)
        self.joint_bias = torch.zeros(n, 4, device=d)
        self.gyro_bias = torch.zeros(n, device=d)
        self.radius_scale = torch.ones(n, device=d)
        self.heading_integral = torch.zeros(n, 2, device=d)
        self.wheel_previous = torch.zeros(n, 2, device=d)
        self.wheel_error = torch.zeros(n, device=d)
        self.wheel_stationary = torch.zeros(n, dtype=torch.bool, device=d)
        self.position_latched = torch.zeros_like(self.wheel_stationary)
        self.anchor_set = torch.zeros_like(self.wheel_stationary)
        self.initializing = torch.ones_like(self.wheel_stationary)
        self.position_anchor = torch.zeros_like(self.target)
        self.heading_anchor = torch.zeros(n, device=d)
        self.wheel_integral = torch.zeros(n, device=d)
        self.timer = torch.zeros(n, device=d)

    def reset(self, ids):
        self._command[ids] = 0.0
        self.heading_integral[ids] = 0.0
        self.wheel_error[ids] = 0.0
        self.wheel_previous[ids] = 0.0
        self.wheel_stationary[ids] = False
        self.position_latched[ids] = False
        self.anchor_set[ids] = False
        self.initializing[ids] = True
        self.wheel_integral[ids] = 0.0
        for field in (
            self.gravity_bias,
            self.angular_bias,
            self.joint_bias,
            self.gyro_bias,
        ):
            field[ids] = 0.0
        self.radius_scale[ids] = 1.0
        if self._env.domain_randomization:
            for field, width in (
                (self.gravity_bias, 0.05),
                (self.angular_bias, 0.05),
                (self.joint_bias, 0.02),
                (self.gyro_bias, 0.0014),
            ):
                field[ids] = torch.empty_like(field[ids]).uniform_(-width, width)
            self.radius_scale[ids] = torch.empty(len(ids), device=self.device).uniform_(
                0.97, 1.03
            )
        self._resample_command(ids)
        self.timer[ids] = torch.empty(len(ids), device=self.device).uniform_(3.0, 5.0)

    def advance(self):
        self.timer -= 0.02
        ids = (self.timer <= 0).nonzero().flatten()
        if len(ids):
            self._resample_command(ids)
            self.timer[ids] = torch.empty(len(ids), device=self.device).uniform_(
                3.0, 5.0
            )
        self._update_command()


class PacketPD:
    def __init__(self, n, device):
        self.n = n
        self.device = device
        self.kp = torch.full((n, 2), 81.5, device=device)
        self.kd = torch.full((n, 2), 1.12, device=device)
        self.wh_kd = torch.full((n, 2), 0.84, device=device)
        self.emf = torch.full((n, 2), 1.65, device=device)
        self.delay = torch.ones(n, dtype=torch.long, device=device)
        self.tick = torch.zeros_like(self.delay)
        self.held = torch.zeros(n, 4, device=device)
        self.target = torch.zeros_like(self.held)
        self.queue = torch.zeros(n, 4, 4, device=device)
        self.indices = torch.arange(n, device=device)

    def reset(self, ids, q, qd, randomize=False):
        self.tick[ids] = 0
        self.held[ids, :2] = q[ids, :2]
        self.held[ids, 2:] = qd[ids, 2:]
        self.target[ids] = self.held[ids]
        self.queue[ids] = self.held[ids, None, :]
        self.kp[ids] = 81.5
        self.kd[ids] = 1.12
        self.wh_kd[ids] = 0.84
        self.emf[ids] = 1.65
        self.delay[ids] = 1
        if randomize:
            for field, base, bounds in (
                (self.kp, 81.5, (0.92, 1.15)),
                (self.kd, 1.12, (0.85, 1.38)),
                (self.wh_kd, 0.84, (0.83, 1.65)),
            ):
                field[ids] = (
                    base
                    * torch.empty_like(field[ids])
                    .uniform_(*map(math.log, bounds))
                    .exp_()
                )
            self.emf[ids] = torch.empty_like(self.emf[ids]).uniform_(0.8, 2.2)
            self.delay[ids] = torch.randint(0, 4, (len(ids),), device=self.device)

    def set_action(self, action, q, qd):
        sh = (-0.4 + 0.48 * action[:, :2]).clamp(-0.77, 0.07)
        projected = (
            q[:, :2] + 0.020 * qd[:, :2] + qd[:, :2] * qd[:, :2].abs() / (2 * 220.0)
        )
        ext = ((-0.77 + 0.09 - projected) / 0.07).clamp(0.0, 1.0) * (qd[:, :2] < 0)
        tuck = ((projected - (0.07 - 0.16)) / 0.12).clamp(0.0, 1.0) * (qd[:, :2] > 0)
        brake = q[:, :2].clamp(-0.77, 0.07)
        sh = (
            sh
            + ext * (brake - sh).clamp(0.0, 0.84)
            - tuck * (sh - brake).clamp(0.0, 0.84)
        )
        self.target = torch.cat((sh, 10 * action[:, 2:]), dim=1)

    def torque(self, q, qd):
        self.queue[:, 1:] = self.queue[:, :-1].clone()
        self.queue[:, 0] = self.target
        delayed = self.queue[self.indices, self.delay]
        arriving = (self.tick >= self.delay) & ((self.tick - self.delay) % 4 == 0)
        center = q[:, :2] + (1.5 / 90.0) * qd[:, :2]
        clamped = torch.cat(
            (
                delayed[:, :2].clamp(center - 0.4, center + 0.4),
                delayed[:, 2:].clamp(qd[:, 2:] - 17 / 1.5, qd[:, 2:] + 17 / 1.5),
            ),
            1,
        )
        self.held = torch.where(arriving[:, None], clamped, self.held)
        sh = self.kp * (self.held[:, :2] - q[:, :2]) - self.kd * qd[:, :2]
        pos = (35 - self.emf * qd[:, :2].clamp(min=0)).clamp(min=0)
        neg = (35 - self.emf * (-qd[:, :2]).clamp(min=0)).clamp(min=0)
        sh = sh.clamp(-neg, pos)
        wh = (self.wh_kd * (self.held[:, 2:] - qd[:, 2:])).clamp(-17, 17)
        self.tick += 1
        return torch.cat((sh, wh), 1)
