"""Observation and motor target bridge for the MJLab 69-input policy (v6 / v7.2b / v7.3)."""

from collections import deque
import hashlib
import math
from pathlib import Path

TERM_WIDTHS = (3, 3, 3, 4, 4, 4, 1, 1)
HISTORY = 3
WHEEL_RADIUS = 0.076
DEFAULT_SHOULDER = -0.62


def clip(value, lo, hi):
    return min(hi, max(lo, value))


def passive_leg(q):
    # Closed-loop four-bar fit from the sim2sim adapter.
    return ((((0.884241 * q + 0.490503) * q - 0.036726) * q - 1.725509) * q
            + 0.001267)


class ObservationHistory:
    def __init__(self, dt):
        self.dt = dt
        self.reset()

    def reset(self):
        self.previous_angle = None
        self.wheel_stationary = False
        self.wheel_error = self.heading_error = 0.0
        self.history = [deque(maxlen=HISTORY) for _ in TERM_WIDTHS]

    def build(self, obs, wheel_pos, command, last_action, *, lin_speed=None, leg_pos=None):
        q, qd = obs["dof_pos"], obs["dof_vel"]
        gyro, gravity = obs["ang_vel"], obs["proj_grav"]
        pitch = math.asin(clip(gravity[0], -1.0, 1.0))
        if leg_pos is None:
            leg_pos = [passive_leg(x) for x in q]
        angle = [wheel_pos[i] + q[i] + leg_pos[i] + pitch for i in range(2)]
        previous = self.previous_angle
        delta = ([math.remainder(a - b, math.tau) for a, b in zip(angle, previous)]
                 if previous is not None else [0.0, 0.0])
        near_zero = all(abs(v) <= limit for v, limit in zip(command, (0.02, 0.02, 0.03)))
        holding = near_zero and previous is not None
        if lin_speed is None:
            # This board's recorded SDK lin_vel is constant zero. Use kinematic
            # rolling speed for the gate and any larger SDK planar speed.
            roll_speed = abs(sum(delta) * WHEEL_RADIUS / (2.0 * self.dt))
            sdk_velocity = obs.get("lin_vel")
            sdk_speed = (math.hypot(*sdk_velocity[:2])
                         if sdk_velocity is not None and len(sdk_velocity) >= 2
                         and all(math.isfinite(x) for x in sdk_velocity[:2]) else 0.0)
            lin_speed = max(roll_speed, sdk_speed)
        stationary = holding and lin_speed < 0.10 and abs(gyro[2]) < 0.15
        self.wheel_error = (clip(self.wheel_error + sum(delta) * WHEEL_RADIUS / 2.0, -0.3, 0.3)
                            if stationary and self.wheel_stationary else 0.0)
        self.heading_error = self.heading_error + gyro[2] * self.dt if holding else 0.0
        self.previous_angle, self.wheel_stationary = angle, stationary

        terms = ([x * 0.25 for x in gyro], gravity,
                 [x * s for x, s in zip(command, (2.0, 2.0, 0.25))],
                 [q[0] - DEFAULT_SHOULDER, q[1] - DEFAULT_SHOULDER, 0.0, 0.0],
                 [x * 0.05 for x in qd], last_action,
                 [self.wheel_error * 5.0], [clip(self.heading_error, -0.5, 0.5) * 2.0])
        if any(len(row) != width or not all(math.isfinite(x) for x in row)
               for row, width in zip(terms, TERM_WIDTHS)):
            raise ValueError("invalid policy observation")
        for row, history in zip(terms, self.history):
            values = [clip(x, -100.0, 100.0) for x in row]
            if not history:
                history.extend([values] * HISTORY)
            else:
                history.append(values)
        return [x for history in self.history for row in history for x in row]


def motor_targets(action, obs, robot):
    q, qd = obs["dof_pos"], obs["dof_vel"]
    kp, kd = robot["kp"], robot["kd"]
    torque = robot["torque_limits"]
    lo, hi = robot["shoulder_target_limits"]
    sh_offset = float(robot.get("shoulder_action_offset", DEFAULT_SHOULDER))
    sh_scale = float(robot.get("shoulder_action_scale", 0.70))
    if robot.get("shoulder_predictive_braking", False):
        from shoulder_guard import brake_shoulder_target

        # v7.3 applies the torque window at firmware packet arrival (f4_light_core limitAction).
        return [
            brake_shoulder_target(clip(sh_offset + sh_scale * action[i], lo, hi),
                                  q[i], qd[i], lo, hi, clip=clip)
            for i in range(2)
        ] + [10.0 * action[i] for i in (2, 3)]
    targets = []
    for i in range(2):
        # Enforce both mechanical travel [-0.77, +0.07] and the training torque envelope.
        tau_lo = q[i] + (kd[i] * qd[i] - torque[i]) / kp[i]
        tau_hi = q[i] + (kd[i] * qd[i] + torque[i]) / kp[i]
        lower = max(lo, tau_lo)
        upper = min(hi, tau_hi)
        raw_target = sh_offset + sh_scale * action[i]
        if lower > upper:
            # Extreme impact velocity where the torque envelope does not intersect [lo, hi]:
            # stay strictly inside [lo, hi] at the closest feasible boundary instead of tripping.
            targets.append(lo if tau_hi < lo else hi)
        else:
            targets.append(clip(raw_target, lower, upper))
    for i in (2, 3):
        radius = torque[i] / kd[i]
        targets.append(clip(10.0 * action[i], qd[i] - radius, qd[i] + radius))
    return targets


def _load_mlp_policy(onnx_path):
    try:
        from f4_light_sdk.classes.onnxpolicy import MLPPolicy

        return MLPPolicy(onnx_path)
    except ModuleNotFoundError:
        import numpy as np
        import onnxruntime as ort

        class _OrtMLPPolicy:
            def __init__(self, path):
                self._sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                self._in_name = self._sess.get_inputs()[0].name
                self._out_name = self._sess.get_outputs()[0].name

            def inference(self, state):
                x = np.asarray([state], dtype=np.float32)
                out = self._sess.run([self._out_name], {self._in_name: x})[0][0]
                return [float(v) for v in out]

        return _OrtMLPPolicy(onnx_path)


class V6Policy:
    def __init__(self, config):
        pcfg = config["policy"]
        if hashlib.sha256(Path(pcfg["onnx"]).read_bytes()).hexdigest() != pcfg["sha256"]:
            raise ValueError("ONNX file does not match the deployment configuration")
        self.network = _load_mlp_policy(pcfg["onnx"])
        self.observations = ObservationHistory(1.0 / pcfg["control_hz"])
        self.robot = config["robot"]
        self.max_age = pcfg["wheel_feedback_max_age_s"]
        self.reset()

    def reset(self):
        self.observations.reset()
        self.last_action = [0.0] * 4

    def infer(self, state):
        action = self.network.inference(state)
        if len(action) != 4 or not all(math.isfinite(x) for x in action):
            raise ValueError("invalid ONNX action")
        return [clip(x, -1.0, 1.0) for x in action]

    def step(self, obs, command, wheel_pos):
        state = self.observations.build(obs, wheel_pos, command[:3], self.last_action)
        self.last_action = self.infer(state)
        return motor_targets(self.last_action, obs, self.robot)
