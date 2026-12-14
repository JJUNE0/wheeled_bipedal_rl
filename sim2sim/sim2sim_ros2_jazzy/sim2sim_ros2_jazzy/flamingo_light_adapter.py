"""VALIDATION_SIM: Flamingo Light v01_2_2 sim2sim adapter (SAC++ .pt -> ONNX -> MuJoCo + ROS2 Jazzy)."""

from __future__ import annotations

from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
import termios
import threading
import time
import tty

import numpy as np
import yaml

from .adapter import quat_wxyz_to_rotmat, quat_wxyz_to_rpy
from .keyboard import MOTION_KEYS, HeldKeys, X11KeyState

REPO = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parents[1]

ACTUATED_JOINTS = (
    'left_shoulder_joint',
    'right_shoulder_joint',
    'left_wheel_joint',
    'right_wheel_joint',
)
PASSIVE_LEG_JOINTS = ('left_leg_joint', 'right_leg_joint')
PASSIVE_UPPER_JOINTS = ('left_upper_joint', 'right_upper_joint')
ACTUATORS = (
    'left_shoulder_motor',
    'right_shoulder_motor',
    'left_wheel_motor',
    'right_wheel_motor',
)

# Zero-gravity closed-loop 4-bar kinematic fit over shoulder in [-0.75, 0.0] rad
# (identical to mj_lab/robots/flamingo_light/common/robot_cfg.py).
_LEG_POLY = (0.884241, 0.490503, -0.036726, -1.725509, 0.001267)
_UPPER_POLY = (-0.240227, -0.266885, -0.205502, 0.926097, -0.000182)

# Single-frame blind policy observation layouts:
# - 23-dim (v5/v6): includes wheel_position_error + heading_error
# - 21-dim (v7_real): pure proprioceptive (no wheel_position_error / heading_error)
SINGLE_FRAME_TERMS_21 = (
    ('base_ang_vel', 3),
    ('projected_gravity', 3),
    ('velocity_commands', 3),
    ('joint_pos', 4),
    ('joint_vel', 4),
    ('actions', 4),
)
SINGLE_FRAME_TERMS = SINGLE_FRAME_TERMS_21 + (
    ('wheel_position_error', 1),
    ('heading_error', 1),
)
SINGLE_FRAME_DIM_21 = sum(dim for _, dim in SINGLE_FRAME_TERMS_21)  # 21
SINGLE_FRAME_DIM = sum(dim for _, dim in SINGLE_FRAME_TERMS)  # 23

DEFAULT_STAIR_TERRAIN = {
    'num_steps': 10,
    'step_height': 0.16,
    'step_width': 0.34,
    'approach_length': 1.40,
    'width_y': 3.30,
    'landing_length': 2.50,
}


def _eval_poly(coeffs, x: float) -> float:
    y = coeffs[0]
    for c in coeffs[1:]:
        y = y * x + c
    return float(y)


def four_bar_passive_angles(q_shoulder: float) -> tuple[float, float]:
    """Return closed-loop (q_leg, q_upper) matching the 4-bar connect constraint."""
    return _eval_poly(_LEG_POLY, q_shoulder), _eval_poly(_UPPER_POLY, q_shoulder)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_flamingo_checkpoint() -> Path:
    """Locate the newest local Flamingo Light SAC++ checkpoint when --ckpt is omitted."""
    candidates = []
    for root in (REPO / 'sim2sim/checkpoints/flamingo_light', REPO / 'mj_lab/logs/sacpp'):
        if root.is_dir():
            for pt in root.rglob('*flamingo*.pt'):
                if pt.is_file():
                    candidates.append(pt)
    if not candidates:
        raise ValueError(
            'No Flamingo Light checkpoint found; pass --ckpt /path/to/checkpoint.pt'
        )
    # Prefer the most recently modified checkpoint.
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _read_yaml_safe(path: Path) -> dict:
    return yaml.safe_load(path.read_text()) or {}


def _sidecar(checkpoint: Path, name: str) -> Path | None:
    for root in (checkpoint.parent, checkpoint.parent.parent):
        candidate = root / name
        if candidate.is_file():
            return candidate
    return None


def _infer_actor_dims_from_pt(path: Path) -> tuple[int, int, tuple[int, ...]]:
    import torch

    ckpt = torch.load(str(path), map_location='cpu', weights_only=False)
    actor_sd = ckpt['actor_state_dict']
    linear_weights = sorted(
        (
            (int(k.split('.')[1]), v)
            for k, v in actor_sd.items()
            if k.startswith('net.') and k.endswith('.weight')
        ),
        key=lambda item: item[0],
    )
    if not linear_weights:
        raise ValueError(f'Cannot infer ReportActor dims from {path}')
    n_obs = int(linear_weights[0][1].shape[1])
    hidden = tuple(int(w.shape[0]) for _, w in linear_weights)
    n_act = int(actor_sd['fc_mu.weight'].shape[0])
    return n_obs, n_act, hidden


def describe_flamingo_checkpoint(path: Path, obs_dim: int | None = None) -> tuple[Path, dict]:
    """Build the verified Flamingo Light sim2sim config dictionary from YAML + checkpoint metadata."""
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.suffix != '.pt':
        raise ValueError(f'Flamingo Light --ckpt must be a SAC++ .pt checkpoint: {path}')

    cfg = _read_yaml_safe(PACKAGE / 'config/flamingo_light.yaml')
    mj_yaml_path = _sidecar(path, 'mjlab_env.yaml')
    mj_env = _read_yaml_safe(mj_yaml_path) if mj_yaml_path is not None else {}

    robot = cfg['robot']
    # Extract actuator gains/efforts & defaults from mjlab_env.yaml when present.
    robot_entity = mj_env.get('scene', {}).get('entities', {}).get('robot', {})
    init_jpos = robot_entity.get('init_state', {}).get('joint_pos', {})
    if 'left_shoulder_joint' in init_jpos:
        robot['default_shoulder_q'] = float(init_jpos['left_shoulder_joint'])
    init_pos = robot_entity.get('init_state', {}).get('pos')
    if isinstance(init_pos, list) and len(init_pos) == 3:
        robot['reset_base_pos'] = [float(v) for v in init_pos]

    acts = robot_entity.get('articulation', {}).get('actuators', [])
    if isinstance(acts, list) and len(acts) >= 2:
        sh_act, wh_act = acts[0], acts[1]
        if 'stiffness' in sh_act:
            robot['shoulder_kp'] = float(sh_act['stiffness'])
        if 'damping' in sh_act:
            robot['shoulder_kd'] = float(sh_act['damping'])
        if 'effort_limit' in sh_act:
            robot['shoulder_effort'] = float(sh_act['effort_limit'])
        if 'damping' in wh_act:
            robot['wheel_kd'] = float(wh_act['damping'])
        if 'effort_limit' in wh_act:
            robot['wheel_effort'] = float(wh_act['effort_limit'])
        d_min = int(sh_act.get('delay_min_lag', 0))
        d_max = int(sh_act.get('delay_max_lag', 0))
        if d_min > 0:
            # Policies trained strictly with hardware pipeline delay (e.g. v7_real 15..30 ms):
            # simulate nominal real-robot delay (midpoint, e.g. 20 ms = 4 substeps) in sim2sim.
            cfg['control']['actuator_delay_substeps'] = (d_min + d_max) // 2
        if 'firmware_effort' in sh_act:
            # v7.3 PacketPd + BrakedShoulderAction: restore nose pins when with_nose_pins is set
            # while still removing fake MuJoCo shoulder stops.
            if sh_act.get('with_nose_pins', False):
                cfg['model']['scene_xml'] = 'assets/flamingo_light_v01_2_2/assets/xml/flamingo_light_v01_2_2.xml'
                robot['remove_shoulder_limits'] = True
            else:
                cfg['model']['scene_xml'] = 'assets/flamingo_light_v01_2_2/assets/xml/flamingo_light_v73.xml'
            robot['shoulder_predictive_braking'] = True
            robot['packet_substeps'] = int(sh_act.get('packet_substeps', 4))
            robot['firmware_kp'] = float(sh_act.get('firmware_kp', 90.0))
            robot['firmware_kd'] = float(sh_act.get('firmware_kd', 1.5))
            robot['firmware_effort'] = float(sh_act.get('firmware_effort', 36.0))
            robot['firmware_wheel_kd'] = float(wh_act.get('firmware_kd', 1.5))
            robot['firmware_wheel_effort'] = float(wh_act.get('firmware_effort', 17.0))

    act_cfg = mj_env.get('actions', {})
    if 'joint_pos_0' in act_cfg:
        jp0 = act_cfg['joint_pos_0']
        if 'scale' in jp0:
            robot['shoulder_action_scale'] = float(jp0['scale'])
        if jp0.get('use_default_offset', True) is False and 'offset' in jp0:
            off_val = jp0['offset']
            if isinstance(off_val, dict) and off_val:
                off_val = next(iter(off_val.values()))
            robot['shoulder_action_offset'] = float(off_val)
        clip_map = jp0.get('clip')
        if isinstance(clip_map, dict) and clip_map:
            bounds = next(iter(clip_map.values()))
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2 and (float(bounds[0]) > -10.0 or float(bounds[1]) < 10.0):
                robot['shoulder_target_limits'] = [float(bounds[0]), float(bounds[1])]
    if 'joint_vel_2' in act_cfg and 'scale' in act_cfg['joint_vel_2']:
        robot['wheel_action_scale'] = float(act_cfg['joint_vel_2']['scale'])

    # Extract policy frame dim (21 or 23) and history length from mjlab_env.yaml or infer from obs_dim.
    pol_obs_cfg = mj_env.get('observations', {}).get('policy', {})
    pol_terms = pol_obs_cfg.get('terms', {}) if isinstance(pol_obs_cfg, dict) else {}
    has_stop_terms = (not pol_terms) or ('wheel_position_error' in pol_terms)
    frame_dim = SINGLE_FRAME_DIM if has_stop_terms else SINGLE_FRAME_DIM_21
    hist_len = pol_obs_cfg.get('history_length')
    if obs_dim is not None:
        if obs_dim % SINGLE_FRAME_DIM_21 == 0 and (not has_stop_terms or obs_dim % SINGLE_FRAME_DIM != 0):
            frame_dim = SINGLE_FRAME_DIM_21
            hist_len = obs_dim // SINGLE_FRAME_DIM_21
        elif obs_dim % SINGLE_FRAME_DIM == 0:
            frame_dim = SINGLE_FRAME_DIM
            hist_len = obs_dim // SINGLE_FRAME_DIM
        else:
            raise ValueError(f'Flamingo Light obs_dim must be a multiple of 21 or 23, got {obs_dim}')
    else:
        hist_len = int(hist_len) if hist_len else 3
        obs_dim = frame_dim * hist_len

    # Terrain & velocity command settings.
    terrain_cfg = mj_env.get('scene', {}).get('terrain', {})
    is_stair = terrain_cfg.get('terrain_type') == 'generator' or not mj_env
    if is_stair:
        stair = dict(DEFAULT_STAIR_TERRAIN)
        gen = terrain_cfg.get('terrain_generator', {})
        subs = list(gen.get('sub_terrains', {}).values()) if isinstance(gen, dict) else []
        if subs:
            sub = subs[0]
            if 'num_steps' in sub:
                stair['num_steps'] = int(sub['num_steps'])
            if 'step_height_range' in sub and len(sub['step_height_range']) == 2:
                stair['step_height'] = float(sub['step_height_range'][1])
            if 'step_width_range' in sub and len(sub['step_width_range']) == 2:
                stair['step_width'] = float(sum(sub['step_width_range']) / 2.0)
        cfg['model']['stair_terrain'] = stair
        cfg['model']['flat_ground'] = False
    else:
        cfg['model']['flat_ground'] = True

    vel_cmd = mj_env.get('commands', {}).get('base_velocity', {})
    cap_x = float(cfg['command']['max_lin_x'])
    cap_z = float(cfg['command']['max_ang_z'])
    climb_range = vel_cmd.get('climb_lin_vel_x', vel_cmd.get('lin_vel_x', [-cap_x, cap_x]))
    trained_wz = vel_cmd.get('ang_vel_z', [-cap_z, cap_z])
    fwd_x = min(cap_x, float(climb_range[1]))
    rev_x = -min(0.40, fwd_x) if cfg['model'].get('stair_terrain') else max(-cap_x, float(vel_cmd.get('lin_vel_x', [-cap_x, cap_x])[0]))
    wz_lo = max(-cap_z, float(trained_wz[0]))
    wz_hi = min(cap_z, float(trained_wz[1]))
    cfg['sim_command_ranges'] = {
        'lin_vel_x': [rev_x, fwd_x],
        'lin_vel_y': [0.0, 0.0],
        'ang_vel_z': [wz_lo, wz_hi],
    }
    cfg['trained_climb_vel_x'] = [float(climb_range[0]), fwd_x]
    cfg['sim_command_initial_phase_time'] = float(vel_cmd.get('initial_phase_time', 1.2))
    ramp = vel_cmd.get('ramp_rate', 1.0)
    cfg['sim_command_ramp'] = None if not ramp else float(ramp)
    cfg['sim_ang_vel_ramp'] = 2.0

    cfg['robot']['default_joint_angles'] = [
        float(robot['default_shoulder_q']),
        float(robot['default_shoulder_q']),
        0.0,
        0.0,
    ]
    cfg['robot']['joint_kp'] = [
        float(robot['shoulder_kp']),
        float(robot['shoulder_kp']),
        0.0,
        0.0,
    ]
    cfg['robot']['joint_kd'] = [
        float(robot['shoulder_kd']),
        float(robot['shoulder_kd']),
        float(robot['wheel_kd']),
        float(robot['wheel_kd']),
    ]
    cfg['robot']['torque_limit'] = [
        float(robot['shoulder_effort']),
        float(robot['shoulder_effort']),
        float(robot['wheel_effort']),
        float(robot['wheel_effort']),
    ]

    cfg['policy'] = {
        'obs_dim': int(obs_dim),
        'frame_dim': int(frame_dim),
        'act_dim': 4,
        'history_length': int(hist_len),
    }
    sources = {str(path): sha256(path)}
    if mj_yaml_path is not None:
        sources[str(mj_yaml_path)] = sha256(mj_yaml_path)
    cfg['policy_interface'] = {
        'schema_version': 1,
        'robot': 'flamingo_light',
        'algorithm': 'SAC++',
        'checkpoint': str(path),
        'checkpoint_sha256': sha256(path),
        'sources': sources,
        'adapter_sources': {
            Path(__file__).name: sha256(Path(__file__)),
            'flamingo_light.yaml': sha256(PACKAGE / 'config/flamingo_light.yaml'),
        },
    }
    return path, cfg


def export_directory(checkpoint: Path) -> Path:
    return checkpoint.parent / 'sim2sim' / checkpoint.stem


def fingerprint(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def prepared_flamingo_config(checkpoint: Path) -> Path | None:
    path = Path(checkpoint).expanduser().resolve()
    output = export_directory(path)
    try:
        manifest = json.loads((output / 'manifest.json').read_text())
        cfg_saved = json.loads((output / 'config.json').read_text())
        obs_dim = int(cfg_saved['policy']['obs_dim'])
        _, expected_cfg = describe_flamingo_checkpoint(path, obs_dim=obs_dim)
        if (
            manifest['fingerprint'] == fingerprint(expected_cfg)
            and manifest['onnx_sha256'] == sha256(output / 'policy.onnx')
            and manifest['config_sha256'] == sha256(output / 'config.json')
        ):
            return output / 'config.json'
    except (OSError, ValueError, KeyError):
        pass
    return None


def prepare_flamingo_checkpoint(checkpoint: Path, validation_python: Path) -> Path:
    """Export SAC++ Flamingo Light checkpoint (obs_normalizer + ReportActor) to verified ONNX."""
    import onnx
    import torch

    sacpp_root = REPO / 'mj_lab' / 'sacpp'
    for p in (str(REPO), str(sacpp_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from mj_lab.scripts.play_sacpp import load_policy

    path = Path(checkpoint).expanduser().resolve()
    n_obs, n_act, _ = _infer_actor_dims_from_pt(path)
    if n_act != 4:
        raise ValueError(f'Flamingo Light expects 4 actions, got {n_act}')
    path, cfg = describe_flamingo_checkpoint(path, obs_dim=n_obs)

    output = export_directory(path)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    policy, _ = load_policy(path, torch.device('cpu'))
    policy.eval()

    onnx_path = output / 'policy.onnx'
    torch.onnx.export(
        policy,
        (torch.zeros(1, n_obs, dtype=torch.float32),),
        str(onnx_path),
        input_names=['nn_input0'],
        output_names=['nn_output'],
        dynamic_axes={'nn_input0': {0: 'batch'}, 'nn_output': {0: 'batch'}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    samples = torch.randn(256, n_obs, generator=torch.Generator().manual_seed(42)) * 2.0
    with torch.inference_mode():
        expected = policy(samples)

    script = '''import json, sys, numpy as np, onnxruntime as ort
values = json.load(sys.stdin)
session = ort.InferenceSession(sys.argv[1], providers=['CPUExecutionProvider'])
actual = np.concatenate([
    session.run(['nn_output'], {'nn_input0': np.asarray([row], dtype=np.float32)})[0]
    for row in values['x']
])
expected = np.asarray(values['y'], dtype=np.float32)
if not np.isfinite(actual).all() or not np.allclose(actual, expected, atol=1e-5, rtol=1e-4):
    raise RuntimeError(f'ONNX parity failed: max_abs={float(np.max(np.abs(actual-expected)))}')
print(json.dumps({'samples': len(actual), 'max_abs_error': float(np.max(np.abs(actual - expected)))}))
'''
    result = subprocess.run(
        [str(validation_python), '-c', script, str(onnx_path)],
        input=json.dumps({'x': samples.tolist(), 'y': expected.tolist()}),
        capture_output=True,
        text=True,
        check=True,
    )

    source_fp = fingerprint(cfg)
    cfg['policy']['path'] = str(onnx_path)
    cfg['policy_interface']['onnx_sha256'] = sha256(onnx_path)
    config_path = output / 'config.json'
    config_path.write_text(json.dumps(cfg, indent=2) + '\n')
    manifest = {
        'execution_domain': 'VALIDATION_SIM',
        'evidence_status': 'PASS',
        'robot': 'flamingo_light',
        'checkpoint_sha256': cfg['policy_interface']['checkpoint_sha256'],
        'onnx_sha256': cfg['policy_interface']['onnx_sha256'],
        'config_sha256': sha256(config_path),
        'fingerprint': source_fp,
        'parity': json.loads(result.stdout),
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(
        f'[VALIDATION_SIM] Prepared Flamingo Light {path}; '
        f'observations={n_obs} ({cfg["policy"]["history_length"]}x{cfg["policy"]["frame_dim"]}), actions=4; '
        f'parity={manifest["parity"]}',
        flush=True,
    )
    return config_path


class FlamingoObservationBuilder:
    """Exact 21/23-dim or 63/69-dim (term-major chronological history) observation builder."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.obs_dim = int(cfg['policy']['obs_dim'])
        self.history_length = int(cfg['policy']['history_length'])
        self.frame_dim = int(cfg['policy'].get('frame_dim', self.obs_dim // max(self.history_length, 1)))
        self.terms = SINGLE_FRAME_TERMS_21 if self.frame_dim == SINGLE_FRAME_DIM_21 else SINGLE_FRAME_TERMS
        self.defaults = np.asarray(cfg['robot']['default_joint_angles'], dtype=np.float32)
        self.wheel_radius = float(cfg['robot'].get('wheel_radius', 0.076))
        self.dt = float(cfg['control']['sim_timestep']) * int(cfg['control']['decimation'])
        self.reset()

    def reset(self):
        self.initializing = True
        self.wheel_previous = np.zeros(2, dtype=np.float64)
        self.wheel_error = 0.0
        self.wheel_stationary = False
        self.heading_integral = 0.0
        self._history: dict[str, deque[np.ndarray]] = {
            name: deque(maxlen=self.history_length) for name, _ in self.terms
        }

    def _update_stop_state(
        self,
        joint_pos: np.ndarray,
        passive_leg_pos: np.ndarray,
        base_quat_wxyz: np.ndarray,
        base_lin_vel_b: np.ndarray,
        base_ang_vel_b: np.ndarray,
        command: np.ndarray,
    ) -> tuple[float, float]:
        # Matches mj_lab/robots/flamingo_light/common/mdp.py:update_stop_state exactly.
        w, x, y, z = [float(v) for v in base_quat_wxyz]
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
        angle = np.asarray(joint_pos[2:4], dtype=np.float64) + np.asarray(joint_pos[0:2], dtype=np.float64) + np.asarray(passive_leg_pos, dtype=np.float64) + pitch
        delta = float(np.mean(np.arctan2(np.sin(angle - self.wheel_previous), np.cos(angle - self.wheel_previous))))
        near_zero = bool(
            abs(command[0]) <= 0.02 and abs(command[1]) <= 0.02 and abs(command[2]) <= 0.03
        )
        wheel_hold = near_zero and (not self.initializing)
        stationary = (
            wheel_hold
            and float(np.linalg.norm(base_lin_vel_b[:2])) < 0.10
            and abs(float(base_ang_vel_b[2])) < 0.15
        )
        active = wheel_hold and stationary and self.wheel_stationary
        self.wheel_stationary = stationary
        if active:
            self.wheel_error = float(np.clip(self.wheel_error + delta * self.wheel_radius, -0.3, 0.3))
        else:
            self.wheel_error = 0.0
        self.wheel_previous = angle.copy()

        if near_zero and (not self.initializing):
            self.heading_integral += float(base_ang_vel_b[2]) * self.dt
        else:
            self.heading_integral = 0.0
        self.initializing = False
        return (
            float(np.clip(self.wheel_error, -0.3, 0.3)),
            float(np.clip(self.heading_integral, -0.5, 0.5)),
        )

    def build(
        self,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        passive_leg_pos: np.ndarray,
        base_quat_wxyz: np.ndarray,
        base_lin_vel_b: np.ndarray,
        base_ang_vel_b: np.ndarray,
        command: np.ndarray,
        last_action: np.ndarray,
    ) -> np.ndarray:
        wheel_err, head_err = self._update_stop_state(
            joint_pos, passive_leg_pos, base_quat_wxyz, base_lin_vel_b, base_ang_vel_b, command
        )
        gravity = (quat_wxyz_to_rotmat(base_quat_wxyz).T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        jpos_rel = (np.asarray(joint_pos, dtype=np.float32) - self.defaults).copy()
        jpos_rel[2:4] = 0.0  # Continuous wheels zeroed in position obs.

        frame = {
            'base_ang_vel': np.asarray(base_ang_vel_b, dtype=np.float32) * np.float32(0.25),
            'projected_gravity': gravity,
            'velocity_commands': np.asarray(command, dtype=np.float32) * np.array([2.0, 2.0, 0.25], dtype=np.float32),
            'joint_pos': jpos_rel,
            'joint_vel': np.asarray(joint_vel, dtype=np.float32) * np.float32(0.05),
            'actions': np.asarray(last_action, dtype=np.float32).copy(),
            'wheel_position_error': np.array([wheel_err * 5.0], dtype=np.float32),
            'heading_error': np.array([head_err * 2.0], dtype=np.float32),
        }

        parts = []
        for name, _ in self.terms:
            val = np.clip(frame[name], -100.0, 100.0)
            if self.history_length <= 1:
                parts.append(val)
            else:
                buf = self._history[name]
                if len(buf) == 0:
                    for _ in range(self.history_length):
                        buf.append(val.copy())
                else:
                    buf.append(val.copy())
                # Term-major chronological order: [term(t-H+1), ..., term(t)] matching mjlab CircularBuffer.
                parts.append(np.concatenate(list(buf), axis=0))

        obs = np.concatenate(parts, axis=0).astype(np.float32)
        if obs.shape != (self.obs_dim,) or not np.isfinite(obs).all():
            raise ValueError(f'Invalid Flamingo Light observation: shape={obs.shape}')
        return obs


class FlamingoActionAdapter:
    """4-DOF PD controller: L/R shoulder position PD + L/R wheel velocity PD."""

    def __init__(self, cfg: dict):
        robot = cfg['robot']
        self.sh_default = float(robot['default_shoulder_q'])
        self.sh_offset = float(robot.get('shoulder_action_offset', self.sh_default))
        self.sh_scale = float(robot['shoulder_action_scale'])
        self.wh_scale = float(robot['wheel_action_scale'])
        self.kp = np.asarray(robot['joint_kp'], dtype=np.float32)
        self.kd = np.asarray(robot['joint_kd'], dtype=np.float32)
        self.limit = np.asarray(robot['torque_limit'], dtype=np.float32)
        self.sh_limits = robot.get('shoulder_target_limits')
        self.predictive_braking = bool(robot.get('shoulder_predictive_braking', False))
        self.packet_substeps = int(robot.get('packet_substeps', 4))
        self.fw_kp = float(robot.get('firmware_kp', 90.0))
        self.fw_kd = float(robot.get('firmware_kd', 1.5))
        self.fw_eff = float(robot.get('firmware_effort', 36.0))
        self.fw_wh_kd = float(robot.get('firmware_wheel_kd', 1.5))
        self.fw_wh_eff = float(robot.get('firmware_wheel_effort', 17.0))
        self._held = np.array([self.sh_default, self.sh_default, 0.0, 0.0], dtype=np.float32)
        self._sub_tick = 0

    def reset(self) -> None:
        self._held = np.array([self.sh_default, self.sh_default, 0.0, 0.0], dtype=np.float32)
        self._sub_tick = 0

    def targets(self, action: np.ndarray, joint_pos: np.ndarray, joint_vel: np.ndarray) -> np.ndarray:
        """Compute 50 Hz motor targets (with v7.3 predictive shoulder braking when enabled)."""
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if act.shape != (4,) or not np.isfinite(act).all():
            raise ValueError(f'Invalid Flamingo Light action: {act}')
        q_target = self.sh_offset + self.sh_scale * act[:2]
        if self.sh_limits is not None:
            lo, hi = float(self.sh_limits[0]), float(self.sh_limits[1])
            q_target = np.clip(q_target, lo, hi)
            if self.predictive_braking:
                q = np.asarray(joint_pos[:2], dtype=np.float32)
                qd = np.asarray(joint_vel[:2], dtype=np.float32)
                projected = q + 0.020 * qd + qd * np.abs(qd) / (2.0 * 220.0)
                extend = np.clip((lo + 0.09 - projected) / 0.07, 0.0, 1.0) * (qd < 0.0)
                tuck = np.clip((projected - (hi - 0.16)) / 0.12, 0.0, 1.0) * (qd > 0.0)
                brake_t = np.clip(q, lo, hi)
                q_target = q_target + extend * np.clip(brake_t - q_target, 0.0, hi - lo)
                q_target = q_target - tuck * np.clip(q_target - brake_t, 0.0, hi - lo)
        qd_target = self.wh_scale * act[2:4]
        return np.concatenate([q_target, qd_target]).astype(np.float32)

    def compute_packet(self, delayed_targets: np.ndarray, joint_pos: np.ndarray, joint_vel: np.ndarray, delay_substeps: int) -> np.ndarray:
        """Apply v7.3 PacketPd firmware torque window at packet arrival and compute PD torques."""
        ready = self._sub_tick >= delay_substeps
        arriving = ready and ((self._sub_tick - delay_substeps) % self.packet_substeps == 0)
        if arriving:
            sh_c = joint_pos[:2] + (self.fw_kd / self.fw_kp) * joint_vel[:2]
            sh_hw = self.fw_eff / self.fw_kp
            self._held[:2] = np.clip(delayed_targets[:2], sh_c - sh_hw, sh_c + sh_hw)
            wh_hw = self.fw_wh_eff / self.fw_wh_kd
            self._held[2:4] = np.clip(delayed_targets[2:4], joint_vel[2:4] - wh_hw, joint_vel[2:4] + wh_hw)
        elif self._sub_tick == 0:
            self._held[:2] = joint_pos[:2]
            self._held[2:4] = joint_vel[2:4]
        self._sub_tick += 1
        tau = np.empty(4, dtype=np.float32)
        tau[:2] = self.kp[:2] * (self._held[:2] - joint_pos[:2]) - self.kd[:2] * joint_vel[:2]
        tau[2:4] = self.kd[2:4] * (self._held[2:4] - joint_vel[2:4])
        return np.clip(tau, -self.limit, self.limit)

    def compute(self, action: np.ndarray, joint_pos: np.ndarray, joint_vel: np.ndarray) -> np.ndarray:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if act.shape != (4,) or not np.isfinite(act).all():
            raise ValueError(f'Invalid Flamingo Light action: {act}')
        tau = np.empty(4, dtype=np.float32)
        q_target = self.sh_offset + self.sh_scale * act[:2]
        if self.sh_limits is not None:
            q_target = np.clip(q_target, float(self.sh_limits[0]), float(self.sh_limits[1]))
        tau[:2] = self.kp[:2] * (q_target - joint_pos[:2]) - self.kd[:2] * joint_vel[:2]
        qd_target = self.wh_scale * act[2:4]
        tau[2:4] = self.kd[2:4] * (qd_target - joint_vel[2:4])
        return np.clip(tau, -self.limit, self.limit)


class FlamingoStateMachine:
    """Simple 4-DOF startup state machine: idle -> transform_up -> sit -> rl."""

    def __init__(self, cfg: dict, auto_rl: bool = False):
        robot = cfg['robot']
        self.sh_default = float(robot['default_shoulder_q'])
        self.kp = np.asarray(robot['joint_kp'], dtype=np.float32)
        self.kd = np.asarray(robot['joint_kd'], dtype=np.float32)
        self.limit = np.asarray(robot['torque_limit'], dtype=np.float32)
        self.auto_rl = auto_rl
        self.state = 'rl' if auto_rl else 'sit'
        self.elapsed = 0.0
        self.start_sh = np.array([self.sh_default, self.sh_default], dtype=np.float32)
        self.target_sh = np.array([self.sh_default, self.sh_default], dtype=np.float32)

    def request(self, state: str, joint_pos: np.ndarray) -> bool:
        if state == 'rl':
            if self.state not in ('sit', 'rl', 'idle', 'damp'):
                return False
            self.state = 'rl'
            return True
        if state == 'transform_up':
            self.start_sh = np.asarray(joint_pos[:2], dtype=np.float32).copy()
            self.elapsed = 0.0
            self.state = 'transform_up'
            return True
        if state in ('idle', 'sit', 'damp'):
            self.target_sh[:] = self.sh_default
            self.state = state
            return True
        return False

    def update(self, dt: float) -> None:
        if self.state != 'transform_up':
            return
        self.elapsed += dt
        blend = min(self.elapsed / 0.6, 1.0)
        self.target_sh = self.start_sh + (self.sh_default - self.start_sh) * blend
        if self.elapsed >= 0.7:
            self.state = 'rl' if self.auto_rl else 'sit'

    def torque(self, joint_pos: np.ndarray, joint_vel: np.ndarray) -> np.ndarray:
        if self.state == 'damp':
            return np.clip(-self.kd * joint_vel, -self.limit, self.limit)
        tau = np.empty(4, dtype=np.float32)
        tau[:2] = self.kp[:2] * (self.target_sh - joint_pos[:2]) - self.kd[:2] * joint_vel[:2]
        tau[2:4] = -self.kd[2:4] * joint_vel[2:4]
        return np.clip(tau, -self.limit, self.limit)


class FlamingoLightMujocoEnv:
    """Standalone MuJoCo environment for Flamingo Light v01_2_2 (flat or ascending stairs)."""

    def __init__(self, cfg: dict, viewer_enabled: bool = False, key_callback=None):
        import mujoco

        self.mujoco = mujoco
        self.cfg = cfg
        xml_path = Path(cfg['model']['scene_xml']).expanduser()
        asset_dir = os.environ.get('FLAMINGO_ASSET_DIR')
        if asset_dir and xml_path.parts[:2] == ('assets', 'flamingo_light_v01_2_2'):
            xml_path = Path(asset_dir).expanduser().resolve().joinpath(*xml_path.parts[2:])
        if not xml_path.is_absolute():
            xml_path = REPO / xml_path
        spec = mujoco.MjSpec.from_file(str(xml_path))

        # Match mjlab training solver & actuator effort limits.
        spec.option.timestep = float(cfg['control']['sim_timestep'])
        spec.option.iterations = 30
        spec.option.ls_iterations = 10
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

        sh_eff = float(cfg['robot']['shoulder_effort'])
        wh_eff = float(cfg['robot']['wheel_effort'])
        remove_sh_limits = bool(cfg['robot'].get('remove_shoulder_limits', False))
        for jnt in spec.joints:
            if jnt.name in ('left_shoulder_joint', 'right_shoulder_joint'):
                jnt.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
                jnt.actfrcrange = [-sh_eff, sh_eff]
                if remove_sh_limits:
                    jnt.limited = mujoco.mjtLimited.mjLIMITED_FALSE
            elif jnt.name in ('left_wheel_joint', 'right_wheel_joint'):
                jnt.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
                jnt.actfrcrange = [-wh_eff, wh_eff]
        for act in spec.actuators:
            if 'shoulder' in act.name:
                act.ctrllimited = True
                act.ctrlrange = [-sh_eff, sh_eff]
            elif 'wheel' in act.name:
                act.ctrllimited = True
                act.ctrlrange = [-wh_eff, wh_eff]

        # Match robot collision settings (disable self-collision, margin=0, condim=3).
        ground_friction = float(cfg['model'].get('ground_friction', 0.9))
        for geom in spec.geoms:
            if geom.name == 'ground':
                geom.contype, geom.conaffinity, geom.condim = 1, 1, 3
                geom.friction = [ground_friction, 0.005, 0.0001]
            elif geom.contype or geom.conaffinity:
                geom.contype, geom.conaffinity, geom.condim = 0, 1, 3
                geom.friction = [ground_friction, 0.005, 0.0001]
                geom.margin = 0.0

        # Add real-hardware extra base mass + proportional inertia scaling.
        add_mass = float(cfg['model'].get('add_base_mass_kg', 3.5))
        base_body = spec.body('base_link')
        if base_body is not None and add_mass > 0.0:
            old_m = float(base_body.mass)
            new_m = old_m + add_mass
            ratio = new_m / max(old_m, 1e-6)
            base_body.mass = new_m
            base_body.inertia = [float(v) * ratio for v in base_body.inertia]

        # Build ascending staircase if configured.
        stair_cfg = cfg['model'].get('stair_terrain')
        if stair_cfg:
            num_steps = int(stair_cfg.get('num_steps', 10))
            step_h = float(stair_cfg.get('step_height', 0.16))
            step_w = float(stair_cfg.get('step_width', 0.34))
            x_cursor = float(stair_cfg.get('approach_length', 1.40))
            half_y = float(stair_cfg.get('width_y', 3.30)) / 2.0
            base_thick = 0.20
            for k in range(num_steps):
                frac = (k + 1) / max(num_steps, 1)
                top_z = (k + 1) * step_h
                total_h = top_z + base_thick
                spec.worldbody.add_geom(
                    name=f'stair_step_{k}',
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[step_w / 2.0, half_y, total_h / 2.0],
                    pos=[x_cursor + step_w / 2.0, 0.0, (top_z - base_thick) / 2.0],
                    contype=1,
                    conaffinity=1,
                    condim=3,
                    friction=[ground_friction, 0.005, 0.0001],
                    rgba=[0.20 + 0.18 * frac, 0.38 + 0.22 * frac, 0.72 + 0.20 * frac, 1.0],
                )
                x_cursor += step_w
            landing_len = float(stair_cfg.get('landing_length', 2.50))
            top_z = num_steps * step_h
            spec.worldbody.add_geom(
                name='stair_landing',
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[landing_len / 2.0, half_y, (top_z + base_thick) / 2.0],
                pos=[x_cursor + landing_len / 2.0, 0.0, (top_z - base_thick) / 2.0],
                contype=1,
                conaffinity=1,
                condim=3,
                friction=[ground_friction, 0.005, 0.0001],
                rgba=[0.38, 0.60, 0.92, 1.0],
            )
            for geom in spec.geoms:
                if geom.name == 'ground':
                    geom.size = [max(20.0, x_cursor + landing_len + 10.0), 20.0, 0.1]

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.decimation = int(cfg['control']['decimation'])
        self.control_dt = float(self.model.opt.timestep) * self.decimation

        j_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ACTUATED_JOINTS]
        leg_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in PASSIVE_LEG_JOINTS]
        up_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in PASSIVE_UPPER_JOINTS]
        self.actuator_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ACTUATORS]
        if min(j_ids + leg_ids + up_ids + self.actuator_ids) < 0:
            raise ValueError('Flamingo Light XML is missing required joints or actuators')

        self.qpos_addr = np.asarray([self.model.jnt_qposadr[i] for i in j_ids])
        self.qvel_addr = np.asarray([self.model.jnt_dofadr[i] for i in j_ids])
        self.leg_qpos_addr = np.asarray([self.model.jnt_qposadr[i] for i in leg_ids])
        self.up_qpos_addr = np.asarray([self.model.jnt_qposadr[i] for i in up_ids])
        self.base_body_id = self.model.body('base_link').id
        self.viewer, self._viewer_threads = None, []

        self.reset()
        if viewer_enabled:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(
                self.model, self.data, key_callback=key_callback, show_left_ui=False, show_right_ui=False
            )
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self.viewer.cam.trackbodyid = self.base_body_id
            self.viewer.cam.distance = 1.9 if stair_cfg else 1.5
            self.viewer.cam.elevation = -20.0
            self.viewer.cam.azimuth = 135.0
            self._viewer_threads = [
                t for t in threading.enumerate()
                if getattr(getattr(t, '_target', None), '__module__', None) == 'mujoco.viewer'
            ]

    def reset(self, shoulder_q: float | None = None):
        self.mujoco.mj_resetData(self.model, self.data)
        robot = self.cfg['robot']
        q_sh = float(robot['default_shoulder_q']) if shoulder_q is None else float(shoulder_q)
        q_leg, q_up = four_bar_passive_angles(q_sh)
        self.data.qpos[:3] = robot['reset_base_pos']
        self.data.qpos[3:7] = robot['reset_base_quat']
        self.data.qpos[self.qpos_addr] = [q_sh, q_sh, 0.0, 0.0]
        self.data.qpos[self.leg_qpos_addr] = [q_leg, q_leg]
        self.data.qpos[self.up_qpos_addr] = [q_up, q_up]
        self.mujoco.mj_forward(self.model, self.data)

    def joint_pos(self) -> np.ndarray:
        return self.data.qpos[self.qpos_addr].astype(np.float32).copy()

    def joint_vel(self) -> np.ndarray:
        return self.data.qvel[self.qvel_addr].astype(np.float32).copy()

    def passive_leg_pos(self) -> np.ndarray:
        return self.data.qpos[self.leg_qpos_addr].astype(np.float32).copy()

    def base_pos(self) -> np.ndarray:
        return self.data.qpos[:3].astype(np.float32).copy()

    def base_quat(self) -> np.ndarray:
        return self.data.qpos[3:7].astype(np.float32).copy()

    def base_lin_vel(self) -> np.ndarray:
        return self.data.qvel[:3].astype(np.float32).copy()

    def base_quat_sensor(self) -> np.ndarray:
        return self.data.sensor('orientation').data.astype(np.float32).copy()

    def base_ang_vel(self) -> np.ndarray:
        return self.data.sensor('angular-velocity').data.astype(np.float32).copy()

    def step_with_torque_callback(self, callback):
        for _ in range(self.decimation):
            torque = callback(self.joint_pos(), self.joint_vel())
            if not np.isfinite(torque).all():
                raise ValueError('Non-finite Flamingo Light torque')
            self.data.ctrl[self.actuator_ids] = torque
            self.mujoco.mj_step(self.model, self.data)
        if self.viewer is not None:
            self.viewer.sync()

    def is_running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            for thread in self._viewer_threads:
                thread.join(timeout=5.0)
            self.viewer = None


class _SafeHeldKeys:
    """Held motion keys resilient to RustDesk/XTest/Wayland where XQueryKeymap may not reflect injected keys."""

    _OPPOSITE = {'w': 's', 's': 'w', 'a': 'd', 'd': 'a', 'q': 'e', 'e': 'q'}

    def __init__(self, deadman_s: float = 0.65):
        self.deadman_s = deadman_s
        self._order: dict[str, int] = {}
        self._last_seen: dict[str, float] = {}
        self._x11_seen_down: set[str] = set()
        self._count = 0

    def press(self, key: str, now: float) -> None:
        opp = self._OPPOSITE.get(key)
        if opp is not None:
            self._order.pop(opp, None)
            self._last_seen.pop(opp, None)
            self._x11_seen_down.discard(opp)
        self._count += 1
        self._order[key] = self._count
        self._last_seen[key] = now

    def clear(self) -> None:
        self._order.clear()
        self._last_seen.clear()
        self._x11_seen_down.clear()

    def update(self, down: set[str] | None, now: float) -> None:
        for key in list(self._order):
            if down is not None and key in down:
                self._x11_seen_down.add(key)
                self._last_seen[key] = now
            elif down is not None and key in self._x11_seen_down:
                # Physical key was observed down via X11 and is now released -> instant stop.
                self._order.pop(key, None)
                self._last_seen.pop(key, None)
                self._x11_seen_down.discard(key)
            elif now - self._last_seen.get(key, 0.0) > self.deadman_s:
                # Fallback deadman for remote desktops (RustDesk/VNC/XTest) or terminals without X11.
                self._order.pop(key, None)
                self._last_seen.pop(key, None)
                self._x11_seen_down.discard(key)

    def targets(self, ranges) -> list[float | None]:
        out: list[float | None] = [None, None, None]
        for key in sorted(self._order, key=self._order.get):
            axis, upper = MOTION_KEYS[key]
            out[axis] = float(ranges[axis][1 if upper else 0])
        return out


def run_flamingo_runtime(args, record_fn):
    """Run Flamingo Light MuJoCo + ONNX Runtime + ROS2 Jazzy control loop."""
    import onnxruntime as ort
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from std_msgs.msg import Float32MultiArray, String

    cfg = json.loads(args._config.read_text())
    if args.terrain == 'flat':
        cfg['model'].pop('stair_terrain', None)
        cfg['model']['flat_ground'] = True
        flat_wz = min(0.80, float(cfg['command']['max_ang_z']))
        cfg['sim_command_ranges']['ang_vel_z'] = [-flat_wz, flat_wz]
    elif args.terrain == 'stairs' and not cfg['model'].get('stair_terrain'):
        cfg['model']['stair_terrain'] = dict(DEFAULT_STAIR_TERRAIN)
        cfg['model']['flat_ground'] = False
    if cfg['model'].get('stair_terrain'):
        if args.stair_height is not None:
            cfg['model']['stair_terrain']['step_height'] = float(args.stair_height)
        if args.stair_width is not None:
            cfg['model']['stair_terrain']['step_width'] = float(args.stair_width)
        if args.stair_steps is not None:
            cfg['model']['stair_terrain']['num_steps'] = int(args.stair_steps)
    if args.base_mass_add is not None:
        cfg['model']['add_base_mass_kg'] = float(args.base_mass_add)
    if args.climb_speed is not None:
        cfg['trained_climb_vel_x'] = [float(args.climb_speed), float(args.climb_speed)]
    for axis_name, arg_name, hard_key in (
        ('lin_vel_x', 'max_lin_x', 'max_lin_x'),
        ('ang_vel_z', 'max_ang_z', 'max_ang_z'),
    ):
        cap = getattr(args, arg_name, None)
        if cap is not None:
            hard = float(cfg['command'][hard_key])
            lim = min(hard, float(cap))
            cfg['sim_command_ranges'][axis_name] = [-lim, lim]

    result = dict(
        execution_domain='VALIDATION_SIM',
        evidence_status='BLOCKED',
        robot='flamingo_light',
        checkpoint=cfg['policy_interface']['checkpoint'],
        checkpoint_sha256=cfg['policy_interface']['checkpoint_sha256'],
        onnx_sha256=cfg['policy_interface']['onnx_sha256'],
        obs_dim=cfg['policy']['obs_dim'],
        history_length=cfg['policy']['history_length'],
        policy_steps=0,
        headless=args.headless,
        terrain=args.terrain,
        stair_terrain=cfg['model'].get('stair_terrain'),
        add_base_mass_kg=cfg['model'].get('add_base_mass_kg'),
    )

    class FlamingoSim2SimNode(Node):
        def __init__(self):
            super().__init__('sim2sim_flamingo_light')
            self.cfg = cfg
            self.auto_climb = bool(args.auto_climb)
            self.has_stair_terrain = bool(cfg['model'].get('stair_terrain'))
            self.command_ranges = cfg['sim_command_ranges']
            self.command_ramp = cfg.get('sim_command_ramp', 1.0)
            self.ang_vel_ramp = cfg.get('sim_ang_vel_ramp', 2.0)
            self._viewer_keys: deque[str] = deque(maxlen=64)
            self.env = FlamingoLightMujocoEnv(
                cfg, viewer_enabled=not args.headless, key_callback=self._on_viewer_key
            )
            self.obs_builder = FlamingoObservationBuilder(cfg)
            self.action_adapter = FlamingoActionAdapter(cfg)
            self.sm = FlamingoStateMachine(cfg, auto_rl=True)

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            self.policy = ort.InferenceSession(
                cfg['policy']['path'], sess_options=opts, providers=['CPUExecutionProvider']
            )
            self.command = np.zeros(3, dtype=np.float32)
            self.command_target = np.zeros(3, dtype=np.float32)
            self.last_action = np.zeros(4, dtype=np.float32)
            self.delay_substeps = int(cfg['control'].get('actuator_delay_substeps', 0))
            self._action_delay_q: deque[np.ndarray] = deque(
                [np.zeros(4, dtype=np.float32)] * (self.delay_substeps + 1),
                maxlen=self.delay_substeps + 1,
            )
            self.steps = 0
            self.was_rl = False
            self.stair_rl_elapsed = 0.0
            self.stair_top_hold = 0.0
            self.max_dx = 0.0
            self.max_dz = 0.0

            if self.auto_climb:
                climb_vx = cfg.get('trained_climb_vel_x', [0.45, 0.55])
                self.command_target[0] = float(sum(climb_vx) / 2.0)

            for prefix in ('/flamingo', '/tita'):
                self.create_subscription(String, f'{prefix}/command/manager/cmd_key', self._cmd_key_cb, 10)
                self.create_subscription(Twist, f'{prefix}/command/manager/cmd_twist', self._cmd_twist_cb, 10)
            self.obs_pub = self.create_publisher(Float32MultiArray, '/sim2sim/debug/obs', 10)
            self.action_pub = self.create_publisher(Float32MultiArray, '/sim2sim/debug/action', 10)
            self.timer = self.create_timer(self.env.control_dt, self._step)
            self.get_logger().info(
                f"Flamingo Light ready ({cfg['policy']['obs_dim']}-dim, hist={cfg['policy']['history_length']}, "
                f"mass={float(self.env.model.body_mass.sum()):.2f}kg)"
            )

        def _on_viewer_key(self, keycode: int):
            # Support arrow keys + c/r/0/1/2/6 directly in the MuJoCo viewer window (avoid w/a/s/d viewer shortcuts).
            mapped = {
                265: 'w',  # GLFW_KEY_UP
                264: 's',  # GLFW_KEY_DOWN
                263: 'a',  # GLFW_KEY_LEFT
                262: 'd',  # GLFW_KEY_RIGHT
                ord('C'): 'c',
                ord('R'): 'r',
                ord('0'): '0',
                ord('1'): '1',
                ord('2'): '2',
                ord('6'): '6',
            }.get(int(keycode))
            if mapped is not None:
                self._viewer_keys.append(mapped)

        def _cmd_key_cb(self, message):
            if message.data in ('pose_stand', 'reset'):
                self.env.reset()
                self.command[:] = self.command_target[:] = 0.0
                self.last_action[:] = 0.0
                self.stair_rl_elapsed = 0.0
                self.stair_top_hold = 0.0
                self.obs_builder.reset()
                self.was_rl = False
                if self.auto_climb:
                    self.sm.request('rl', self.env.joint_pos())
                    climb_vx = self.cfg.get('trained_climb_vel_x', [0.45, 0.55])
                    self.command_target[0] = float(sum(climb_vx) / 2.0)
                else:
                    self.sm.request('rl', self.env.joint_pos())
            elif message.data in ('balance', 'rl_0'):
                if not self.sm.request('rl', self.env.joint_pos()):
                    self.get_logger().warn('RL rejected: press 1 (transform_up) first')
            elif message.data in ('idle', 'transform_up'):
                self.sm.request(message.data, self.env.joint_pos())
            self.get_logger().info(f'state: {self.sm.state}')

        def _cmd_twist_cb(self, message):
            for idx, (val, name) in enumerate(zip(
                (message.linear.x, message.linear.y, message.angular.z),
                ('lin_vel_x', 'lin_vel_y', 'ang_vel_z'),
            )):
                self.command_target[idx] = np.clip(val, *self.command_ranges.get(name, [0.0, 0.0]))
            if not self.has_stair_terrain and self.command_ramp is None:
                self.command[:] = self.command_target

        def _step(self):
            if not self.env.is_running():
                rclpy.try_shutdown()
                return
            self.sm.update(self.env.control_dt)
            is_rl = self.sm.state == 'rl'
            if not is_rl or not self.was_rl:
                self.obs_builder.reset()
                self.action_adapter.reset()
                self.last_action[:] = 0.0
                self._action_delay_q.clear()
                init_vec = (
                    np.array([self.action_adapter.sh_default, self.action_adapter.sh_default, 0.0, 0.0], dtype=np.float32)
                    if self.action_adapter.predictive_braking
                    else np.zeros(4, dtype=np.float32)
                )
                for _ in range(self.delay_substeps + 1):
                    self._action_delay_q.append(init_vec.copy())
                if self.has_stair_terrain:
                    self.command[:] = 0.0
                    self.stair_rl_elapsed = 0.0
                    self.stair_top_hold = 0.0
            self.was_rl = is_rl

            quat = self.env.base_quat_sensor()
            ang_vel = self.env.base_ang_vel()
            lin_vel_b = (quat_wxyz_to_rotmat(quat).T @ self.env.base_lin_vel()).astype(np.float32)
            jp0 = self.env.joint_pos()
            jv0 = self.env.joint_vel()
            obs = self.obs_builder.build(
                jp0,
                jv0,
                self.env.passive_leg_pos(),
                quat,
                lin_vel_b,
                ang_vel,
                self.command,
                self.last_action,
            )

            action = np.zeros(4, dtype=np.float32)
            if is_rl:
                action = self.policy.run(['nn_output'], {'nn_input0': obs.reshape(1, -1)})[0].reshape(4)
                action = np.clip(action, -1.0, 1.0)
                if self.action_adapter.predictive_braking:
                    braked_targets = self.action_adapter.targets(action, jp0, jv0)
                    def _apply_delayed(q, qd):
                        self._action_delay_q.append(braked_targets.copy())
                        return self.action_adapter.compute_packet(
                            self._action_delay_q[0], q, qd, self.delay_substeps,
                        )
                else:
                    def _apply_delayed(q, qd):
                        self._action_delay_q.append(action.copy())
                        return self.action_adapter.compute(self._action_delay_q[0], q, qd)
                self.env.step_with_torque_callback(_apply_delayed)
                if self.has_stair_terrain:
                    self.stair_rl_elapsed += self.env.control_dt
                    settle = float(self.cfg.get('sim_command_initial_phase_time', 1.2)) if (self.auto_climb or args.headless) else 0.0
                    pos = self.env.base_pos()
                    st = self.cfg['model']['stair_terrain']
                    top_x = float(st['approach_length']) + float(st['num_steps']) * float(st['step_width']) + 0.8
                    at_top = self.auto_climb and pos[0] >= top_x
                    desired_vx = 0.0 if (self.stair_rl_elapsed < settle or at_top) else float(self.command_target[0])
                    step_lim = np.inf if self.command_ramp is None else self.command_ramp * self.env.control_dt
                    wz_lim = np.inf if self.ang_vel_ramp is None else self.ang_vel_ramp * self.env.control_dt
                    self.command[0] += np.clip(desired_vx - self.command[0], -step_lim, step_lim)
                    self.command[1] = self.command_target[1]
                    self.command[2] += np.clip(self.command_target[2] - self.command[2], -wz_lim, wz_lim)
                    rot_b = quat_wxyz_to_rotmat(self.env.base_quat())
                    if self.auto_climb and self.env.viewer is not None:
                        if at_top or rot_b[2, 2] < 0.55:
                            self.stair_top_hold += self.env.control_dt
                            if self.stair_top_hold >= (2.5 if at_top else 1.2):
                                self._cmd_key_cb(String(data='reset'))
                        else:
                            self.stair_top_hold = 0.0
                else:
                    step_lim = np.inf if self.command_ramp is None else self.command_ramp * self.env.control_dt
                    wz_lim = np.inf if self.ang_vel_ramp is None else self.ang_vel_ramp * self.env.control_dt
                    self.command[0] += np.clip(self.command_target[0] - self.command[0], -step_lim, step_lim)
                    self.command[1] = self.command_target[1]
                    self.command[2] += np.clip(self.command_target[2] - self.command[2], -wz_lim, wz_lim)
            else:
                self.env.step_with_torque_callback(self.sm.torque)

            pos = self.env.base_pos()
            self.max_dx = max(self.max_dx, float(pos[0]))
            self.max_dz = max(self.max_dz, float(pos[2]))
            if self.env.viewer is not None:
                rpy = quat_wxyz_to_rpy(self.env.base_quat())
                vel_b = quat_wxyz_to_rotmat(quat).T @ self.env.base_lin_vel()
                st = self.cfg['model'].get('stair_terrain')
                title = (
                    f"Flamingo Light stairs ({st['step_height']*100:.0f}cm x {st['step_width']*100:.0f}cm, {st['num_steps']}st) | state"
                    if st else 'Flamingo Light flat | state'
                )
                self.env.viewer.set_texts((
                    None,
                    None,
                    f'{title}\nCMD vx / wz\nACT vx\nPitch deg\nPos x / z (m)',
                    f'{self.sm.state}\n{self.command[0]:+.2f} / {self.command[2]:+.2f}\n'
                    f'{vel_b[0]:+.3f}\n{np.degrees(rpy[1]):+.1f}\n{pos[0]:+.2f} / {pos[2]:+.2f}',
                ))

            self.last_action = action.copy()
            self.steps += 1
            self.obs_pub.publish(Float32MultiArray(data=obs.astype(float).tolist()))
            self.action_pub.publish(Float32MultiArray(data=action.astype(float).tolist()))

        def run_interactive(self):
            has_tty = sys.stdin.isatty()
            saved = termios.tcgetattr(sys.stdin) if has_tty else None
            target = np.zeros(3)
            cruise_latch = bool(self.auto_climb)
            climb_vx = self.cfg.get('trained_climb_vel_x', [0.45, 0.55])
            cruise_vx = float(sum(climb_vx) / 2.0)
            motion_ranges = (
                self.command_ranges['lin_vel_x'],
                self.command_ranges.get('lin_vel_y', [0.0, 0.0]),
                self.command_ranges['ang_vel_z'],
            )
            held = _SafeHeldKeys(deadman_s=0.65)
            x11_keys = None
            if has_tty:
                try:
                    x11_keys = X11KeyState(MOTION_KEYS)
                except OSError:
                    x11_keys = None
            print(
                '[VALIDATION_SIM] Flamingo Light Keys:\n'
                '  Terminal: w/s or Up/Down=fwd/back, a/d or Left/Right=yaw, c=climb latch, r=stop, 2=reset, 6=idle, 0=RL, Ctrl-C=quit\n'
                '  MuJoCo Viewer: Arrow keys (Up/Down/Left/Right)=drive/turn, c=climb latch, r=stop, 2=reset, 6=idle, 0=RL',
                flush=True,
            )

            def _read_terminal_keys() -> list[str]:
                keys: list[str] = []
                while select.select([sys.stdin], [], [], 0.0)[0]:
                    ch = sys.stdin.read(1)
                    if ch == '\x03':
                        raise KeyboardInterrupt
                    if ch == '\x1b':
                        # Decode ANSI arrow keys (\x1b[A/B/C/D).
                        if select.select([sys.stdin], [], [], 0.005)[0]:
                            ch2 = sys.stdin.read(1)
                            if ch2 == '[' and select.select([sys.stdin], [], [], 0.005)[0]:
                                ch3 = sys.stdin.read(1)
                                arrow = {'A': 'w', 'B': 's', 'D': 'a', 'C': 'd'}.get(ch3)
                                if arrow is not None:
                                    keys.append(arrow)
                        continue
                    keys.append({'ㅈ': 'w', 'ㄴ': 's', 'ㅁ': 'a', 'ㅇ': 'd', 'ㅊ': 'c', 'ㄱ': 'r'}.get(ch, ch.lower()))
                return keys

            try:
                if has_tty:
                    tty.setcbreak(sys.stdin.fileno())
                while rclpy.ok() and self.env.is_running():
                    timeout = max(0.0, min(self.timer.time_until_next_call() / 1e9, 0.01))
                    pending_keys: list[str] = []
                    if has_tty and select.select([sys.stdin], [], [], timeout)[0]:
                        pending_keys.extend(_read_terminal_keys())
                    elif not has_tty and timeout > 0.0:
                        time.sleep(timeout)
                    while self._viewer_keys:
                        pending_keys.append(self._viewer_keys.popleft())

                    now = time.monotonic()
                    for key in pending_keys:
                        if key in MOTION_KEYS:
                            held.press(key, now)
                            if key in 'ws':
                                cruise_latch = False
                        elif key == 'c':
                            cruise_latch = not cruise_latch
                        elif key == 'r':
                            cruise_latch = False
                            held.clear()
                        elif key in '0126':
                            self._cmd_key_cb(String(data={'0': 'balance', '1': 'transform_up', '2': 'reset', '6': 'idle'}[key]))
                            held.clear()
                            cruise_latch = (key == '2' and self.auto_climb)

                    held.update(None if x11_keys is None else x11_keys.down(), now)
                    commanded = held.targets(motion_ranges)
                    target[:] = [0.0 if v is None else v for v in commanded]
                    if cruise_latch and commanded[0] is None:
                        target[0] = cruise_vx
                    msg = Twist()
                    msg.linear.x, msg.linear.y, msg.angular.z = target.tolist()
                    self._cmd_twist_cb(msg)
                    rclpy.spin_once(self, timeout_sec=0.0)
            finally:
                if x11_keys is not None:
                    x11_keys.close()
                if saved is not None:
                    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, saved)

    node = None
    try:
        rclpy.init()
        node = FlamingoSim2SimNode()
        if args.headless:
            target = args.command or [0.55, 0.0, 0.0]
            msg = Twist()
            msg.linear.x, msg.linear.y, msg.angular.z = target
            node._cmd_twist_cb(msg)
            result['fixed_command'] = target
            for _ in range(args.steps or 900):
                node._step()
            result.update(
                evidence_status='PASS',
                detail='Finite Flamingo Light MuJoCo playback completed.',
            )
        else:
            node.run_interactive()
            result.update(
                evidence_status='PASS',
                detail='Flamingo Light viewer closed cleanly.',
            )
    except KeyboardInterrupt:
        result.update(evidence_status='SUSPICIOUS', detail='Operator stopped playback.')
    except Exception as error:
        result.update(evidence_status='FAIL', detail=f'{type(error).__name__}: {error}')
        raise
    finally:
        rclpy.try_shutdown()
        if node is not None:
            result['policy_steps'] = node.steps
            result['final_state'] = node.sm.state
            result['final_base_position_m'] = node.env.base_pos().tolist()
            result['max_dx_m'] = round(node.max_dx, 3)
            result['max_dz_m'] = round(node.max_dz, 3)
            threads = list(node.env._viewer_threads)
            node.env.close()
            result['viewer_threads_stopped'] = all(not t.is_alive() for t in threads)
            node.destroy_node()
        record_fn(result, 'sim2sim')
        print('[VALIDATION_SIM] ' + json.dumps(result), flush=True)
