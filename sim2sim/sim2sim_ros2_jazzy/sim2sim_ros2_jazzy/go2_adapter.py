"""VALIDATION_SIM: Unitree Go2 rear-leg bipedal stand sim2sim adapter (SAC++ .pt -> ONNX -> MuJoCo + ROS2 Jazzy)."""

from __future__ import annotations

from collections import deque
import hashlib
import json
import math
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

from .adapter import quat_wxyz_to_rotmat
from .flamingo_light_adapter import _SafeHeldKeys
from .go2_joystick import INPUT_TIMEOUT_S, JOY_TOPIC, Go2Joystick, RemoteFrame
from .keyboard import MOTION_KEYS, X11KeyState

REPO = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parents[1]

FRONT_JOINTS = (
    'FL_hip_joint',
    'FL_thigh_joint',
    'FL_calf_joint',
    'FR_hip_joint',
    'FR_thigh_joint',
    'FR_calf_joint',
)
REAR_JOINTS = (
    'RL_hip_joint',
    'RL_thigh_joint',
    'RL_calf_joint',
    'RR_hip_joint',
    'RR_thigh_joint',
    'RR_calf_joint',
)
JOINTS = FRONT_JOINTS + REAR_JOINTS

ACTUATORS = (
    'FL_hip',
    'FL_thigh',
    'FL_calf',
    'FR_hip',
    'FR_thigh',
    'FR_calf',
    'RL_hip',
    'RL_thigh',
    'RL_calf',
    'RR_hip',
    'RR_thigh',
    'RR_calf',
)

# Rear support feet first ([:2]), lifted front feet second ([2:]), matching mj_lab/robots/go2/robot_cfg.py.
REAR_FOOT_GEOMS = ('RL', 'RR')
FRONT_FOOT_GEOMS = ('FL', 'FR')
FOOT_GEOMS = REAR_FOOT_GEOMS + FRONT_FOOT_GEOMS
STARTUP_HOLD_STIFFNESS_SCALE = 3.0
STARTUP_POLICY_BLEND_S = 0.12
CLAP_BURST_COUNT = 3
CLAP_BURST_BLEND_S = 0.16
CLAP_BURST_CONTACT_S = 0.04
CLAP_BURST_OPEN_GAP_M = 0.06
CLAP_BURST_START_TIMEOUT_S = 1.2
CLAP_BURST_PHASE_TIMEOUT_S = 0.65

SINGLE_FRAME_TERMS_STAND = (
    ('joint_pos', 12),
    ('joint_vel', 12),
    ('base_ang_vel', 3),
    ('projected_gravity', 3),
    ('actions', 12),
    ('commands', 4),
    ('reference_error', 12),
)
SINGLE_FRAME_TERMS_WALK = (
    ('joint_pos', 12),
    ('joint_vel', 12),
    ('base_ang_vel', 3),
    ('projected_gravity', 3),
    ('actions', 12),
    ('commands', 7),
    ('reference_error', 12),
    ('gait_clock', 2),
)
SINGLE_FRAME_TERMS = SINGLE_FRAME_TERMS_STAND
SINGLE_FRAME_DIM_STAND = sum(dim for _, dim in SINGLE_FRAME_TERMS_STAND)  # 58
SINGLE_FRAME_DIM_WALK = sum(dim for _, dim in SINGLE_FRAME_TERMS_WALK)    # 63
SINGLE_FRAME_DIM = SINGLE_FRAME_DIM_STAND


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_go2_checkpoint() -> Path:
    """Locate the newest local Go2 bipedal SAC++ checkpoint when --ckpt is omitted."""
    candidates = []
    for root in (REPO / 'sim2sim/checkpoints/go2', REPO / 'mj_lab/logs/sacpp'):
        if root.is_dir():
            for pt in root.rglob('*go2*.pt'):
                if pt.is_file():
                    candidates.append(pt)
    if not candidates:
        raise ValueError(
            'No Go2 checkpoint found; pass --ckpt /path/to/checkpoint.pt'
        )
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


def describe_go2_checkpoint(path: Path, obs_dim: int | None = None) -> tuple[Path, dict]:
    """Build the verified Go2 rear-leg stand sim2sim config from YAML + checkpoint metadata."""
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.suffix != '.pt':
        raise ValueError(f'Go2 --ckpt must be a SAC++ .pt checkpoint: {path}')

    cfg = _read_yaml_safe(PACKAGE / 'config/go2.yaml')
    mj_yaml_path = _sidecar(path, 'mjlab_env.yaml')
    mj_env = _read_yaml_safe(mj_yaml_path) if mj_yaml_path is not None else {}

    robot = cfg['robot']
    robot_entity = mj_env.get('scene', {}).get('entities', {}).get('robot', {})
    init_pos = robot_entity.get('init_state', {}).get('pos')
    if isinstance(init_pos, list) and len(init_pos) == 3:
        robot['reset_base_pos'] = [float(v) for v in init_pos]
    init_jpos = robot_entity.get('init_state', {}).get('joint_pos', {})
    if isinstance(init_jpos, dict) and init_jpos:
        for j in JOINTS:
            if j in init_jpos:
                robot['default_joint_pos'][j] = float(init_jpos[j])

    artic = robot_entity.get('articulation', {})
    if 'soft_joint_pos_limit_factor' in artic:
        robot['soft_joint_pos_limit_factor'] = float(artic['soft_joint_pos_limit_factor'])
    acts = artic.get('actuators', [])
    if isinstance(acts, list) and len(acts) >= 2:
        hip_act, knee_act = acts[0], acts[1]
        if 'stiffness' in hip_act:
            robot['hip_kp'] = float(hip_act['stiffness'])
        if 'damping' in hip_act:
            robot['hip_kd'] = float(hip_act['damping'])
        if 'effort_limit' in hip_act:
            robot['hip_effort'] = float(hip_act['effort_limit'])
        if 'stiffness' in knee_act:
            robot['knee_kp'] = float(knee_act['stiffness'])
        if 'damping' in knee_act:
            robot['knee_kd'] = float(knee_act['damping'])
        if 'effort_limit' in knee_act:
            robot['knee_effort'] = float(knee_act['effort_limit'])
        d_min = int(hip_act.get('delay_min_lag', 0))
        d_max = int(hip_act.get('delay_max_lag', 0))
        cfg['control']['trained_delay_substeps'] = [d_min, d_max]

    jp_cfg = mj_env.get('actions', {}).get('joint_pos', {})
    if isinstance(jp_cfg.get('scale'), dict):
        for j in JOINTS:
            if j in jp_cfg['scale']:
                robot['action_scale'][j] = float(jp_cfg['scale'][j])

    stand_cmd = mj_env.get('commands', {}).get('stand', {})
    if 'rise_time' in stand_cmd:
        cfg['stand']['rise_time'] = float(stand_cmd['rise_time'])
    if 'ready_hold_s' in stand_cmd:
        cfg['stand']['ready_hold_s'] = float(stand_cmd['ready_hold_s'])
    if 'nonfoot_contact_threshold' in stand_cmd:
        cfg['stand']['nonfoot_contact_threshold'] = float(stand_cmd['nonfoot_contact_threshold'])

    # Load reference table (prefer checkpoint's embedded table if present, else repo JSON).
    ref_json_path = REPO / cfg['model']['reference_json']
    if (
        isinstance(stand_cmd.get('reference_joints'), list)
        and len(stand_cmd['reference_joints']) >= 2
        and isinstance(stand_cmd.get('reference_heights'), list)
        and isinstance(stand_cmd.get('reference_pitches'), list)
    ):
        cfg['stand']['reference_joints'] = stand_cmd['reference_joints']
        cfg['stand']['reference_heights'] = stand_cmd['reference_heights']
        cfg['stand']['reference_pitches'] = stand_cmd['reference_pitches']
    else:
        ref_data = json.loads(ref_json_path.read_text())
        cfg['stand']['reference_joints'] = [p['joints'] for p in ref_data['poses']]
        cfg['stand']['reference_heights'] = [p['height'] for p in ref_data['poses']]
        cfg['stand']['reference_pitches'] = [p['pitch'] for p in ref_data['poses']]

    pol_obs_cfg = mj_env.get('observations', {}).get('policy', {})
    pol_terms = pol_obs_cfg.get('terms', {}) if isinstance(pol_obs_cfg, dict) else {}
    has_walk = ('gait_clock' in pol_terms) or ('vx_range' in stand_cmd)
    hist_len = pol_obs_cfg.get('history_length')
    if obs_dim is not None:
        if obs_dim % SINGLE_FRAME_DIM_WALK == 0 and (has_walk or obs_dim % SINGLE_FRAME_DIM_STAND != 0):
            frame_dim = SINGLE_FRAME_DIM_WALK
            hist_len = obs_dim // SINGLE_FRAME_DIM_WALK
            has_walk = True
        elif obs_dim % SINGLE_FRAME_DIM_STAND == 0:
            frame_dim = SINGLE_FRAME_DIM_STAND
            hist_len = obs_dim // SINGLE_FRAME_DIM_STAND
            has_walk = False
        else:
            raise ValueError(
                f'Go2 obs_dim must be a multiple of {SINGLE_FRAME_DIM_STAND} or {SINGLE_FRAME_DIM_WALK}, got {obs_dim}'
            )
    else:
        frame_dim = SINGLE_FRAME_DIM_WALK if has_walk else SINGLE_FRAME_DIM_STAND
        hist_len = int(hist_len) if hist_len else 3
        obs_dim = frame_dim * hist_len

    cfg['stand']['is_walk'] = bool(has_walk)
    if has_walk:
        cfg['stand']['vx_range'] = [float(v) for v in stand_cmd.get('vx_range', [-0.40, 0.60])]
        cfg['stand']['vy_range'] = [float(v) for v in stand_cmd.get('vy_range', [0.0, 0.0])]
        cfg['stand']['yaw_range'] = [float(v) for v in stand_cmd.get('yaw_range', [-0.80, 0.80])]
        cfg['stand']['velocity_ramp_s'] = float(stand_cmd.get('velocity_ramp_s', 0.80))
        cfg['stand']['velocity_slew_rate'] = float(stand_cmd.get('velocity_slew_rate', 0.70))
        cfg['stand']['gait_frequency'] = float(stand_cmd.get('gait_frequency', 1.6))
        if stand_cmd.get('clap_reference'):
            cfg['stand']['clap_reference'] = [float(q) for q in stand_cmd['clap_reference']]
            cfg['stand']['clap_blend_s'] = float(stand_cmd['clap_blend_s'])
            cfg['stand']['clap_front_residual'] = float(stand_cmd['clap_front_residual'])

    robot['default_joint_angles'] = [float(robot['default_joint_pos'][j]) for j in JOINTS]
    robot['action_scale_vec'] = [float(robot['action_scale'][j]) for j in JOINTS]
    robot['joint_kp'] = [
        float(robot['knee_kp']) if j.endswith('_calf_joint') else float(robot['hip_kp'])
        for j in JOINTS
    ]
    robot['joint_kd'] = [
        float(robot['knee_kd']) if j.endswith('_calf_joint') else float(robot['hip_kd'])
        for j in JOINTS
    ]
    robot['torque_limit'] = [
        float(robot['knee_effort']) if j.endswith('_calf_joint') else float(robot['hip_effort'])
        for j in JOINTS
    ]

    cfg['policy'] = {
        'obs_dim': int(obs_dim),
        'frame_dim': int(frame_dim),
        'act_dim': 12,
        'history_length': int(hist_len),
        'is_walk': bool(has_walk),
    }
    sources = {str(path): sha256(path)}
    if mj_yaml_path is not None:
        sources[str(mj_yaml_path)] = sha256(mj_yaml_path)
    if ref_json_path.is_file():
        sources[str(ref_json_path)] = sha256(ref_json_path)
    cfg['policy_interface'] = {
        'schema_version': 1,
        'robot': 'go2',
        'algorithm': 'SAC++',
        'checkpoint': str(path),
        'checkpoint_sha256': sha256(path),
        'sources': sources,
        'adapter_sources': {
            Path(__file__).name: sha256(Path(__file__)),
            'go2.yaml': sha256(PACKAGE / 'config/go2.yaml'),
        },
    }
    return path, cfg


def export_directory(checkpoint: Path) -> Path:
    return checkpoint.parent / 'sim2sim' / checkpoint.stem


def fingerprint(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def prepared_go2_config(checkpoint: Path) -> Path | None:
    path = Path(checkpoint).expanduser().resolve()
    output = export_directory(path)
    try:
        manifest = json.loads((output / 'manifest.json').read_text())
        cfg_saved = json.loads((output / 'config.json').read_text())
        obs_dim = int(cfg_saved['policy']['obs_dim'])
        _, expected_cfg = describe_go2_checkpoint(path, obs_dim=obs_dim)
        if (
            manifest['fingerprint'] == fingerprint(expected_cfg)
            and manifest['onnx_sha256'] == sha256(output / 'policy.onnx')
            and manifest['config_sha256'] == sha256(output / 'config.json')
        ):
            return output / 'config.json'
    except (OSError, ValueError, KeyError):
        pass
    return None


def prepare_go2_checkpoint(checkpoint: Path, validation_python: Path) -> Path:
    """Export SAC++ Go2 checkpoint (obs_normalizer + ReportActor) to verified ONNX."""
    import onnx
    import torch

    sacpp_root = REPO / 'mj_lab' / 'sacpp'
    for p in (str(REPO), str(sacpp_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from mj_lab.scripts.play_sacpp import load_policy

    path = Path(checkpoint).expanduser().resolve()
    n_obs, n_act, _ = _infer_actor_dims_from_pt(path)
    if n_act != 12:
        raise ValueError(f'Go2 expects 12 actions, got {n_act}')
    path, cfg = describe_go2_checkpoint(path, obs_dim=n_obs)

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
        'robot': 'go2',
        'checkpoint_sha256': cfg['policy_interface']['checkpoint_sha256'],
        'onnx_sha256': cfg['policy_interface']['onnx_sha256'],
        'config_sha256': sha256(config_path),
        'fingerprint': source_fp,
        'parity': json.loads(result.stdout),
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(
        f'[VALIDATION_SIM] Prepared Go2 {path}; '
        f'observations={n_obs} ({cfg["policy"]["history_length"]}x{cfg["policy"]["frame_dim"]}), actions=12; '
        f'parity={manifest["parity"]}',
        flush=True,
    )
    return config_path


class Go2StandSchedule:
    """CPU stand/walk command scheduler with an optional handset clap sequence."""

    def __init__(self, cfg: dict):
        stand = cfg['stand']
        self.is_walk = bool(stand.get('is_walk', False) or cfg.get('policy', {}).get('is_walk', False))
        self.table = np.asarray(stand['reference_joints'], dtype=np.float32)
        self.heights = np.asarray(stand['reference_heights'], dtype=np.float32)
        self.pitches = np.asarray(stand['reference_pitches'], dtype=np.float32)
        self.rise_time = float(stand.get('rise_time', 2.5))
        self.ready_hold_s = float(stand.get('ready_hold_s', 0.30))
        self.nonfoot_threshold = float(stand.get('nonfoot_contact_threshold', 5.0))
        self.foot_radius = float(cfg['robot'].get('foot_radius', 0.022))
        self.vx_range = tuple(float(v) for v in stand.get('vx_range', [-0.40, 0.60]))
        self.vy_range = tuple(float(v) for v in stand.get('vy_range', [0.0, 0.0]))
        self.yaw_range = tuple(float(v) for v in stand.get('yaw_range', [-0.80, 0.80]))
        self.velocity_ramp_s = float(stand.get('velocity_ramp_s', 0.80))
        self.velocity_slew_rate = float(stand.get('velocity_slew_rate', 0.70))
        self.gait_frequency = float(stand.get('gait_frequency', 1.6))
        self.clap_reference = np.asarray(stand.get('clap_reference', ()), dtype=np.float32)
        self.clap_blend_s = float(stand.get('clap_blend_s', 0.40))
        self.clap_front_residual = float(stand.get('clap_front_residual', 0.20))
        self.reset()

    def reset(self, stand_at: float | None = None) -> None:
        self.progress = 0.0
        self.elapsed = 0.0
        self.delay = float('inf') if stand_at is None else float(stand_at)
        self.requested_mode = stand_at is not None
        self.mode_active = self.requested_mode and (self.delay <= 0.0)
        self.ready_time = 0.0
        self.ever_ready = False
        self.desired_velocity = np.zeros(3, dtype=np.float32)
        self.velocity = np.zeros(3, dtype=np.float32)
        self.phase = 0.0
        self.walking_time = 0.0
        self.pending_sit = False
        self.clap_requested = False
        self.clap_enabled = False
        self.clap_alpha = 0.0
        self.clap_stable = 0.0
        self.clap_burst_active = False
        self.clap_burst_contact_times_s: list[float] = []
        self.clap_burst_duration_s = None
        self._clap_burst_started_at = 0.0
        self._clap_burst_phase_at = 0.0
        self._clap_burst_contact_time = 0.0

    def set_velocity_target(self, vx: float, vy: float, wz: float) -> None:
        self.desired_velocity[0] = float(np.clip(vx, *self.vx_range))
        self.desired_velocity[1] = float(np.clip(vy, *self.vy_range))
        self.desired_velocity[2] = float(np.clip(wz, *self.yaw_range))
        if np.any(self.desired_velocity):
            self.set_clap(False)

    def set_clap(self, enabled: bool) -> None:
        if not enabled:
            self.clap_requested = False
            self.clap_enabled = False
            self.clap_burst_active = False
        elif not self.clap_burst_active and self._can_clap():
            self.clap_requested = True

    def _can_clap(self) -> bool:
        return bool(self.clap_reference.size and self.ever_ready and self.mode_active and not self.pending_sit
                    and not self.is_moving() and not np.any(self.desired_velocity))

    def start_clap_burst(self) -> bool:
        if self.clap_burst_active or self.clap_requested or self.clap_alpha > 0.0 or not self._can_clap():
            return False
        self.clap_burst_active = self.clap_requested = True
        self.clap_burst_contact_times_s.clear()
        self.clap_burst_duration_s = None
        self._clap_burst_started_at = self._clap_burst_phase_at = self.elapsed
        self._clap_burst_contact_time = 0.0
        return True

    def _step_clap_burst(self, dt: float, front_touch: bool, front_gap: float) -> None:
        phase_elapsed = self.elapsed - self._clap_burst_phase_at
        if self.clap_requested and not self.clap_enabled:
            if self.clap_stable >= self.ready_hold_s:
                self.clap_enabled = True
                self._clap_burst_phase_at = self.elapsed
            elif phase_elapsed >= CLAP_BURST_START_TIMEOUT_S:
                self.set_clap(False)
            return
        if phase_elapsed >= CLAP_BURST_PHASE_TIMEOUT_S:
            self.set_clap(False)
        elif self.clap_enabled:
            self._clap_burst_contact_time = self._clap_burst_contact_time + dt if front_touch else 0.0
            if self._clap_burst_contact_time >= CLAP_BURST_CONTACT_S:
                self.clap_burst_contact_times_s.append(self.elapsed - self._clap_burst_started_at)
                self.clap_requested = self.clap_enabled = False
                self._clap_burst_phase_at = self.elapsed
        elif self.clap_alpha == 0.0 and not front_touch and front_gap >= CLAP_BURST_OPEN_GAP_M:
            if len(self.clap_burst_contact_times_s) == CLAP_BURST_COUNT:
                self.clap_burst_duration_s = self.elapsed - self._clap_burst_started_at
                self.set_clap(False)
            else:
                self.clap_requested = self.clap_enabled = True
                self._clap_burst_contact_time = 0.0
                self._clap_burst_phase_at = self.elapsed

    @property
    def front_residual_scale(self) -> float:
        return 1.0 - self.clap_alpha * (1.0 - self.clap_front_residual)

    def set_stand(self, stand: bool) -> None:
        if stand:
            self.pending_sit = False
            self.requested_mode = True
            self.delay = self.elapsed
            self.mode_active = True
            return
        self.set_clap(False)
        # If walking with non-zero velocity, smoothly decelerate to zero before sitting down.
        if self.is_walk and self.mode_active and (
            float(np.linalg.norm(self.velocity[:2])) > 0.06 or abs(float(self.velocity[2])) > 0.12 or self.clap_alpha > 0.0
        ):
            self.pending_sit = True
            self.desired_velocity[:] = 0.0
            return
        self.pending_sit = False
        self.requested_mode = False
        self.delay = self.elapsed
        self.mode_active = False
        self.ready_time = 0.0
        self.ever_ready = False
        self.velocity[:] = 0.0
        self.phase = 0.0
        self.walking_time = 0.0

    def toggle_stand(self) -> bool:
        want_stand = (not self.requested_mode) or self.pending_sit
        self.set_stand(want_stand)
        return want_stand

    def is_moving(self) -> bool:
        return bool(
            self.is_walk
            and self.ever_ready
            and self.mode_active
            and (float(np.linalg.norm(self.velocity[:2])) > 0.06 or abs(float(self.velocity[2])) > 0.12)
        )

    def gait_clock(self) -> np.ndarray:
        if not self.is_moving():
            return np.zeros(2, dtype=np.float32)
        ang = self.phase * (2.0 * math.pi)
        return np.array([math.sin(ang), math.cos(ang)], dtype=np.float32)

    def _interp_1d(self, values: np.ndarray, progress: float | None = None) -> float:
        p = float(np.clip(self.progress if progress is None else progress, 0.0, 1.0))
        coord = p * (len(values) - 1)
        idx = int(min(max(math.floor(coord), 0), len(values) - 2))
        mix = coord - idx
        return float(values[idx] * (1.0 - mix) + values[idx + 1] * mix)

    def reference_joints(self, progress: float | None = None) -> np.ndarray:
        p = float(np.clip(self.progress if progress is None else progress, 0.0, 1.0))
        coord = p * (len(self.table) - 1)
        idx = int(min(max(math.floor(coord), 0), len(self.table) - 2))
        mix = coord - idx
        joints = (self.table[idx] * (1.0 - mix) + self.table[idx + 1] * mix).astype(np.float32)
        if progress is None and self.clap_alpha > 0.0:
            joints[:6] += self.clap_alpha * (self.clap_reference - joints[:6])
        return joints

    def reference_height(self, progress: float | None = None) -> float:
        return self._interp_1d(self.heights, progress)

    def reference_pitch(self, progress: float | None = None) -> float:
        return self._interp_1d(self.pitches, progress)

    def command(self) -> np.ndarray:
        base = np.array(
            [
                1.0 if self.mode_active else 0.0,
                float(self.progress),
                1.0 if self.ever_ready else 0.0,
                self.reference_height(),
            ],
            dtype=np.float32,
        )
        if not self.is_walk:
            return base
        return np.concatenate((base, self.velocity.astype(np.float32)), axis=0)

    def update(
        self,
        dt: float,
        base_z: float,
        projected_gravity_b: np.ndarray,
        feet_pos_z: np.ndarray,
        foot_contacts: np.ndarray,
        nonfoot_contact: bool,
        heading_velocity: np.ndarray | None = None,
        *,
        front_touch: bool = False,
        front_gap: float = 0.0,
    ) -> bool:
        self.elapsed += dt
        if self.pending_sit:
            self.desired_velocity[:] = 0.0
            if (float(np.linalg.norm(self.velocity[:2])) <= 0.05 and abs(float(self.velocity[2])) <= 0.10
                    and self.clap_alpha == 0.0):
                self.pending_sit = False
                self.requested_mode = False
                self.delay = self.elapsed
                self.ready_time = 0.0
                self.ever_ready = False
        self.mode_active = self.requested_mode and (self.elapsed >= self.delay)
        direction = 1.0 if self.mode_active else -1.0
        self.progress = float(np.clip(self.progress + direction * dt / self.rise_time, 0.0, 1.0))

        front_h = feet_pos_z[2:] - self.foot_radius
        upright = bool(
            projected_gravity_b[0] < -0.90
            and base_z > 0.40
            and bool(np.all(front_h > 0.20))
            and (not bool(np.any(foot_contacts[2:])))
            and bool(np.any(foot_contacts[:2]))
        )
        supported = (
            upright
            and bool(np.all(foot_contacts[:2]))
            and (not bool(np.any(foot_contacts[2:])))
            and (not nonfoot_contact)
            and self.mode_active
            and (self.progress > 0.98)
        )
        self.ready_time = (self.ready_time + dt) if supported else 0.0
        self.ever_ready = (self.ever_ready or (self.ready_time >= self.ready_hold_s)) and self.mode_active

        if self.clap_reference.size:
            quiet = heading_velocity is not None and (
                np.linalg.norm(heading_velocity[:2]) < 0.12 and abs(heading_velocity[2]) < 0.25
            )
            self.clap_stable = self.clap_stable + dt if supported and quiet else 0.0
            if not self.ever_ready or base_z <= 0.37 or projected_gravity_b[0] >= -0.85:
                self.set_clap(False)
            if self.clap_burst_active and (nonfoot_contact or np.any(foot_contacts[2:])):
                self.set_clap(False)
            if self.clap_burst_active:
                self._step_clap_burst(dt, front_touch, front_gap)
            elif self.clap_requested and self.clap_stable >= self.ready_hold_s:
                self.clap_enabled = True
            blend_s = min(self.clap_blend_s, CLAP_BURST_BLEND_S) if self.clap_burst_active else self.clap_blend_s
            change = dt / blend_s
            self.clap_alpha = min(1.0, self.clap_alpha + change) if self.clap_enabled else max(0.0, self.clap_alpha - change)

        if self.is_walk:
            armed = self.ever_ready and self.mode_active
            walk_allowed = armed and not self.pending_sit and self.clap_alpha == 0.0
            self.walking_time = (self.walking_time + dt) if walk_allowed else 0.0
            ramp = min(1.0, self.walking_time / max(self.velocity_ramp_s, 1e-3))
            desired = (self.desired_velocity * ramp) if walk_allowed else np.zeros(3, dtype=np.float32)
            max_step = self.velocity_slew_rate * dt
            if armed:
                self.velocity = self.velocity + np.clip(desired - self.velocity, -max_step, max_step)
            else:
                self.velocity[:] = 0.0
            if self.is_moving():
                self.phase = (self.phase + dt * self.gait_frequency) % 1.0
            else:
                self.phase = 0.0
        return upright


class Go2ObservationBuilder:
    """Exact 174-dim (3x58 stand) or 189-dim (3x63 walk) term-major chronological obs builder."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.obs_dim = int(cfg['policy']['obs_dim'])
        self.history_length = int(cfg['policy']['history_length'])
        self.is_walk = bool(cfg['policy'].get('is_walk', False) or cfg['stand'].get('is_walk', False))
        self.terms = SINGLE_FRAME_TERMS_WALK if self.is_walk else SINGLE_FRAME_TERMS_STAND
        self.defaults = np.asarray(cfg['robot']['default_joint_angles'], dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self._history: dict[str, deque[np.ndarray]] = {
            name: deque(maxlen=self.history_length) for name, _ in self.terms
        }

    def build(
        self,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        base_quat_wxyz: np.ndarray,
        base_ang_vel_b: np.ndarray,
        last_action: np.ndarray,
        stand_cmd: np.ndarray,
        ref_joints: np.ndarray,
        gait_clock: np.ndarray | None = None,
    ) -> np.ndarray:
        gravity = (quat_wxyz_to_rotmat(base_quat_wxyz).T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        q = np.asarray(joint_pos, dtype=np.float32)
        qd = np.asarray(joint_vel, dtype=np.float32)

        frame = {
            'joint_pos': q - self.defaults,
            'joint_vel': qd * np.float32(0.05),
            'base_ang_vel': np.asarray(base_ang_vel_b, dtype=np.float32) * np.float32(0.25),
            'projected_gravity': gravity,
            'actions': np.asarray(last_action, dtype=np.float32).copy(),
            'commands': np.asarray(stand_cmd, dtype=np.float32).copy(),
            'reference_error': np.asarray(ref_joints, dtype=np.float32) - q,
        }
        if self.is_walk:
            frame['gait_clock'] = (
                np.zeros(2, dtype=np.float32)
                if gait_clock is None
                else np.asarray(gait_clock, dtype=np.float32).copy()
            )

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
                parts.append(np.concatenate(list(buf), axis=0))

        obs = np.concatenate(parts, axis=0).astype(np.float32)
        if obs.shape != (self.obs_dim,) or not np.isfinite(obs).all():
            raise ValueError(f'Invalid Go2 observation: shape={obs.shape}')
        return obs


class Go2ActionAdapter:
    """12-DOF reference-pose residual position controller + 200 Hz PD torque + delay pipeline."""

    def __init__(self, cfg: dict, soft_lo: np.ndarray, soft_hi: np.ndarray):
        robot = cfg['robot']
        self.scale = np.asarray(robot['action_scale_vec'], dtype=np.float32)
        self.kp = np.asarray(robot['joint_kp'], dtype=np.float32)
        self.kd = np.asarray(robot['joint_kd'], dtype=np.float32)
        self.limit = np.asarray(robot['torque_limit'], dtype=np.float32)
        self.soft_lo = np.asarray(soft_lo, dtype=np.float32)
        self.soft_hi = np.asarray(soft_hi, dtype=np.float32)

    def target_positions(self, action: np.ndarray, ref_joints: np.ndarray, front_residual_scale: float = 1.0) -> np.ndarray:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if act.shape != (12,) or not np.isfinite(act).all():
            raise ValueError(f'Invalid Go2 action: {act}')
        residual = act * self.scale
        residual[:6] *= front_residual_scale
        desired = np.asarray(ref_joints, dtype=np.float32) + residual
        return np.clip(desired, self.soft_lo, self.soft_hi).astype(np.float32)

    def pd_torque(self, q_target: np.ndarray, q: np.ndarray, qd: np.ndarray, *,
                  stiffness_scale: float = 1.0) -> np.ndarray:
        tau = stiffness_scale * self.kp * (q_target - q) - math.sqrt(stiffness_scale) * self.kd * qd
        return np.clip(tau, -self.limit, self.limit).astype(np.float32)


class Go2MujocoEnv:
    """Standalone MuJoCo environment for Unitree Go2 matching mjlab training physics."""

    def __init__(self, cfg: dict, viewer_enabled: bool = False, key_callback=None):
        import mujoco

        self.mujoco = mujoco
        self.cfg = cfg
        xml_path = Path(cfg['model']['scene_xml'])
        xml_path = xml_path if xml_path.is_absolute() else REPO / xml_path
        spec = mujoco.MjSpec.from_file(str(xml_path))

        # Match mjlab Go2BipedalStandEnvCfg solver settings exactly.
        spec.option.timestep = float(cfg['control']['sim_timestep'])
        spec.option.iterations = 25
        spec.option.ls_iterations = 8
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 1.0

        # Clear XML default passive joint drag so IdealPdActuator gains match exactly.
        go2_def = spec.find_default('go2')
        if go2_def is not None:
            go2_def.joint.damping = [0.0, 0.0, 0.0]
            go2_def.joint.frictionloss = 0.0
            go2_def.joint.armature = 0.01

        hip_eff = float(cfg['robot']['hip_effort'])
        knee_eff = float(cfg['robot']['knee_effort'])
        for jnt in spec.joints:
            if not jnt.name:
                continue
            jnt.damping = [0.0, 0.0, 0.0]
            jnt.frictionloss = 0.0
            jnt.armature = 0.01
            limit = knee_eff if jnt.name.endswith('_calf_joint') else hip_eff
            jnt.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
            jnt.actfrcrange = [-limit, limit]

        for act in spec.actuators:
            limit = knee_eff if act.name.endswith('_calf') else hip_eff
            act.ctrllimited = True
            act.ctrlrange = [-limit, limit]

        ground_friction = float(cfg['model'].get('ground_friction', 1.0))
        foot_set = set(FOOT_GEOMS)
        for geom in spec.geoms:
            if geom.name == 'floor':
                geom.contype, geom.conaffinity, geom.condim = 1, 1, 3
                geom.friction = [ground_friction, 0.005, 0.0001]
                continue
            is_visual = geom.group == 2 and geom.contype == 0 and geom.conaffinity == 0
            if is_visual:
                continue
            if geom.name in foot_set:
                geom.contype, geom.conaffinity, geom.condim = 1, 1, 3
                geom.priority = 1
                geom.friction = [ground_friction, 0.02, 0.01]
                geom.margin = 0.0
            else:
                geom.contype, geom.conaffinity, geom.condim = 1, 1, 3
                geom.friction = [0.6, 0.005, 0.0001]
                geom.margin = 0.0

        # Optional payload mass perturbation (+ / - kg) with proportional base inertia scaling.
        add_mass = float(cfg['model'].get('add_base_mass_kg', 0.0))
        base_body = spec.body('base')
        if base_body is not None and abs(add_mass) > 1e-6:
            old_m = float(base_body.mass)
            new_m = max(2.0, old_m + add_mass)
            ratio = new_m / max(old_m, 1e-6)
            base_body.mass = new_m
            base_body.inertia = [float(v) * ratio for v in base_body.inertia]

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.decimation = int(cfg['control']['decimation'])
        self.control_dt = float(self.model.opt.timestep) * self.decimation

        j_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        self.actuator_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ACTUATORS]
        self.foot_geom_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FOOT_GEOMS]
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        if min(j_ids + self.actuator_ids + self.foot_geom_ids + [self.floor_geom_id]) < 0:
            raise ValueError('Go2 XML is missing required joints, actuators, feet, or floor')

        self.qpos_addr = np.asarray([self.model.jnt_qposadr[i] for i in j_ids])
        self.qvel_addr = np.asarray([self.model.jnt_dofadr[i] for i in j_ids])
        self.base_body_id = self.model.body('base').id
        self.foot_geom_id_set = set(self.foot_geom_ids)

        # Compute soft joint position limits identically to mjlab.
        soft_factor = float(cfg['robot'].get('soft_joint_pos_limit_factor', 0.92))
        j_range = np.asarray([self.model.jnt_range[i] for i in j_ids], dtype=np.float32)
        mid = 0.5 * (j_range[:, 0] + j_range[:, 1])
        half = 0.5 * (j_range[:, 1] - j_range[:, 0]) * soft_factor
        self.soft_lo = mid - half
        self.soft_hi = mid + half

        # 3-step contact force history (matching mjlab ContactSensor history_length=3).
        self._foot_force_hist: deque[np.ndarray] = deque(maxlen=3)
        self._nonfoot_force_hist: deque[float] = deque(maxlen=3)

        self.viewer, self._viewer_threads = None, []
        self.reset()
        if viewer_enabled:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(
                self.model, self.data, key_callback=key_callback, show_left_ui=False, show_right_ui=False
            )
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self.viewer.cam.trackbodyid = self.base_body_id
            self.viewer.cam.distance = 1.5
            self.viewer.cam.elevation = -15.0
            self.viewer.cam.azimuth = 135.0
            self._viewer_threads = [
                t for t in threading.enumerate()
                if getattr(getattr(t, '_target', None), '__module__', None) == 'mujoco.viewer'
            ]

    def reset(self) -> None:
        self.mujoco.mj_resetData(self.model, self.data)
        robot = self.cfg['robot']
        self.data.qpos[:3] = robot['reset_base_pos']
        self.data.qpos[3:7] = robot['reset_base_quat']
        self.data.qpos[self.qpos_addr] = robot['default_joint_angles']
        self.data.qvel[:] = 0.0
        self.mujoco.mj_forward(self.model, self.data)
        self._foot_force_hist.clear()
        self._nonfoot_force_hist.clear()
        self._record_contacts()

    def _record_contacts(self) -> None:
        foot_f = np.zeros(4, dtype=np.float32)
        nonfoot_f = 0.0
        wrench = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 != self.floor_geom_id and g2 != self.floor_geom_id:
                continue
            other = g2 if g1 == self.floor_geom_id else g1
            self.mujoco.mj_contactForce(self.model, self.data, ci, wrench)
            f_mag = float(np.linalg.norm(wrench[:3]))
            if other in self.foot_geom_id_set:
                idx = self.foot_geom_ids.index(other)
                foot_f[idx] += f_mag
            else:
                nonfoot_f = max(nonfoot_f, f_mag)
        self._foot_force_hist.append(foot_f)
        self._nonfoot_force_hist.append(nonfoot_f)

    def foot_contacts(self, threshold: float = 5.0) -> np.ndarray:
        if not self._foot_force_hist:
            return np.zeros(4, dtype=bool)
        peak = np.max(np.stack(list(self._foot_force_hist), axis=0), axis=0)
        return peak > threshold

    def nonfoot_contact(self, threshold: float = 5.0) -> bool:
        return bool(self._nonfoot_force_hist and max(self._nonfoot_force_hist) > threshold)

    def front_pair_contact(self) -> bool:
        front = set(self.foot_geom_ids[2:])
        return any(set(contact.geom) == front and contact.dist <= 0.0 for contact in self.data.contact[:self.data.ncon])

    def feet_pos_z(self) -> np.ndarray:
        return np.asarray([float(self.data.geom_xpos[gid, 2]) for gid in self.foot_geom_ids], dtype=np.float32)

    def joint_pos(self) -> np.ndarray:
        return self.data.qpos[self.qpos_addr].astype(np.float32).copy()

    def joint_vel(self) -> np.ndarray:
        return self.data.qvel[self.qvel_addr].astype(np.float32).copy()

    def base_pos(self) -> np.ndarray:
        return self.data.qpos[:3].astype(np.float32).copy()

    def base_quat(self) -> np.ndarray:
        return self.data.qpos[3:7].astype(np.float32).copy()

    def base_ang_vel_b(self) -> np.ndarray:
        # For a MuJoCo freejoint, qvel[3:6] is angular velocity in body frame.
        return self.data.qvel[3:6].astype(np.float32).copy()

    def heading_velocity(self) -> np.ndarray:
        """Nonsingular horizontal (v_forward, v_lateral, omega_world_z) matching mj_lab.robots.go2.mdp."""
        rot = quat_wxyz_to_rotmat(self.base_quat())
        y = rot[:2, 1].astype(np.float32)
        y = y / max(float(np.linalg.norm(y)), 0.1)
        x = np.array([y[1], -y[0]], dtype=np.float32)
        vel_w = self.data.qvel[:3].astype(np.float32)
        ang_w = (rot @ self.base_ang_vel_b()).astype(np.float32)
        return np.array([float(np.dot(vel_w[:2], x)), float(np.dot(vel_w[:2], y)), float(ang_w[2])], dtype=np.float32)

    def apply_push(self, dv_x: float, dv_y: float) -> None:
        self.data.qvel[0] += float(dv_x)
        self.data.qvel[1] += float(dv_y)

    def step_with_torque_callback(self, callback) -> None:
        for _ in range(self.decimation):
            torque = callback(self.joint_pos(), self.joint_vel())
            if not np.isfinite(torque).all():
                raise ValueError('Non-finite Go2 torque')
            self.data.ctrl[self.actuator_ids] = torque
            self.mujoco.mj_step(self.model, self.data)
            self._record_contacts()
        if self.viewer is not None:
            self.viewer.sync()

    def is_running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
            for thread in self._viewer_threads:
                thread.join(timeout=5.0)
            self.viewer = None


def run_go2_runtime(args, record_fn):
    """Run Unitree Go2 MuJoCo + ONNX Runtime + ROS2 Jazzy control loop (stand or walk)."""
    import onnxruntime as ort
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from std_msgs.msg import Bool, Float32MultiArray, String

    config_path = args._config.resolve()
    cfg = json.loads(config_path.read_text())
    cfg['policy']['path'] = str(config_path.parent / cfg['policy']['path'])
    if args.base_mass_add is not None:
        cfg['model']['add_base_mass_kg'] = float(args.base_mass_add)
    if args.delay_ms is not None:
        sub_dt_ms = float(cfg['control']['sim_timestep']) * 1000.0
        cfg['control']['actuator_delay_substeps'] = max(0, int(round(float(args.delay_ms) / sub_dt_ms)))

    delay_substeps = int(cfg['control'].get('actuator_delay_substeps', 0))
    delay_ms = delay_substeps * float(cfg['control']['sim_timestep']) * 1000.0
    startup_hold = bool(cfg['stand'].get('is_walk', False) and not args.no_startup_hold)

    result = dict(
        execution_domain='VALIDATION_SIM',
        evidence_status='BLOCKED',
        robot='go2',
        checkpoint=cfg['policy_interface']['checkpoint'],
        checkpoint_sha256=cfg['policy_interface']['checkpoint_sha256'],
        onnx_sha256=cfg['policy_interface']['onnx_sha256'],
        obs_dim=cfg['policy']['obs_dim'],
        history_length=cfg['policy']['history_length'],
        policy_steps=0,
        headless=args.headless,
        add_base_mass_kg=float(cfg['model'].get('add_base_mass_kg', 0.0)),
        actuator_delay_ms=delay_ms,
        stand_at_s=args.stand_at,
        startup_hold=startup_hold,
        joystick=args.joystick,
    )
    if args.clap_at is not None:
        result.update(clap_request_at_s=args.clap_at, clap_request_duration_s=args.clap_hold)

    class Go2Sim2SimNode(Node):
        def __init__(self):
            super().__init__('sim2sim_go2')
            self.cfg = cfg
            self.joystick = Go2Joystick() if args.joystick else None
            self.auto_stand = not args.joystick and bool(args.auto_climb or args.headless or args.stand_at is not None)
            self.stand_at = float(
                cfg['stand'].get('default_stand_at', 1.5) if args.stand_at is None else args.stand_at
            )
            self._viewer_keys: deque[str] = deque(maxlen=64)
            self.env = Go2MujocoEnv(
                cfg, viewer_enabled=not args.headless, key_callback=self._on_viewer_key
            )
            self.stand_sched = Go2StandSchedule(cfg)
            self.obs_builder = Go2ObservationBuilder(cfg)
            self.action_adapter = Go2ActionAdapter(cfg, self.env.soft_lo, self.env.soft_hi)

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            self.policy = ort.InferenceSession(
                cfg['policy']['path'], sess_options=opts, providers=['CPUExecutionProvider']
            )
            self.state = 'rl'
            self.delay_substeps = delay_substeps
            self._target_delay_q: deque[np.ndarray] = deque(maxlen=self.delay_substeps + 1)
            self.last_action = np.zeros(12, dtype=np.float32)
            self.steps = 0
            self.max_dz = 0.0
            self.ever_ready_any = False
            self.upright_steps = 0
            self.both_rear_steps = 0
            self.fell = False
            self._push_rng = np.random.default_rng(42)

            self._reset_episode(auto_stand=self.auto_stand)

            if self.joystick is not None:
                from sensor_msgs.msg import Joy

                self.create_subscription(Joy, JOY_TOPIC, self._cmd_joy_cb, 1)
                self.get_logger().info('Handset input active. Up stands, Down sits, Left claps three times.')
            else:
                self.create_subscription(String, '/go2/command/manager/cmd_key', self._cmd_key_cb, 10)
                self.create_subscription(Twist, '/go2/command/manager/cmd_twist', self._cmd_twist_cb, 10)
                if self.stand_sched.clap_reference.size:
                    self.create_subscription(Bool, '/go2/command/manager/clap', lambda msg: self._clap_request(msg.data), 10)
            self.obs_pub = self.create_publisher(Float32MultiArray, '/sim2sim/debug/obs', 10)
            self.action_pub = self.create_publisher(Float32MultiArray, '/sim2sim/debug/action', 10)
            self.timer = self.create_timer(self.env.control_dt, self._step)
            mode_str = 'walk+sit/stand' if self.stand_sched.is_walk else 'stand/sit'
            self.get_logger().info(
                f"Go2 bipedal ({mode_str}) ready ({cfg['policy']['obs_dim']}-dim, hist={cfg['policy']['history_length']}, "
                f"mass={float(self.env.model.body_mass.sum()):.2f}kg, delay={delay_ms:.0f}ms)"
            )

        def _cmd_twist_cb(self, message) -> None:
            if self.stand_sched.is_walk:
                self.stand_sched.set_velocity_target(
                    float(message.linear.x), float(message.linear.y), float(message.angular.z)
                )

        def _reset_joystick(self) -> None:
            self._last_joy = None
            if self.joystick is not None:
                self.joystick.reset()
                self.stand_sched.set_velocity_target(0.0, 0.0, 0.0)
                self.stand_sched.set_clap(False)

        def _cmd_joy_cb(self, message) -> None:
            try:
                frame = RemoteFrame.from_joy(message.axes, message.buttons)
            except ValueError:
                self._reset_joystick()
                return
            self._last_joy = time.monotonic()
            command = self.joystick.update(frame)
            if self.stand_sched.is_walk:
                self.stand_sched.set_velocity_target(command.vx, 0.0, command.wz)
            if command.posture is not None:
                self._cmd_key_cb(String(data=command.posture))
            if command.clap is True and self.state == 'rl':
                if self.stand_sched.start_clap_burst():
                    self.get_logger().info('Handset clap sequence requested.')
            elif command.clap is False:
                self._clap_request(False)

        def _reset_episode(self, auto_stand: bool) -> None:
            self.env.reset()
            self.stand_sched.reset(stand_at=self.stand_at if auto_stand else None)
            self._reset_joystick()
            self.obs_builder.reset()
            self.last_action[:] = 0.0
            self.state = 'rl'
            self._startup_blend_done = not startup_hold
            self.clap_accepted = False
            self.clap_start_time = None
            self.clap_contiguous = 0.0
            self.clap_longest = 0.0
            self.clap_min_gap = None
            self.clap_released = False
            self._target_delay_q.clear()
            q0 = self.env.joint_pos()
            for _ in range(self.delay_substeps + 1):
                self._target_delay_q.append(q0.copy())

        def _clap_request(self, enabled: bool) -> None:
            self.stand_sched.set_clap(enabled)

        def _on_viewer_key(self, keycode: int) -> None:
            mapped = {
                265: 'w',      # GLFW_KEY_UP
                264: 's',      # GLFW_KEY_DOWN
                263: 'a',      # GLFW_KEY_LEFT
                262: 'd',      # GLFW_KEY_RIGHT
                32: 'h',       # Space -> toggle stand/quad
                ord('H'): 'h',
                ord('1'): 'h',
                ord('X'): 'x',
                ord('R'): 'r',
                ord('2'): 'r',
                ord('0'): '0',
                ord('6'): '6',
                ord('P'): 'p',
                ord('C'): 'c',
            }.get(int(keycode))
            if mapped is not None:
                self._viewer_keys.append(mapped)

        def _cmd_key_cb(self, message) -> None:
            cmd = str(message.data).strip().lower()
            if cmd in ('reset', 'pose_stand'):
                self._reset_episode(auto_stand=self.auto_stand)
            elif cmd in ('stand', 'biped'):
                self.state = 'rl'
                self.stand_sched.set_stand(True)
            elif cmd in ('quad', 'sit', 'down'):
                self.state = 'rl'
                self.stand_sched.set_stand(False)
            elif cmd == 'toggle':
                self.state = 'rl'
                self.stand_sched.toggle_stand()
            elif cmd in ('rl', 'balance'):
                self.state = 'rl'
            elif cmd in ('idle', 'damp'):
                self.state = 'damp'
                self._clap_request(False)
            elif cmd == 'push':
                dv = self._push_rng.uniform(-0.22, 0.22, size=2)
                self.env.apply_push(float(dv[0]), float(dv[1]))
                self.get_logger().info(f'Applied torso push dv=({dv[0]:+.2f}, {dv[1]:+.2f}) m/s')
                return
            self.get_logger().info(
                f'state={self.state} stand_requested={self.stand_sched.requested_mode} '
                f'progress={self.stand_sched.progress:.2f}'
            )

        def _step(self) -> None:
            if not self.env.is_running():
                rclpy.try_shutdown()
                return
            if self._last_joy is not None and time.monotonic() - self._last_joy > INPUT_TIMEOUT_S:
                self._reset_joystick()

            quat = self.env.base_quat()
            ref_joints = self.stand_sched.reference_joints()
            cmd_vec = self.stand_sched.command()
            jp0 = self.env.joint_pos()
            jv0 = self.env.joint_vel()
            ang_vel_b = self.env.base_ang_vel_b()
            obs = self.obs_builder.build(
                jp0, jv0, quat, ang_vel_b, self.last_action, cmd_vec, ref_joints,
                gait_clock=self.stand_sched.gait_clock() if self.stand_sched.is_walk else None,
            )

            action = np.zeros(12, dtype=np.float32)
            if self.state == 'rl':
                policy_weight = 1.0
                if not self._startup_blend_done:
                    # Progress stays at zero until the first stand request takes effect.
                    rise_elapsed = self.stand_sched.progress * self.stand_sched.rise_time
                    policy_weight = min(1.0, rise_elapsed / STARTUP_POLICY_BLEND_S)
                    self._startup_blend_done = policy_weight >= 1.0
                if policy_weight > 0.0:
                    action = self.policy.run(['nn_output'], {'nn_input0': obs.reshape(1, -1)})[0].reshape(12)
                    action = np.clip(action, -1.0, 1.0) * policy_weight
                q_target = self.action_adapter.target_positions(action, ref_joints, self.stand_sched.front_residual_scale)
                stiffness_scale = 1.0 + (1.0 - policy_weight) * (STARTUP_HOLD_STIFFNESS_SCALE - 1.0)

                def _apply_delayed(q, qd):
                    self._target_delay_q.append(q_target.copy())
                    return self.action_adapter.pd_torque(self._target_delay_q[0], q, qd, stiffness_scale=stiffness_scale)

                self.env.step_with_torque_callback(_apply_delayed)
            else:
                def _damp(q, qd):
                    return np.clip(-self.action_adapter.kd * qd, -self.action_adapter.limit, self.action_adapter.limit)

                self.env.step_with_torque_callback(_damp)

            pos = self.env.base_pos()
            post_quat = self.env.base_quat()
            gravity_b = (quat_wxyz_to_rotmat(post_quat).T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
            foot_c = self.env.foot_contacts(threshold=5.0)
            nonfoot_c = self.env.nonfoot_contact(threshold=self.stand_sched.nonfoot_threshold)
            clap_active = self.stand_sched.clap_enabled and self.stand_sched.clap_alpha > 0.95
            gap, front_touch = 0.0, False
            if self.stand_sched.clap_burst_active or self.clap_accepted or clap_active:
                feet = self.env.data.geom_xpos[self.env.foot_geom_ids[2:]]
                gap = float(np.linalg.norm(feet[0] - feet[1]) - 2.0 * self.stand_sched.foot_radius)
                front_touch = self.env.front_pair_contact()
            burst_was_active = self.stand_sched.clap_burst_active
            upright = self.stand_sched.update(
                self.env.control_dt,
                float(pos[2]),
                gravity_b,
                self.env.feet_pos_z(),
                foot_c,
                nonfoot_c,
                self.env.heading_velocity() if self.stand_sched.clap_reference.size else None,
                front_touch=front_touch, front_gap=gap,
            )
            if burst_was_active and not self.stand_sched.clap_burst_active:
                duration = self.stand_sched.clap_burst_duration_s
                if duration is not None:
                    self.clap_released = True
                    self.get_logger().info(f'Handset clap sequence completed in {duration:.2f} s.')
            if self.stand_sched.clap_enabled and not self.clap_accepted:
                self.clap_accepted = True
                self.clap_start_time = (self.steps + 1) * self.env.control_dt
            if self.clap_accepted:
                if clap_active:
                    self.clap_min_gap = gap if self.clap_min_gap is None else min(self.clap_min_gap, gap)
                touch = clap_active and front_touch
                self.clap_contiguous = self.clap_contiguous + self.env.control_dt if touch else 0.0
                self.clap_longest = max(self.clap_longest, self.clap_contiguous)
                if self.clap_longest >= 0.30 and upright and self.stand_sched.clap_alpha == 0.0 and gap > 0.04:
                    front_q = self.env.joint_pos()[:6]
                    if np.max(np.abs(front_q - self.stand_sched.table[-1, :6])) < 0.30:
                        self.clap_released = True
            self.max_dz = max(self.max_dz, float(pos[2]))
            if upright:
                self.upright_steps += 1
            if upright and bool(np.all(foot_c[:2])) and (not bool(np.any(foot_c[2:]))) and (not nonfoot_c):
                self.both_rear_steps += 1
            if self.stand_sched.ever_ready:
                self.ever_ready_any = True
            if float(pos[2]) < 0.18 or float(gravity_b[2]) > 0.35 or abs(float(gravity_b[1])) > 0.80:
                self.fell = True

            if self.env.viewer is not None:
                gb_x = max(-1.0, min(1.0, float(gravity_b[0])))
                pitch_deg = math.degrees(math.asin(gb_x))
                mode_lbl = 'DECEL->QUAD' if self.stand_sched.pending_sit else ('STAND' if self.stand_sched.mode_active else 'QUAD')
                if self.stand_sched.clap_burst_active:
                    mode_lbl = f'CLAP {len(self.stand_sched.clap_burst_contact_times_s)}/{CLAP_BURST_COUNT}'
                elif self.stand_sched.clap_alpha > 0.0:
                    mode_lbl = 'CLAP' if self.stand_sched.clap_enabled else 'RELEASING'
                elif self.stand_sched.clap_requested:
                    mode_lbl = 'CLAP WAIT'
                elif not self._startup_blend_done and not self.stand_sched.mode_active:
                    mode_lbl = 'QUAD HOLD'
                if self.stand_sched.is_walk:
                    hv = self.env.heading_velocity()
                    self.env.viewer.set_texts((
                        None,
                        None,
                        'Go2 Walk | state / mode\nProgress / Ready\nCMD vx / wz\nACT vx / wz\nBase z / Pitch\nPayload / Delay',
                        f'{self.state} / {mode_lbl}\n'
                        f'{self.stand_sched.progress:.2f} / {int(self.stand_sched.ever_ready)}\n'
                        f'{self.stand_sched.velocity[0]:+.2f} / {self.stand_sched.velocity[2]:+.2f}\n'
                        f'{hv[0]:+.2f} / {hv[2]:+.2f}\n'
                        f'{pos[2]:.3f}m / {pitch_deg:+.1f}deg\n'
                        f'{float(cfg["model"].get("add_base_mass_kg", 0.0)):+.1f} kg / {delay_ms:.0f} ms',
                    ))
                else:
                    self.env.viewer.set_texts((
                        None,
                        None,
                        'Go2 Bipedal | state / mode\nProgress / Ready\nBase z / ref (m)\nPitch (deg)\nFeet [RL RR FL FR]\nPayload / Delay',
                        f'{self.state} / {mode_lbl}\n'
                        f'{self.stand_sched.progress:.2f} / {int(self.stand_sched.ever_ready)}\n'
                        f'{pos[2]:.3f} / {self.stand_sched.reference_height():.3f}\n'
                        f'{pitch_deg:+.1f}\n'
                        f'{int(foot_c[0])} {int(foot_c[1])} {int(foot_c[2])} {int(foot_c[3])}\n'
                        f'{float(cfg["model"].get("add_base_mass_kg", 0.0)):+.1f} kg / {delay_ms:.0f} ms',
                    ))

            self.last_action = action.copy()
            self.steps += 1
            self.obs_pub.publish(Float32MultiArray(data=obs.astype(float).tolist()))
            self.action_pub.publish(Float32MultiArray(data=action.astype(float).tolist()))

        def run_interactive(self) -> None:
            has_tty = sys.stdin.isatty()
            saved = termios.tcgetattr(sys.stdin) if has_tty else None
            held = _SafeHeldKeys(deadman_s=0.65)
            x11_keys = None
            if has_tty and self.stand_sched.is_walk and self.joystick is None:
                try:
                    x11_keys = X11KeyState(MOTION_KEYS)
                except OSError:
                    x11_keys = None
            motion_ranges = (
                list(self.stand_sched.vx_range),
                list(self.stand_sched.vy_range),
                list(self.stand_sched.yaw_range),
            )
            if self.stand_sched.is_walk:
                print(
                    '[VALIDATION_SIM] Go2 Bipedal Walk Keys:\n'
                    '  Space / h / 1 = Toggle Stand/Quad | w/s or Up/Down = Fwd/Back | a/d or Left/Right = Turn\n'
                    '  x = Stop vel | p = Push test | r / 2 = Reset | 0 = RL | 6 = Damp | Ctrl-C = Quit',
                    flush=True,
                )
                if self.stand_sched.clap_reference.size and self.joystick is None:
                    print('  c = Toggle front-foot touch while standing still', flush=True)
            else:
                print(
                    '[VALIDATION_SIM] Go2 Bipedal Stand Keys:\n'
                    '  Space / h / s / 1 = Toggle Stand/Quad | p = Push test | r / 2 = Reset | 0 = RL | 6 = Damp | Ctrl-C = Quit',
                    flush=True,
                )

            def _read_terminal_keys() -> list[str]:
                keys: list[str] = []
                while select.select([sys.stdin], [], [], 0.0)[0]:
                    ch = sys.stdin.read(1)
                    if ch == '\x03':
                        raise KeyboardInterrupt
                    if ch == '\x1b':
                        if select.select([sys.stdin], [], [], 0.005)[0]:
                            ch2 = sys.stdin.read(1)
                            if ch2 == '[' and select.select([sys.stdin], [], [], 0.005)[0]:
                                ch3 = sys.stdin.read(1)
                                arrow = {'A': 'w', 'B': 's', 'D': 'a', 'C': 'd'}.get(ch3)
                                if arrow is not None:
                                    keys.append(arrow)
                        continue
                    if ch == ' ':
                        keys.append('h')
                    else:
                        keys.append({'ㅈ': 'w', 'ㄴ': 's', 'ㅁ': 'a', 'ㅇ': 'd', 'ㅗ': 'h', 'ㄱ': 'r', 'ㅔ': 'p', 'ㅌ': 'x', 'ㅊ': 'c'}.get(ch, ch.lower()))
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
                        if self.stand_sched.is_walk and key in MOTION_KEYS:
                            held.press(key, now)
                        elif key in ('h', '1') or (not self.stand_sched.is_walk and key == 's'):
                            held.clear()
                            self._cmd_key_cb(String(data='toggle'))
                        elif key == 'x':
                            held.clear()
                            self.stand_sched.set_velocity_target(0.0, 0.0, 0.0)
                        elif key in ('r', '2'):
                            held.clear()
                            self._cmd_key_cb(String(data='reset'))
                        elif key == '0':
                            self._cmd_key_cb(String(data='rl'))
                        elif key == '6':
                            held.clear()
                            self._cmd_key_cb(String(data='damp'))
                        elif key == 'p':
                            self._cmd_key_cb(String(data='push'))
                        elif key == 'c' and self.stand_sched.clap_reference.size and self.joystick is None:
                            self._clap_request(not self.stand_sched.clap_requested)

                    if self.stand_sched.is_walk and self.joystick is None:
                        held.update(None if x11_keys is None else x11_keys.down(), now)
                        commanded = held.targets(motion_ranges)
                        target = [0.0 if v is None else v for v in commanded]
                        msg = Twist()
                        msg.linear.x, msg.linear.y, msg.angular.z = target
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
        node = Go2Sim2SimNode()
        if args.headless and args.joystick:
            while rclpy.ok() and node.steps < (args.steps or 1000):
                rclpy.spin_once(node, timeout_sec=0.1)
            result.update(evidence_status='PASS' if not node.fell else 'SUSPICIOUS',
                          detail='Finite Go2 handset-driven MuJoCo playback completed.')
        elif args.headless:
            if node.stand_sched.is_walk and args.command is not None:
                node.stand_sched.set_velocity_target(*args.command)
                result['fixed_command'] = list(args.command)
            dt = node.env.control_dt
            clap_start = round(args.clap_at / dt) if args.clap_at is not None else -1
            clap_end = clap_start + max(1, round(args.clap_hold / dt)) if clap_start >= 0 else -1
            for step in range(args.steps or (1000 if node.stand_sched.is_walk else 800)):
                if step == clap_start:
                    node._clap_request(True)
                elif step == clap_end:
                    node._clap_request(False)
                node._step()
            clap_pass = clap_start < 0 or (node.clap_accepted and node.clap_longest >= 0.30 and node.clap_released)
            result.update(
                evidence_status='PASS' if node.ever_ready_any and not node.fell and clap_pass else 'SUSPICIOUS',
                detail='Finite Go2 bipedal MuJoCo playback completed.',
            )
        else:
            node.run_interactive()
            result.update(
                evidence_status='PASS',
                detail='Go2 bipedal viewer closed cleanly.',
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
            result['final_state'] = node.state
            result['final_base_position_m'] = [round(float(v), 4) for v in node.env.base_pos()]
            result['max_dz_m'] = round(node.max_dz, 4)
            result['ever_ready'] = bool(node.ever_ready_any)
            result['fell'] = bool(node.fell)
            result['upright_fraction'] = round(node.upright_steps / max(node.steps, 1), 3)
            result['both_rear_fraction'] = round(node.both_rear_steps / max(node.steps, 1), 3)
            if node.stand_sched.clap_reference.size:
                result.update(clap_accepted=node.clap_accepted, clap_start_s=node.clap_start_time,
                              clap_longest_s=round(node.clap_longest, 4),
                              clap_released=node.clap_released, clap_min_surface_gap_m=node.clap_min_gap)
                if args.joystick:
                    duration = node.stand_sched.clap_burst_duration_s
                    result.update(
                        clap_burst_contact_times_s=[round(t, 3) for t in node.stand_sched.clap_burst_contact_times_s],
                        clap_burst_duration_s=None if duration is None else round(duration, 3),
                    )
            threads = list(node.env._viewer_threads)
            node.env.close()
            result['viewer_threads_stopped'] = all(not t.is_alive() for t in threads)
            node.destroy_node()
        record_fn(result, 'sim2sim')
        print('[VALIDATION_SIM] ' + json.dumps(result), flush=True)
