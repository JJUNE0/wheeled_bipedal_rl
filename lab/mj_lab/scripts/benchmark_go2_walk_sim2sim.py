"""Evaluate seed-42 Go2 walk v2 checkpoints with headless CPU MuJoCo.

Run with the cosim_ros2_jazzy Python. By default the script evaluates the v2
cohort and writes a JSON report, Markdown tables, and two vector PDF figures.
Repeat --policy 'Label=path/to/policy.onnx' to evaluate a custom set instead.
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'assets').is_dir() and (p / 'lab/mj_lab').is_dir())
sys.path.insert(0, str(REPO / "lab"))
from mj_lab.deployment_paths import require_sdk
SDK_ROOT = require_sdk()
SIM2SIM_PKG = SDK_ROOT / 'sim2sim/sim2sim_ros2_jazzy'
if str(SIM2SIM_PKG) not in sys.path:
    sys.path.insert(0, str(SIM2SIM_PKG))

from sim2sim_ros2_jazzy.adapter import quat_wxyz_to_rotmat
from sim2sim_ros2_jazzy.go2_adapter import (
    Go2ActionAdapter,
    Go2MujocoEnv,
    Go2ObservationBuilder,
    Go2StandSchedule,
    sha256,
)

CHECKPOINTS = SDK_ROOT / 'sim2sim/checkpoints/go2_walk'
SACPP_EXPORT = CHECKPOINTS / 'sacpp_v2_l4/sim2sim/sacpp_v2_final'
STAND_START_S = 0.6
MEASURE_START_S = 4.5
SIT_REQUEST_S = 13.0
EPISODE_S = 20.0
YAW_WINDOW_S = 8.0
PUSH_AT_S = 8.0
PUSH_DV_M_S = 0.35
PUSH_RECOVERY_S = 2.0
PUSH_HOLD_S = 0.5
PUSH_VX_TOL = 0.15
PUSH_VY_TOL = 0.15
PUSH_WZ_TOL = 0.30
FALL_HEIGHT_M = 0.18
FALL_GRAVITY_Y = 0.80
FALL_GRAVITY_Z = 0.35
SIT_LAND_PROGRESS = 0.05


@dataclass(frozen=True)
class Scenario:
    name: str
    vx: float
    wz: float = 0.0
    mass_kg: float = 0.0
    delay_ms: float = 0.0
    group: str = 'ID'
    push_xy: tuple[float, float] | None = None

    @property
    def still(self) -> bool:
        return self.vx == self.wz == 0.0

    @property
    def measure_yaw(self) -> bool:
        return self.vx != 0.0 and self.wz == 0.0 and self.push_xy is None


SCENARIOS = (
    Scenario('Nominal Fwd (+0.50)', 0.50),
    Scenario('Nominal Back (-0.35)', -0.35),
    Scenario('Nominal Turn (+0.60)', 0.20, 0.60),
    Scenario('+3kg / 20ms Fwd', 0.50, mass_kg=3.0, delay_ms=20.0),
    Scenario('+3kg / 20ms Turn', 0.25, -0.60, mass_kg=3.0, delay_ms=20.0),
    Scenario('-3kg / 30ms Fwd', 0.45, mass_kg=-3.0, delay_ms=30.0),
    Scenario('Still upright', 0.0, group='Still'),
    Scenario('+4kg Fwd', 0.50, mass_kg=4.0, group='OOD'),
    Scenario('40ms Fwd', 0.50, delay_ms=40.0, group='OOD'),
    Scenario('Push forward', 0.50, group='OOD', push_xy=(PUSH_DV_M_S, 0.0)),
    Scenario('Push backward', 0.50, group='OOD', push_xy=(-PUSH_DV_M_S, 0.0)),
    Scenario('Push left', 0.50, group='OOD', push_xy=(0.0, PUSH_DV_M_S)),
    Scenario('Push right', 0.50, group='OOD', push_xy=(0.0, -PUSH_DV_M_S)),
)


@dataclass(frozen=True)
class Policy:
    label: str
    path: Path
    algo: str | None = None
    frames: int | None = None
    wall_s: float | None = None
    wall_source: str | None = None
    alias: Path | None = None


def make_session(onnx_path: Path, obs_dim: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=['CPUExecutionProvider'])
    in_shape = session.get_inputs()[0].shape
    out_shape = session.get_outputs()[0].shape
    if in_shape[1:] != [obs_dim] or out_shape[1:] != [12]:
        raise ValueError(f'{onnx_path}: expected batched {obs_dim} observations and 12 actions, got {in_shape} -> {out_shape}')
    return session


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def run_scenario(base_cfg: dict, session: ort.InferenceSession, scenario: Scenario) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg['model']['add_base_mass_kg'] = scenario.mass_kg
    sub_dt = float(cfg['control']['sim_timestep'])
    delay_steps = int(round(scenario.delay_ms / (1000.0 * sub_dt)))
    cfg['control']['actuator_delay_substeps'] = delay_steps
    env = Go2MujocoEnv(cfg, viewer_enabled=False)

    try:
        schedule = Go2StandSchedule(cfg)
        schedule.reset(stand_at=STAND_START_S)
        obs_builder = Go2ObservationBuilder(cfg)
        act_adapter = Go2ActionAdapter(cfg, env.soft_lo, env.soft_hi)
        in_name = session.get_inputs()[0].name
        out_name = session.get_outputs()[0].name
        default_q = np.asarray(cfg['robot']['default_joint_angles'], dtype=np.float32)
        delay = deque([default_q] * (delay_steps + 1), maxlen=delay_steps + 1)
        last_action = np.zeros(12, dtype=np.float32)
        dt = env.control_dt
        total_steps = round(EPISODE_S / dt)
        still_window_steps = round((SIT_REQUEST_S - MEASURE_START_S) / dt)
        yaw_samples = round(YAW_WINDOW_S / dt) + 1
        recovery_samples = round(PUSH_HOLD_S / dt)
        gravity_world = np.array([0.0, 0.0, -1.0], dtype=np.float32)

        fell = ever_ready = sit_issued = sit_land = False
        measured_steps = double_steps = single_steps = nonfoot_steps = 0
        torque_square_sum = torque_count = 0
        positive_work = distance = 0.0
        action_changes = []
        velocity_errors = []
        lift_heights = []
        yaw = []
        push_applied = push_recovered = False
        recovery_window = deque(maxlen=recovery_samples)
        recovery_time_s = None

        for step in range(total_steps):
            t = round(step * dt, 8)
            if schedule.ever_ready and not sit_issued:
                if t < SIT_REQUEST_S:
                    schedule.set_velocity_target(scenario.vx, 0.0, scenario.wz)
                else:
                    schedule.set_stand(False)
                    sit_issued = True

            quat = env.base_quat()
            rotation = quat_wxyz_to_rotmat(quat)
            heading_rad = math.atan2(-rotation[0, 1], rotation[1, 1])
            if scenario.push_xy is not None and abs(t - PUSH_AT_S) < dt / 2 and schedule.is_moving():
                forward, left = scenario.push_xy
                c, s = math.cos(heading_rad), math.sin(heading_rad)
                env.apply_push(c * forward - s * left, s * forward + c * left)
                push_applied = True

            reference = schedule.reference_joints()
            obs = obs_builder.build(
                env.joint_pos(), env.joint_vel(), quat, env.base_ang_vel_b(), last_action,
                schedule.command(), reference, gait_clock=schedule.gait_clock(),
            )
            action = session.run([out_name], {in_name: obs.reshape(1, -1)})[0].reshape(12)
            if not np.isfinite(action).all():
                raise ValueError(f'{scenario.name}: non-finite policy output at {t:.2f} s')
            action = np.clip(action, -1.0, 1.0).astype(np.float32)
            if step:
                action_changes.append(float(np.linalg.norm(action - last_action)))
            target = act_adapter.target_positions(action, reference)
            measure = MEASURE_START_S <= t < SIT_REQUEST_S and schedule.ever_ready and schedule.mode_active
            moving = measure and schedule.is_moving()
            command_velocity = schedule.velocity

            def apply_torque(q, qd):
                nonlocal torque_square_sum, torque_count, positive_work, distance
                delay.append(target)
                torque = act_adapter.pd_torque(delay[0], q, qd)
                torque_square_sum += float(torque @ torque)
                torque_count += torque.size
                if moving:
                    positive_work += float(np.maximum(torque * qd, 0.0).sum()) * sub_dt
                    distance += math.hypot(*env.data.qvel[:2]) * sub_dt
                return torque

            env.step_with_torque_callback(apply_torque)
            base_z = float(env.base_pos()[2])
            post_rotation = quat_wxyz_to_rotmat(env.base_quat())
            gravity = post_rotation.T @ gravity_world
            contacts = env.foot_contacts(threshold=5.0)
            nonfoot = env.nonfoot_contact(threshold=schedule.nonfoot_threshold)
            nonfoot_steps += int(nonfoot)
            feet_z = env.feet_pos_z()
            upright = schedule.update(dt, base_z, gravity, feet_z, contacts, nonfoot)
            ever_ready |= schedule.ever_ready
            rear_contacts = int(contacts[:2].sum())
            front_contact = bool(contacts[2:].any())
            if measure:
                measured_steps += 1
                heading_velocity = env.heading_velocity()
                errors = np.abs(heading_velocity - command_velocity)
                velocity_errors.append(errors[[0, 2]])
                if scenario.still:
                    double_steps += int(upright and rear_contacts == 2 and not nonfoot)
                if moving:
                    single_steps += int(rear_contacts == 1 and not front_contact and not nonfoot)
                    lift_heights.append(np.maximum(feet_z[:2] - schedule.foot_radius, 0.0))
                    if scenario.measure_yaw and t <= MEASURE_START_S + YAW_WINDOW_S:
                        yaw.append(heading_rad)

            post_t = round(t + dt, 8)
            if push_applied and PUSH_AT_S < post_t <= PUSH_AT_S + PUSH_RECOVERY_S and not push_recovered:
                tracking_error = np.abs(env.heading_velocity() - [scenario.vx, 0.0, scenario.wz])
                if gravity[0] < -0.90 and base_z > 0.40 and not front_contact and not nonfoot:
                    recovery_window.append(tracking_error)
                else:
                    recovery_window.clear()
                if len(recovery_window) == recovery_samples and np.all(
                    np.mean(recovery_window, axis=0) <= [PUSH_VX_TOL, PUSH_VY_TOL, PUSH_WZ_TOL]
                ):
                    push_recovered = True
                    recovery_time_s = post_t - PUSH_AT_S

            if sit_issued and not schedule.mode_active and schedule.progress < SIT_LAND_PROGRESS and contacts.all() and not nonfoot:
                sit_land = True
            if base_z < FALL_HEIGHT_M or gravity[2] > FALL_GRAVITY_Z or abs(gravity[1]) > FALL_GRAVITY_Y:
                fell = True
                break
            last_action = action

        vx_err, wz_err = np.mean(velocity_errors, axis=0).tolist() if velocity_errors else (None, None)
        yaw_drift = None
        if len(yaw) == yaw_samples:
            yaw_drift = math.degrees(sum(wrap_angle(right - left) for left, right in zip(yaw, yaw[1:])))
        heights_cm = np.asarray(lift_heights) * 100.0
        robot_mass = float(env.model.body_mass.sum())
        gravity_m_s2 = float(np.linalg.norm(env.model.opt.gravity))
        return {
            'scenario': scenario.name,
            'group': scenario.group,
            'pass': not fell and ever_ready and sit_land,
            'survived': not fell,
            'fell': fell,
            'episode_s': post_t,
            'ready': ever_ready,
            'sit_requested': sit_issued,
            'sit_land': sit_land,
            'vx_err': vx_err,
            'wz_err': wz_err,
            'yaw_drift_deg_8s': yaw_drift,
            'still_double_pct': 100.0 * double_steps / still_window_steps if scenario.still else None,
            'single_pct': 100.0 * single_steps / len(lift_heights) if lift_heights else None,
            'mean_swing_cm': float(heights_cm.max(axis=1).mean()) if lift_heights else None,
            'peak_lift_cm': heights_cm.max(axis=0).tolist() if lift_heights else None,
            'mean_da': float(np.mean(action_changes)) if action_changes else None,
            'rms_tau': math.sqrt(torque_square_sum / torque_count),
            'cot': positive_work / (robot_mass * gravity_m_s2 * distance) if distance > 1e-6 else None,
            'positive_joint_work_j': positive_work,
            'moving_planar_distance_m': distance,
            'robot_mass_kg': robot_mass,
            'actuator_delay_substeps': delay_steps,
            'measurement_steps': measured_steps,
            'moving_steps': len(lift_heights),
            'nonfoot_steps': nonfoot_steps,
            'push_applied': push_applied if scenario.push_xy is not None else None,
            'push_recovered': push_recovered if scenario.push_xy is not None else None,
            'push_recovery_time_s': recovery_time_s,
        }
    finally:
        env.close()


def read_curve(path: Path) -> list[dict]:
    records = [json.loads(line, parse_constant=lambda _: None) for line in path.read_text().splitlines() if line.strip()]
    if not records or any(left['frames'] >= right['frames'] for left, right in zip(records, records[1:])):
        raise ValueError(f'Expected strictly increasing evaluation frames in {path}')
    return records


def v2_policies() -> tuple[list[Policy], dict[str, list[dict]]]:
    curves = {
        algo: read_curve(CHECKPOINTS / folder / 'eval_curve.jsonl')
        for algo, folder in [('SAC++', 'sacpp_v2_l4'), ('FlashSAC', 'flashsac_v2_l4'), ('PPO', 'ppo_v2_l4')]
    }
    policies = [
        Policy('SAC++ 1×', SACPP_EXPORT / 'policy.onnx', 'SAC++', 51_200_000, 4441.0,
               'Colab training progress at 25,000 steps (1:14:01)'),
        Policy('FlashSAC 1×', CHECKPOINTS / 'flashsac_v2_l4/policy.onnx', 'FlashSAC', 51_200_000,
               curves['FlashSAC'][-1]['wall_s'], 'eval_curve.jsonl at 25,000 steps'),
    ]
    ppo_dir = CHECKPOINTS / 'ppo_v2_l4'
    ppo_records = {record['iter']: record for record in curves['PPO']}
    for budget, iteration in [(1, 520), (2, 1000), (4, 2100), (7, 3600), (10, 5100)]:
        record = ppo_records[iteration]
        onnx = ppo_dir / f'policy_{iteration}.onnx'
        alias = None
        if iteration == 5100:
            final = ppo_dir / 'policy_final.onnx'
            if sha256(onnx) == sha256(final):
                alias = final
        policies.append(Policy(f'PPO {budget}×', onnx, 'PPO', record['frames'], record['wall_s'],
                               f'eval_curve.jsonl at {iteration:,} iterations', alias))
        if iteration == 5100 and alias is None:
            policies.append(Policy('PPO 10× final', final, 'PPO', record['frames'], record['wall_s'],
                                   f'eval_curve.jsonl at {iteration:,} iterations'))
    return policies, curves


def mean_metric(rows: list[dict], key: str) -> float | None:
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else None


def summarize(rows: list[dict]) -> dict:
    groups = {name: [row for row in rows if row['group'] == name] for name in ('ID', 'Still', 'OOD')}
    summary = {}
    for name, group in groups.items():
        summary[name] = {'episodes': len(group)}
        for key in ('survived', 'ready', 'sit_land', 'pass', 'push_applied', 'push_recovered'):
            value = mean_metric(group, key)
            summary[name][f'{key}_pct'] = 100.0 * value if value is not None else None
        for key in ('vx_err', 'wz_err', 'still_double_pct', 'single_pct', 'mean_swing_cm', 'mean_da', 'rms_tau', 'cot'):
            summary[name][key] = mean_metric(group, key)
    summary['nominal_yaw_drift_deg_8s'] = rows[0]['yaw_drift_deg_8s']
    return summary


def fmt(value: float | None, digits: int = 2) -> str:
    return '—' if value is None else f'{value:.{digits}f}'


def pct_table_value(value: bool | None) -> str:
    return '—' if value is None else f'{100 * value}%'


def display_path(path: Path | None) -> str | None:
    if path is None:
        return None
    return str(path.relative_to(REPO) if path.is_relative_to(REPO) else path)


def write_markdown(path: Path, results: dict) -> None:
    lines = [
        '# Go2 bipedal walk v2 sim2sim benchmark',
        '',
        'Each policy ran the same deterministic 20 s CPU MuJoCo episodes from a quadrupedal reset. '
        f'The robot received the stand request at {STAND_START_S:g} s and the sit request at {SIT_REQUEST_S:g} s if ready. '
        'ID groups six moving scenarios. OOD includes the overload, delay and four push directions. '
        'Rates summarize equally weighted scenario outcomes for one training seed.',
        '',
        '| Policy | Frames (M) | Training (min) | ID survival % | ID ready % | ID sit land % | OOD survival % | Push recovery % | Still double % | Nominal yaw °/8s |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for label, result in results.items():
        summary = result['summary']
        id_ = summary['ID']
        ood = summary['OOD']
        frames = result['frames']
        wall = result['wall_s']
        cells = [
            label, fmt(frames / 1e6 if frames is not None else None, 3), fmt(wall / 60 if wall is not None else None, 2),
            fmt(id_['survived_pct'], 1), fmt(id_['ready_pct'], 1), fmt(id_['sit_land_pct'], 1),
            fmt(ood['survived_pct'], 1), fmt(ood['push_recovered_pct'], 1),
            fmt(summary['Still']['still_double_pct'], 1), fmt(summary['nominal_yaw_drift_deg_8s']),
        ]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += [
        '',
        '## Measurement protocol',
        '',
        f'- An episode ends on a fall if base height drops below {FALL_HEIGHT_M:g} m, projected gravity z exceeds '
        f'{FALL_GRAVITY_Z:g}, or absolute projected gravity y exceeds {FALL_GRAVITY_Y:g}. '
        'A sit landing requires all four contacts and no body contact '
        f'after the stand command reaches less than {SIT_LAND_PROGRESS:.0%} progress. '
        f'Tracking errors use the active reference between {MEASURE_START_S:g} s and {SIT_REQUEST_S:g} s after readiness. '
        'Single support requires exactly one rear foot and no front or non-foot ground contact while moving. '
        'Still double support requires an upright torso and both rear feet with the front and non-foot contacts clear. '
        'The denominator covers the full stationary window, including time after a fall. '
        'Rear-foot clearance subtracts the foot radius from each foot center. '
        'Mean swing uses the higher rear foot at each moving sample and peak lift lists left/right maxima.',
        f'- Yaw uses signed unwrapped heading change from {MEASURE_START_S:g} s to {MEASURE_START_S + YAW_WINDOW_S:g} s '
        'for straight unpushed episodes with the full moving window. '
        'A missing value indicates insufficient observations or a metric outside the episode protocol.',
        f'- Pushes add {PUSH_DV_M_S:g} m/s at {PUSH_AT_S:g} s relative to body heading. Recovery requires an upright, '
        f'front- and body-contact-free interval of {PUSH_HOLD_S:g} s within {PUSH_RECOVERY_S:g} s, with mean absolute tracking errors '
        f'at most {PUSH_VX_TOL:g} m/s longitudinally, {PUSH_VY_TOL:g} m/s laterally and {PUSH_WZ_TOL:g} rad/s in yaw. '
        'The recovery rate uses all four scheduled pushes, including episodes that could not receive the push.',
        '- Mean action change uses consecutive clipped actions over the episode. RMS torque pools '
        'all joints and physics substeps. Mechanical CoT divides positive joint work by robot weight '
        'and planar path length over the moving measurement window.',
        '- Training plots use recorded Colab evaluation points. The SAC++ final checkpoint has '
        '51.2M frames and 74:01 elapsed in the training log. Its curve has evaluations through 46.08M frames.',
    ]
    for label, result in results.items():
        lines += [
            '', f'## {label}', '',
            '| Scenario | Group | Survival | Ready | Sit land | Push recovery | Still double % | vx MAE (m/s) | wz MAE (rad/s) | Yaw °/8s | Single % | Mean swing (cm) | Peak L/R (cm) | Mean ‖Δa‖ | RMS torque (Nm) | CoT |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for row in result['scenarios']:
            peaks = row['peak_lift_cm']
            cells = [row['scenario'], row['group']]
            cells += [pct_table_value(row[key]) for key in ('survived', 'ready', 'sit_land', 'push_recovered')]
            cells += [fmt(row[key]) for key in ('still_double_pct', 'vx_err', 'wz_err', 'yaw_drift_deg_8s', 'single_pct', 'mean_swing_cm')]
            cells += ['—' if peaks is None else ' / '.join(fmt(peak, 1) for peak in peaks)]
            cells += [fmt(row[key], 3) for key in ('mean_da', 'rms_tau', 'cot')]
            lines.append('| ' + ' | '.join(cells) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_figures(out_dir: Path, curves: dict, results: dict) -> None:
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['pdf.fonttype'] = 42
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    styles = {'SAC++': ('#0072B2', 'o', 7), 'FlashSAC': ('#D55E00', 's', 6), 'PPO': ('#009E73', '^', 5)}
    metric_panels = (
        ('Training evaluation return', 'eval_return', 1),
        ('Training sit landing (%)', 'eval_sit_land_rate', 100),
    )
    for key, scale, suffix, xlabel, ticks in [
        ('frames', 1e6, 'frames', 'Environment frames (millions, log scale)', [5, 10, 20, 50, 100, 200, 500]),
        ('wall_s', 60, 'wall_clock', 'Elapsed L4 training time (min, log scale)', [2, 5, 10, 20, 50, 100, 200]),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True, layout='constrained')
        for ax, (ylabel, metric, factor) in zip(axes[0], metric_panels):
            for algo, curve in curves.items():
                color, marker, _ = styles[algo]
                points = [(row[key] / scale, row[metric] * factor) for row in curve if row[metric] is not None]
                ax.plot(*zip(*points), label=algo, color=color, marker=marker, ms=3, lw=1.2)
            ax.set_ylabel(ylabel)
        axes[0, 0].legend(loc='upper right', frameon=False, fontsize=8)
        for ax, group, metric, ylabel in [
            (axes[1, 0], 'ID', 'survived_pct', 'CPU sim2sim ID survival (%)'),
            (axes[1, 1], 'OOD', 'push_recovered_pct', 'CPU sim2sim push recovery (%)'),
        ]:
            for algo, (color, marker, size) in styles.items():
                points = [(r[key] / scale, r['summary'][group][metric]) for r in results.values() if r['algo'] == algo]
                ax.plot(*zip(*points), color=color, marker=marker, ms=size, mfc='none', lw=1.2)
            ax.set_ylim(-5, 107)
            ax.set_ylabel(ylabel)
            ax.set_xlabel(xlabel)
        for ax in axes.flat:
            ax.set_xscale('log')
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', color='0.9', linewidth=0.65)
            ax.tick_params(labelsize=8)
            ax.yaxis.label.set_size(8)
            ax.xaxis.label.set_size(8)
        fig.savefig(out_dir / f'comparison_{suffix}.pdf')
        plt.close(fig)


def main() -> None:
    import mujoco

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=SACPP_EXPORT / 'config.json')
    parser.add_argument('--policy', action='append', help='Repeatable Label=/path/to/policy.onnx override')
    parser.add_argument('--out', type=Path, help='Path to the JSON report')
    args = parser.parse_args()
    base_cfg = json.loads(args.config.read_text())
    curves = {}
    if args.policy:
        policies = []
        for spec in args.policy:
            label, sep, path = spec.partition('=')
            if not sep or not label or not path:
                parser.error(f'Invalid policy spec {spec!r}. Use Label=/path/to/policy.onnx.')
            policies.append(Policy(label, Path(path).expanduser().resolve()))
    else:
        policies, curves = v2_policies()
        args.out = args.out or CHECKPOINTS / 'benchmark_v2/sim2sim_benchmark.json'
    if len({policy.label for policy in policies}) != len(policies):
        parser.error('Each policy must have a unique label.')
    for policy in policies:
        if not policy.path.is_file():
            raise FileNotFoundError(f'{policy.label}: {policy.path}')

    results = {}
    for policy in policies:
        print(f'\n{policy.label} ({policy.path.name})', flush=True)
        session = make_session(policy.path, int(base_cfg['policy']['obs_dim']))
        rows = []
        for scenario in SCENARIOS:
            row = run_scenario(base_cfg, session, scenario)
            rows.append(row)
            print(f"  [{'PASS' if row['pass'] else 'FAIL'}] {scenario.name:<23} "
                  f"survive={row['survived']} ready={row['ready']} sit={row['sit_land']} "
                  f"vx_mae={fmt(row['vx_err'], 3)} wz_mae={fmt(row['wz_err'], 3)}", flush=True)
        results[policy.label] = {
            'algo': policy.algo,
            'frames': policy.frames,
            'wall_s': policy.wall_s,
            'wall_source': policy.wall_source,
            'path': display_path(policy.path),
            'sha256': sha256(policy.path),
            'identical_onnx_alias': display_path(policy.alias),
            'summary': summarize(rows),
            'scenarios': rows,
        }

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if curves:
            report = {
                'seed': 42,
                'mujoco_version': mujoco.__version__,
                'onnxruntime_version': ort.__version__,
                'config': display_path(args.config.resolve()),
                'config_sha256': sha256(args.config),
                'protocol': {
                    'scenarios': [asdict(scenario) for scenario in SCENARIOS],
                    'episode_s': EPISODE_S,
                    'stand_request_s': STAND_START_S,
                    'measure_start_s': MEASURE_START_S,
                    'sit_request_s': SIT_REQUEST_S,
                    'yaw_window_s': YAW_WINDOW_S,
                    'fall_height_m': FALL_HEIGHT_M,
                    'fall_gravity_y_abs': FALL_GRAVITY_Y,
                    'fall_gravity_z': FALL_GRAVITY_Z,
                    'sit_land_progress': SIT_LAND_PROGRESS,
                    'push_at_s': PUSH_AT_S,
                    'push_recovery_s': PUSH_RECOVERY_S,
                    'push_hold_s': PUSH_HOLD_S,
                    'push_vx_mae_limit': PUSH_VX_TOL,
                    'push_vy_mae_limit': PUSH_VY_TOL,
                    'push_wz_mae_limit': PUSH_WZ_TOL,
                },
                'training_curves': curves,
                'policies': results,
            }
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + '\n', encoding='utf-8')
            write_markdown(args.out.with_suffix('.md'), results)
            write_figures(args.out.parent, curves, results)
        else:
            rows_by_policy = {label: result['scenarios'] for label, result in results.items()}
            args.out.write_text(json.dumps(rows_by_policy, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(f'\nSaved {args.out}', flush=True)


if __name__ == '__main__':
    main()
