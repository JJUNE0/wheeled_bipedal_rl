"""TRAINING_SIM: Clean, unwrapped Flamingo Light v7.3 blind multi-step caster-stair task.

Hardware & deployment contract (matches sim2real/ws_jy_v73 + front nose pins restored):
- XML: flamingo_light_v01_2_2.xml (original base_link with front nose pins) with
  simulated MuJoCo shoulder stops disabled (limited=false), matching v7.3.
- Actuators: PacketPd (firmware kp=90 / kd=1.5 / effort=36 Nm shoulder, kd=1.5 / 17 Nm wheel;
  measured effective kp=86.3 / kd=1.2 / effort=30 Nm shoulder, kd=0.92 / 17 Nm wheel;
  10..30 ms communication delay DR at 5 ms physics step).
- Actions (4-dim): BrakedShoulderAction clip(-0.40 + 0.48*a, -0.77, +0.07) using
  sim2real/ws_jy_v73/shoulder_guard.py + wheel velocity target (+/-10 rad/s).
- Actor obs (69-dim = 23 x 3 history): 100% blind proprioceptive contract compatible
  with sim2real/ws_jy_v73/policy_v6.py (DEFAULT_SHOULDER = -0.62).
- Critic obs (75-dim): privileged state + 2x16 terrain_scan + wheel_clearance +
  foot contact/air/forces + 4-caster upward normal loads.
- Climbing strategy: multi-step ascending stairs (default 10 steps, 6..20 cm) with
  upright flat approach, blind riser-contact triggered single-leg sequential stepping,
  and penalty-free natural caster support on stairs (no forced caster state machine).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import mujoco
import numpy as np
import torch
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.actuator.pd_actuator import IdealPdActuator
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as native
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    MetricsTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.scene import SceneCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensor,
    ContactSensorCfg,
    ObjRef,
    RayCastSensor,
    RayCastSensorCfg,
    RingPatternCfg,
    TerrainHeightSensor,
    TerrainHeightSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeneratorCfg,
    TerrainGeometry,
    TerrainOutput,
)
from mjlab.utils.color import brand_ramp, darken_rgba
from mjlab.utils.lab_api.math import euler_xyz_from_quat, wrap_to_pi
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer.viewer_config import ViewerConfig

try:
    from sdk.flamingo_light.f4_light_sdk.extensions.shoulder_guard import brake_shoulder_target
except ModuleNotFoundError:
    from sim2real.ws_jy_v73.shoulder_guard import brake_shoulder_target

from ..common import mdp
from ..common.robot_cfg import (
    ACTUATED_JOINTS,
    BASE_BODY,
    CASTERS,
    DEFAULT_SHOULDER_Q,
    LEGS,
    NOMINAL_BASE_HEIGHT,
    SHOULDER_JOINTS,
    WHEEL_JOINTS,
    WHEEL_RADIUS,
    WHEEL_TRACK_HALF_Y,
    WHEELS,
    default_joint_pos_dict,
    make_spec_fn,
)

# ---------------------------------------------------------------------------
# 1. Hardware & Task Constants (v7.3 spec + front nose pins restored)
# ---------------------------------------------------------------------------

ROBOT_XML_WITH_NOSE_PINS = "flamingo_light_v01_2_2.xml"

SHOULDER_TARGET_LIMITS = (-0.77, 0.07)
SHOULDER_ACTION_OFFSET = -0.40
SHOULDER_ACTION_SCALE = 0.48
WHEEL_ACTION_SCALE = 10.0

SHOULDER_KP_EFF = 86.3
SHOULDER_KD_EFF = 1.2
SHOULDER_EFFORT = 30.0
WHEEL_KD_EFF = 0.92
WHEEL_EFFORT = 17.0

FIRMWARE_SHOULDER_KP = 90.0
FIRMWARE_SHOULDER_KD = 1.5
FIRMWARE_SHOULDER_EFFORT = 36.0
FIRMWARE_WHEEL_KD = 1.5
FIRMWARE_WHEEL_EFFORT = 17.0

DELAY_LAGS = (2, 6)  # 10..30 ms at 5 ms physics timestep
RUNNER_TILT_LIMIT_RAD = 0.60  # 34.4 deg (exact match with ws_jy_v73 runner)

_STAIR_BLUE = (0.20, 0.45, 0.95)
_WHEEL_CONTACT_FORCE_N = 3.0


# ---------------------------------------------------------------------------
# 2. v7.3 Hardware Actuators, Predictive Shoulder Guard, DR & Safety Trip
# ---------------------------------------------------------------------------

@dataclass(kw_only=True)
class BrakedShoulderActionCfg(JointPositionActionCfg):
    """JointPositionAction with v7.3 predictive shoulder-limit braking."""

    def build(self, env):
        return BrakedShoulderAction(self, env)


class BrakedShoulderAction(JointPositionAction):
    def process_actions(self, actions):
        super().process_actions(actions)
        data = self._entity.data
        q = data.joint_pos[:, self._target_ids] + data.encoder_bias[:, self._target_ids]
        qd = data.joint_vel[:, self._target_ids]
        lo, hi = SHOULDER_TARGET_LIMITS
        self._processed_actions = brake_shoulder_target(
            self._processed_actions, q, qd, lo, hi, clip=torch.clamp,
        )


@dataclass(kw_only=True)
class PacketPdCfg(IdealPdActuatorCfg):
    """PD actuator matching f4-light-core packet timing & firmware torque window."""

    packet_substeps: int = 4
    firmware_kp: float = FIRMWARE_SHOULDER_KP
    firmware_kd: float = FIRMWARE_SHOULDER_KD
    firmware_effort: float = FIRMWARE_SHOULDER_EFFORT
    back_emf_slope: float = 0.0  # Nm/(rad/s) 4-quadrant BLDC speed-torque drop (0 = disabled)
    with_nose_pins: bool = True

    def build(self, entity, target_ids, target_names):
        return PacketPd(self, entity, target_ids, target_names)


class PacketPd(IdealPdActuator[PacketPdCfg]):
    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self._ticks = torch.zeros(data.nworld, dtype=torch.long, device=device)
        self._lags = torch.full_like(self._ticks, self.cfg.delay_min_lag)
        self._held = torch.zeros_like(self.stiffness)
        self.shoulder_trip = torch.zeros_like(self._ticks, dtype=torch.bool)
        self.back_emf_slope = torch.full_like(self.force_limit, float(self.cfg.back_emf_slope))
        self.default_back_emf_slope = self.back_emf_slope.clone()

    def set_back_emf_slope(self, slope, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.back_emf_slope[ids] = slope

    def set_lags(self, lags, env_ids=None):
        super().set_lags(lags, env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._lags[ids] = lags

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._ticks[ids] = 0
        self.shoulder_trip[ids] = False

    def compute(self, cmd):
        cfg = self.cfg
        ready = self._ticks >= self._lags
        arriving = (ready & ((self._ticks - self._lags) % cfg.packet_substeps == 0))[:, None]
        first = (self._ticks == 0)[:, None]
        if cfg.firmware_kp:
            lo, hi = SHOULDER_TARGET_LIMITS
            # Latch any substep overtravel between 50 Hz termination checks.
            self.shoulder_trip.logical_or_(((cmd.pos < lo) | (cmd.pos > hi)).any(dim=1))
            center = cmd.pos + (cfg.firmware_kd / cfg.firmware_kp) * cmd.vel
            half_width = cfg.firmware_effort / cfg.firmware_kp
            target = cmd.position_target.clamp(center - half_width, center + half_width)
            self._held = torch.where(arriving, target, torch.where(first, cmd.pos, self._held))
            command = replace(cmd, position_target=self._held)
        else:
            half_width = cfg.firmware_effort / cfg.firmware_kd
            target = cmd.velocity_target.clamp(cmd.vel - half_width, cmd.vel + half_width)
            self._held = torch.where(arriving, target, torch.where(first, cmd.vel, self._held))
            command = replace(cmd, velocity_target=self._held)
        self._ticks.add_(1)
        tau = super().compute(command)
        if cfg.firmware_kp:
            # 4-quadrant BLDC Back-EMF torque envelope (limits motoring tau*qd>0; full stall torque on braking).
            lim_pos = (self.force_limit - self.back_emf_slope * cmd.vel.clamp_min(0.0)).clamp_min(0.0)
            lim_neg = (self.force_limit - self.back_emf_slope * (-cmd.vel).clamp_min(0.0)).clamp_min(0.0)
            tau = torch.clamp(tau, min=-lim_neg, max=lim_pos)
        return tau

    def clear_shoulder_trip(self):
        trip = self.shoulder_trip.clone()
        self.shoulder_trip.zero_()
        return trip


def make_v73_robot_cfg(
    shoulder_kp: float = SHOULDER_KP_EFF,
    shoulder_kd: float = SHOULDER_KD_EFF,
    shoulder_effort: float = SHOULDER_EFFORT,
    wheel_kd: float = WHEEL_KD_EFF,
    wheel_effort: float = WHEEL_EFFORT,
    decimation: int = 4,
    with_nose_pins: bool = True,
    shoulder_armature: float = 0.01,
    shoulder_back_emf_slope: float = 0.0,
    delay_min_lag: int = DELAY_LAGS[0],
    delay_max_lag: int = DELAY_LAGS[1],
) -> EntityCfg:
    """Flamingo Light v7.3 hardware entity (nose pins optional, fake MuJoCo stops removed)."""
    xml_name = ROBOT_XML_WITH_NOSE_PINS if with_nose_pins else "flamingo_light_v73.xml"
    packet_common = dict(
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
        delay_hold_prob=1.0,
        packet_substeps=decimation,
        frictionloss=0.0,
        viscous_damping=0.0,
        with_nose_pins=with_nose_pins,
    )
    return EntityCfg(
        spec_fn=make_spec_fn(
            shoulder_effort=shoulder_effort,
            wheel_effort=wheel_effort,
            xml_name=xml_name,
            remove_shoulder_limits=True,
        ),
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, NOMINAL_BASE_HEIGHT + 0.006),
            joint_pos=default_joint_pos_dict(DEFAULT_SHOULDER_Q),
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            soft_joint_pos_limit_factor=0.9,
            actuators=(
                PacketPdCfg(
                    target_names_expr=(".*_shoulder_joint",),
                    stiffness=shoulder_kp,
                    damping=shoulder_kd,
                    effort_limit=shoulder_effort,
                    armature=shoulder_armature,
                    back_emf_slope=shoulder_back_emf_slope,
                    firmware_kp=FIRMWARE_SHOULDER_KP,
                    firmware_kd=FIRMWARE_SHOULDER_KD,
                    firmware_effort=FIRMWARE_SHOULDER_EFFORT,
                    **packet_common,
                ),
                PacketPdCfg(
                    target_names_expr=(".*_wheel_joint",),
                    stiffness=0.0,
                    damping=wheel_kd,
                    effort_limit=wheel_effort,
                    armature=0.01,
                    firmware_kp=0.0,
                    firmware_kd=FIRMWARE_WHEEL_KD,
                    firmware_effort=FIRMWARE_WHEEL_EFFORT,
                    **packet_common,
                ),
            ),
        ),
    )


def make_v73_actions() -> dict:
    """v7.3 deadzone-free predictive-braked shoulder targets + wheel velocity targets."""
    return {
        "joint_pos_0": BrakedShoulderActionCfg(
            entity_name="robot",
            actuator_names=(ACTUATED_JOINTS[0],),
            scale=SHOULDER_ACTION_SCALE,
            offset=SHOULDER_ACTION_OFFSET,
            clip={".*": SHOULDER_TARGET_LIMITS},
            use_default_offset=False,
        ),
        "joint_pos_1": BrakedShoulderActionCfg(
            entity_name="robot",
            actuator_names=(ACTUATED_JOINTS[1],),
            scale=SHOULDER_ACTION_SCALE,
            offset=SHOULDER_ACTION_OFFSET,
            clip={".*": SHOULDER_TARGET_LIMITS},
            use_default_offset=False,
        ),
        "joint_vel_2": JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=(ACTUATED_JOINTS[2],),
            scale=WHEEL_ACTION_SCALE,
            clip={".*": (-100.0, 100.0)},
            use_default_offset=True,
        ),
        "joint_vel_3": JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=(ACTUATED_JOINTS[3],),
            scale=WHEEL_ACTION_SCALE,
            clip={".*": (-100.0, 100.0)},
            use_default_offset=True,
        ),
    }


def randomize_motors_v73(
    env,
    env_ids,
    sh_kp_range=(0.92, 1.08),
    sh_kd_range=(0.85, 1.18),
    wh_kd_range=(0.75, 1.45),
    sh_emf_range: tuple[float, float] | None = None,
    min_lag: int = DELAY_LAGS[0],
    max_lag: int = DELAY_LAGS[1],
):
    """Per-episode v7.3 motor gain, optional 4-Q Back-EMF, and pipeline delay DR."""
    for idx, motor in enumerate(env.scene["robot"].actuators):
        shape = motor.stiffness[env_ids].shape
        sample = lambda bounds: torch.empty(shape, device=env.device).uniform_(*map(math.log, bounds)).exp_()
        if idx == 0:
            kp, kd = sample(sh_kp_range), sample(sh_kd_range)
            if sh_emf_range is not None and hasattr(motor, "set_back_emf_slope"):
                emf = torch.empty(shape, device=env.device).uniform_(*sh_emf_range)
                motor.set_back_emf_slope(emf, env_ids)
        else:
            kp, kd = torch.ones(shape, device=env.device), sample(wh_kd_range)
        motor.set_gains(env_ids, motor.default_stiffness[env_ids] * kp, motor.default_damping[env_ids] * kd)
        lags = torch.randint(min_lag, max_lag + 1, (len(env_ids),), device=env.device)
        motor.set_lags(lags, env_ids)


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_mass_and_inertia_v9(
    env,
    env_ids,
    mass_add_range=(3.0, 5.0),
    link_mass_scale_range=(0.85, 1.15),
    inertia_scale_range=(0.85, 1.15),
):
    """Add real-robot base mass (+3..+5 kg), scale non-base link masses, and scale inertia consistently."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    robot = env.scene["robot"]
    ids = robot.indexing.body_ids
    base_local = robot.body_names.index("base_link")

    default_mass = env.sim.get_default_field("body_mass")[ids]
    link_scale = torch.empty((len(env_ids), len(ids)), device=env.device).uniform_(*link_mass_scale_range)
    new_mass = (default_mass.unsqueeze(0) * link_scale).clamp_min(1e-3)
    dm = torch.empty(len(env_ids), device=env.device).uniform_(*mass_add_range)
    new_mass[:, base_local] = (default_mass[base_local] + dm).clamp_min(0.5)
    env.sim.model.body_mass[env_ids[:, None], ids] = new_mass

    default_inertia = env.sim.get_default_field("body_inertia")[ids]
    mass_ratio = new_mass / default_mass.unsqueeze(0).clamp_min(1e-6)
    inertia_scale = torch.empty((len(env_ids), len(ids), 1), device=env.device).uniform_(*inertia_scale_range)
    inertia_scale = inertia_scale * mass_ratio.unsqueeze(-1)
    env.sim.model.body_inertia[env_ids[:, None], ids] = default_inertia.unsqueeze(0) * inertia_scale


def shoulder_trip(env, min_rad: float = SHOULDER_TARGET_LIMITS[0], max_rad: float = SHOULDER_TARGET_LIMITS[1]):
    """Match f4-light-core shoulder E-stop [-0.770, +0.070] rad across all physics substeps."""
    robot = env.scene["robot"]
    actuator = robot.actuators[0]
    q = robot.data.joint_pos[:, actuator.target_ids]
    latched = actuator.clear_shoulder_trip() if hasattr(actuator, "clear_shoulder_trip") else False
    return latched | ((q < min_rad) | (q > max_rad)).any(dim=1)


# ---------------------------------------------------------------------------
# 3. Sensors, Terrain & Commands
# ---------------------------------------------------------------------------

def contact_sensor(name: str, bodies, history_length: int = 4) -> ContactSensorCfg:
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode="body", pattern=bodies, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
        history_length=history_length,
    )


@dataclass
class StairScanPatternCfg:
    """Yaw-aligned 2-track wheel-line scan (-0.15..+0.60 m at 5 cm spacing, 32 rays)."""

    x_points: tuple[float, ...] = tuple(round(-0.15 + 0.05 * i, 4) for i in range(16))
    y_points: tuple[float, ...] = (-WHEEL_TRACK_HALF_Y, WHEEL_TRACK_HALF_Y)
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)

    def generate_rays(self, mj_model: mujoco.MjModel | None, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        del mj_model
        xs = torch.tensor(self.x_points, device=device, dtype=torch.float32)
        ys = torch.tensor(self.y_points, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        num_rays = grid_x.numel()
        offsets = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
        offsets[:, 0] = grid_x.reshape(-1)
        offsets[:, 1] = grid_y.reshape(-1)
        direction = torch.tensor(self.direction, device=device, dtype=torch.float32)
        direction = direction / direction.norm()
        return offsets, direction.unsqueeze(0).expand(num_rays, 3).clone()


def make_sensors(decimation: int = 4) -> tuple:
    """Shared sensor suite for both stair and flat scenes (guarantees identical Critic contract)."""
    return (
        contact_sensor("feet", WHEELS, history_length=decimation),
        contact_sensor("legs", LEGS, history_length=decimation),
        contact_sensor("base", BASE_BODY, history_length=decimation),
        contact_sensor("casters", CASTERS, history_length=decimation),
        RayCastSensorCfg(
            name="terrain_scan",
            frame=ObjRef(type="body", name="base_link", entity="robot"),
            ray_alignment="yaw",
            pattern=StairScanPatternCfg(),
            max_distance=3.0,
            exclude_parent_body=True,
            include_geom_groups=(0,),
        ),
        TerrainHeightSensorCfg(
            name="wheel_height_scan",
            frame=tuple(ObjRef(type="body", name=w, entity="robot") for w in WHEELS),
            ray_alignment="yaw",
            pattern=RingPatternCfg.single_ring(radius=0.012, num_samples=4),
            max_distance=1.5,
            reduction="max",
            exclude_parent_body=True,
            include_geom_groups=(0,),
        ),
    )


@dataclass(kw_only=True)
class BoxLinearStairsTerrainCfg(SubTerrainCfg):
    """Unidirectional multi-step ascending staircase: approach -> N steps -> top landing."""

    step_height_range: tuple[float, float] = (0.04, 0.20)
    step_width_range: tuple[float, float] = (0.28, 0.38)
    num_steps: int = 10
    approach_length: float = 3.0
    spawn_x: float = 1.6
    base_thickness: float = 0.40
    wall_width: float = 0.15
    wall_height: float = 0.50

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        geometries: list[TerrainGeometry] = []
        length_x, width_y = self.size

        step_h = self.step_height_range[0] + difficulty * (self.step_height_range[1] - self.step_height_range[0])
        if self.step_width_range[0] == self.step_width_range[1]:
            step_w = self.step_width_range[0]
        else:
            step_w = float(rng.uniform(self.step_width_range[0], self.step_width_range[1]))

        inner_y = width_y - 2.0 * self.wall_width
        flat_rgba = darken_rgba(brand_ramp(_STAIR_BLUE, 0.0), 0.85)

        approach = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.approach_length / 2.0, inner_y / 2.0, self.base_thickness / 2.0),
            pos=(self.approach_length / 2.0, width_y / 2.0, -self.base_thickness / 2.0),
        )
        geometries.append(TerrainGeometry(geom=approach, color=flat_rgba))

        x_cursor = self.approach_length
        built_steps = 0
        for k in range(self.num_steps):
            if x_cursor + step_w > length_x - 1.0:
                break
            top_z = (k + 1) * step_h
            total_h = top_z + self.base_thickness
            z_center = (top_z - self.base_thickness) / 2.0
            rgba = brand_ramp(_STAIR_BLUE, (k + 1) / max(self.num_steps, 1))
            step_box = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(step_w / 2.0, inner_y / 2.0, total_h / 2.0),
                pos=(x_cursor + step_w / 2.0, width_y / 2.0, z_center),
            )
            geometries.append(TerrainGeometry(geom=step_box, color=rgba))
            x_cursor += step_w
            built_steps += 1

        landing_len = max(0.5, length_x - x_cursor)
        top_z = built_steps * step_h
        landing_h = top_z + self.base_thickness
        landing = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(landing_len / 2.0, inner_y / 2.0, landing_h / 2.0),
            pos=(x_cursor + landing_len / 2.0, width_y / 2.0, (top_z - self.base_thickness) / 2.0),
        )
        geometries.append(TerrainGeometry(geom=landing, color=brand_ramp(_STAIR_BLUE, 1.0)))

        guard_top = top_z + self.wall_height
        guard_h = guard_top + self.base_thickness
        guard_z = (guard_top - self.base_thickness) / 2.0
        wall_rgba = (0.25, 0.28, 0.32, 1.0)
        for y_center in (self.wall_width / 2.0, width_y - self.wall_width / 2.0):
            wall = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(length_x / 2.0, self.wall_width / 2.0, guard_h / 2.0),
                pos=(length_x / 2.0, y_center, guard_z),
            )
            geometries.append(TerrainGeometry(geom=wall, color=wall_rgba))
        back_wall = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.wall_width / 2.0, inner_y / 2.0, (self.wall_height + self.base_thickness) / 2.0),
            pos=(self.wall_width / 2.0, width_y / 2.0, (self.wall_height - self.base_thickness) / 2.0),
        )
        geometries.append(TerrainGeometry(geom=back_wall, color=wall_rgba))

        origin = np.array([self.spawn_x, width_y / 2.0, 0.0], dtype=np.float64)
        return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class StairVelocityCommandCfg(mdp.VelocityCommandCfg):
    """Joystick velocity envelope with straight-climb forward sampling."""

    climb_lin_vel_x: tuple[float, float] = (0.30, 0.55)

    def build(self, env):
        cmd = super().build(env)
        return StairVelocityCommand(self, env) if type(cmd) is mdp.VelocityCommand else cmd


class StairVelocityCommand(mdp.VelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if len(env_ids) == 0:
            return
        moving = self.target[env_ids, 0].abs() > 1e-6
        if moving.any():
            m_ids = env_ids[moving]
            self.target[m_ids, 0] = torch.empty(len(m_ids), device=self.device).uniform_(*self.cfg.climb_lin_vel_x)


@dataclass(kw_only=True)
class FlatBrakeVelocityCommandCfg(mdp.VelocityCommandCfg):
    """Flat-driving velocity sampler with straight stop-and-go braking & low-speed coverage."""

    low_speed_prob: float = 0.28
    low_speed_range: tuple[float, float] = (0.06, 0.22)

    def build(self, env):
        cmd = super().build(env)
        return FlatBrakeVelocityCommand(self, env) if type(cmd) is mdp.VelocityCommand else cmd


class FlatBrakeVelocityCommand(mdp.VelocityCommand):
    def _resample_command(self, env_ids):
        if len(env_ids) == 0:
            return
        for i, bounds in enumerate((self.cfg.lin_vel_x, self.cfg.lin_vel_y, self.cfg.ang_vel_z)):
            self.target[env_ids, i] = torch.empty(len(env_ids), device=self.device).uniform_(*bounds)
        # Allow straight-driving envs to also resample directly to standstill (trains vx>0 -> 0 braking).
        straight = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_straight_envs
        standing = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_standing_envs
        self.target[env_ids[straight], 1:] = 0.0
        # Explicitly cover the low-speed forward band [0.06, 0.22] m/s so braking never hits an OOD gap.
        low = (~standing) & (torch.rand(len(env_ids), device=self.device) < self.cfg.low_speed_prob)
        if low.any():
            l_ids = env_ids[low]
            self.target[l_ids, 0] = torch.empty(len(l_ids), device=self.device).uniform_(*self.cfg.low_speed_range)
            self.target[l_ids, 1:] = 0.0
        self.target[env_ids[standing]] = 0.0


# ---------------------------------------------------------------------------
# 4. Observations (Blind 69-dim Actor + Privileged 75-dim Critic)
# ---------------------------------------------------------------------------

def _scan_hit_z(env, sensor_name: str = "terrain_scan") -> tuple[torch.Tensor, torch.Tensor]:
    sensor: RayCastSensor = env.scene[sensor_name]
    raw = sensor.data
    b = raw.distances.shape[0]
    frame_z = torch.nan_to_num(raw.frame_pos_w[:, 0, 2:3], nan=0.0, posinf=0.0, neginf=0.0)
    hit_z = torch.nan_to_num(raw.hit_pos_w[..., 2].reshape(b, -1), nan=0.0, posinf=0.0, neginf=0.0)
    miss = (raw.distances.reshape(b, -1) < 0) | (~torch.isfinite(raw.distances.reshape(b, -1)))
    fallback = frame_z - sensor.cfg.max_distance
    return frame_z, torch.where(miss, fallback.expand_as(hit_z), hit_z)


def privileged_obs(
    env,
    kind: str,
    sensor_name: str = "terrain_scan",
    nominal_height: float = NOMINAL_BASE_HEIGHT,
) -> torch.Tensor:
    if kind == "terrain_scan":
        frame_z, hit_z = _scan_hit_z(env, sensor_name)
        return (frame_z - hit_z - nominal_height).clamp(-2.0, 2.0)
    if kind == "wheel_clearance":
        sensor: TerrainHeightSensor = env.scene[sensor_name]
        heights = torch.nan_to_num(sensor.data.heights, nan=1.0, posinf=1.0, neginf=0.0)
        return (heights - WHEEL_RADIUS).clamp(-0.2, 1.0)
    if kind == "foot_contact":
        sensor_c: ContactSensor = env.scene[sensor_name]
        forces = torch.nan_to_num(sensor_c.data.force, nan=0.0, posinf=1e6, neginf=-1e6)
        return (forces.norm(dim=-1) > _WHEEL_CONTACT_FORCE_N).float()
    if kind == "foot_air_time":
        sensor_c = env.scene[sensor_name]
        return torch.nan_to_num(sensor_c.data.current_air_time, nan=0.0, posinf=2.0, neginf=0.0).clamp(0.0, 2.0)
    if kind == "foot_contact_forces":
        sensor_c = env.scene[sensor_name]
        forces = torch.nan_to_num(sensor_c.data.force.reshape(env.num_envs, -1), nan=0.0, posinf=1e6, neginf=-1e6)
        return torch.sign(forces) * torch.log1p(forces.abs().clamp_max(1e6))
    if kind == "caster_load":
        sensor_c = env.scene[sensor_name]
        up_fz = (-torch.nan_to_num(sensor_c.data.force[..., 2], nan=0.0)).clamp(0.0, 1e6)
        return torch.log1p(up_fz)
    raise ValueError(kind)


def build_policy_obs(play: bool = False) -> ObservationGroupCfg:
    """Blind 69-dim (23 x 3) Actor matching sim2real/ws_jy_v73/policy_v6.py."""
    terms = {}
    for name, scale, noise in (
        ("base_ang_vel", 0.25, 0.2),
        ("projected_gravity", 1.0, 0.05),
        ("velocity_commands", (2.0, 2.0, 0.25), 0),
        ("joint_pos", 1.0, 0.01),
        ("joint_vel", 0.05, 1.5),
        ("actions", 1.0, 0),
        ("wheel_position_error", 5.0, 0.005),
        ("heading_error", 2.0, 0.003),
    ):
        terms[name] = ObservationTermCfg(
            func=mdp.observation,
            params={"kind": name, "critic": False},
            scale=scale,
            clip=(-100, 100),
            noise=UniformNoiseCfg(n_min=-noise, n_max=noise) if (noise and not play) else None,
        )
    return ObservationGroupCfg(
        terms=terms,
        concatenate_terms=True,
        enable_corruption=not play,
        history_length=3,
        flatten_history_dim=True,
    )


def build_critic_obs() -> ObservationGroupCfg:
    """Privileged 75-dim Critic (proprioception + terrain scan + wheel/foot/caster contact)."""
    terms = {
        "base_lin_vel": ObservationTermCfg(
            func=mdp.observation,
            params={"kind": "base_lin_vel", "critic": True},
            scale=2.0,
            clip=(-100, 100),
        ),
    }
    for name, scale in (
        ("base_ang_vel", 0.25),
        ("projected_gravity", 1.0),
        ("velocity_commands", (2.0, 2.0, 0.25)),
        ("joint_pos", 1.0),
        ("joint_vel", 0.05),
        ("actions", 1.0),
        ("wheel_position_error", 5.0),
        ("heading_drift_error", 2.0),
        ("heading_error", 2.0),
    ):
        terms[name] = ObservationTermCfg(
            func=mdp.observation,
            params={"kind": name, "critic": True},
            scale=scale,
            clip=(-3.2, 3.2) if name == "heading_drift_error" else (-100, 100),
        )
    terms["terrain_scan"] = ObservationTermCfg(
        func=privileged_obs,
        params={"kind": "terrain_scan", "sensor_name": "terrain_scan"},
        scale=2.0,
        clip=(-2.0, 2.0),
    )
    for name, sensor_name in (
        ("wheel_clearance", "wheel_height_scan"),
        ("foot_contact", "feet"),
        ("foot_air_time", "feet"),
        ("foot_contact_forces", "feet"),
        ("caster_load", "casters"),
    ):
        terms[name] = ObservationTermCfg(
            func=privileged_obs,
            params={"kind": name, "sensor_name": sensor_name},
            clip=(-10.0, 10.0),
        )
    return ObservationGroupCfg(
        terms=terms,
        concatenate_terms=True,
        enable_corruption=False,
        history_length=None,
        flatten_history_dim=True,
    )


# ---------------------------------------------------------------------------
# 5. Rewards, Multi-Step Caster-Climbing State Machine & Curriculum
# ---------------------------------------------------------------------------

def _horizontal_forward_speed(env) -> torch.Tensor:
    d = mdp.data(env)
    yaw = d.heading_w
    return yaw.cos() * d.root_link_lin_vel_w[:, 0] + yaw.sin() * d.root_link_lin_vel_w[:, 1]


def _is_straight_climb(env) -> torch.Tensor:
    v = mdp.velocity(env)
    return (v.command[:, 0] > 0.1) & (v.command[:, 2].abs() < 0.03)


def _is_moving_cmd(env) -> torch.Tensor:
    cmd = mdp.velocity(env).command
    return (cmd[:, 0].abs() > 0.03) | (cmd[:, 1].abs() > 0.03) | (cmd[:, 2].abs() > 0.04)


def _climb_forward_speed(env) -> torch.Tensor:
    d = mdp.data(env)
    return torch.where(_is_straight_climb(env), d.root_link_lin_vel_w[:, 0], _horizontal_forward_speed(env))


def _wheel_contacts(env, threshold: float = _WHEEL_CONTACT_FORCE_N) -> torch.Tensor:
    return env.scene["feet"].data.force.norm(dim=-1) > threshold


def _step_ahead_height(env, sensor_name: str = "terrain_scan", max_ahead_idx: int = 12) -> torch.Tensor:
    """Height rise (m) in lookahead window [-0.15 m, x[max_ahead_idx-1]]."""
    _, hit_z = _scan_hit_z(env, sensor_name)
    grid = hit_z.reshape(env.num_envs, 2, 16)[:, :, :max_ahead_idx]
    under = grid[:, :, :4].amin(dim=(1, 2))
    ahead = grid[:, :, 4:].amax(dim=(1, 2))
    return (ahead - under).clamp(min=0.0, max=0.30)


def _is_on_flat_zone(env) -> torch.Tensor:
    """True on flat approach & top landing; False from riser proximity/contact through all stair treads."""
    _, hit_z = _scan_hit_z(env, "terrain_scan")
    under_z = hit_z.reshape(env.num_envs, 2, 16)[:, :, :4].amin(dim=(1, 2))
    elevated = (under_z - env.scene.env_origins[:, 2]) > 0.02
    rise_touch = _step_ahead_height(env, max_ahead_idx=7) > 0.012   # <= +0.15 m ahead
    rise_tread = _step_ahead_height(env, max_ahead_idx=14) > 0.012  # <= +0.50 m ahead
    climbing = torch.zeros_like(rise_touch)
    if "sequential_step_progress" in env.reward_manager._term_names:
        prog = env.reward_manager.get_term_cfg("sequential_step_progress").func
        climbing = prog.contact_armed | (prog.first_wheel >= 0)
    return ~(rise_touch | climbing | (elevated & rise_tread))


def _moving_progress_gate(env) -> torch.Tensor:
    cmd_vx = mdp.velocity(env).command[:, 0]
    vx_prog = _climb_forward_speed(env)
    moving_cmd = cmd_vx > 0.1
    gate = (vx_prog / (0.35 * cmd_vx.clamp_min(0.1))).clamp(0.15, 1.0)
    return torch.where(moving_cmd, gate, torch.ones_like(gate))


def track_horiz_vel_exp(env, std: float = 0.18) -> torch.Tensor:
    """Horizontal velocity tracking without artificial stall-speed slowdown (prevents camping)."""
    d, v, up = mdp.data(env), mdp.velocity(env), mdp.upright(env)
    straight = _is_straight_climb(env)
    yaw = d.heading_w
    vx_b = yaw.cos() * d.root_link_lin_vel_w[:, 0] + yaw.sin() * d.root_link_lin_vel_w[:, 1]
    vy_b = -yaw.sin() * d.root_link_lin_vel_w[:, 0] + yaw.cos() * d.root_link_lin_vel_w[:, 1]
    vx = torch.where(straight, d.root_link_lin_vel_w[:, 0], vx_b)
    vy = torch.where(straight, d.root_link_lin_vel_w[:, 1], vy_b)
    err_sq = (v.command[:, 0] - vx).square() + (v.command[:, 1] - vy).square()
    return torch.exp(-err_sq / (std * std)) * up


class ProgressStallPenalty:
    """Penalize failing to make genuine monotonic +x progress while commanded forward.

    Unlike instantaneous vx < min_vx (which can be dodged by rocking +-1 cm against a riser),
    this tracks monotonic best_dx and ramps smoothly to 1.0 if best_dx does not advance by
    at least min_advance_m within grace_s seconds. Zero during standstill (t=0..1.2s) and
    after clearing the top landing (dx >= max_dx_cap).
    """

    def __init__(self, cfg, env):
        del cfg
        self.best_dx = torch.zeros(env.num_envs, device=env.device)
        self.stall_s = torch.zeros(env.num_envs, device=env.device)
        self.initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.best_dx[ids] = 0.0
        self.stall_s[ids] = 0.0
        self.initialized[ids] = False

    def __call__(
        self,
        env,
        min_advance_m: float = 0.025,
        grace_s: float = 2.0,
        ramp_s: float = 1.5,
        max_dx_cap: float = 5.80,
    ) -> torch.Tensor:
        d = mdp.data(env)
        dx = torch.nan_to_num(d.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0], nan=0.0)
        climbing = _is_straight_climb(env) & (dx < max_dx_cap)
        first = ~self.initialized
        reset_anchor = first | (~climbing)
        advanced = climbing & (~first) & (dx >= self.best_dx + min_advance_m)

        self.best_dx = torch.where(reset_anchor | advanced, dx, self.best_dx)
        self.stall_s = torch.where(
            reset_anchor | advanced,
            torch.zeros_like(self.stall_s),
            self.stall_s + env.step_dt,
        )
        self.initialized[:] = True

        pen = ((self.stall_s - grace_s) / ramp_s).clamp(0.0, 1.0)
        return torch.where(climbing & (~first), pen * mdp.upright(env), torch.zeros_like(pen))


def alive_upright(env) -> torch.Tensor:
    """Small upright survival reward (prevents early suicide without enabling passive camping)."""
    return mdp.upright(env)


def heading_deviation_l2(
    env,
    stair_free_rad: float = 0.35,
    stair_inner_scale: float = 0.0,
    stair_outer_scale: float = 2.0,
) -> torch.Tensor:
    """Strict 0 deg heading on flat zones; +-20.0 deg free yaw-pivot & strong wall beyond on stairs.

    With weight=-2.0: flat zones get -2.0*yaw^2 and stairs hit -4.0*excess^2 beyond +-20 deg.
    """
    d = mdp.data(env)
    yaw_err = wrap_to_pi(d.heading_w)
    on_flat = _is_on_flat_zone(env)
    excess = (yaw_err.abs() - stair_free_rad).clamp_min(0.0)
    stair_pen = stair_inner_scale * yaw_err.square() + stair_outer_scale * excess.square()
    pen = torch.where(on_flat, yaw_err.square(), stair_pen)
    return torch.where(_is_straight_climb(env), pen, torch.zeros_like(pen))


def heading_centering_exp(env, sharpness: float = 6.0) -> torch.Tensor:
    """Positive straight-heading centering bonus gated by forward motion (zero reward when camping).

    Pulls yaw back to 0 deg immediately after each single-leg step pivot without creating a
    harsh negative reward cliff that could collapse exploration alpha.
    """
    d = mdp.data(env)
    yaw_err = wrap_to_pi(d.heading_w)
    vx_fwd = d.root_link_lin_vel_w[:, 0].clamp_min(0.0)
    move_gate = (vx_fwd / 0.12).clamp(0.0, 1.0)
    score = torch.exp(-sharpness * yaw_err.square()) * move_gate * mdp.upright(env)
    return torch.where(_is_straight_climb(env), score, torch.zeros_like(score))


def ang_vel_z_error_l2(env) -> torch.Tensor:
    """Strict yaw-rate tracking on flat zones (and turning commands); free during straight stair climb."""
    d, v = mdp.data(env), mdp.velocity(env)
    err_sq = (v.command[:, 2] - d.root_link_ang_vel_b[:, 2]).square() * mdp.upright(env)
    free_pivot = _is_straight_climb(env) & (~_is_on_flat_zone(env))
    return torch.where(free_pivot, torch.zeros_like(err_sq), err_sq)


def flat_zone_orientation_l2(env) -> torch.Tensor:
    """Lock roll/pitch flat on flat approach & top landing; completely free on stairs."""
    pen = mdp.data(env).projected_gravity_b[:, :2].square().sum(dim=1) * mdp.upright(env)
    return torch.where(_is_on_flat_zone(env), pen, torch.zeros_like(pen))


def flat_zone_joint_mirror(env) -> torch.Tensor:
    """Keep L/R shoulders symmetric on flat approach & top landing; free for single-leg lift on stairs."""
    d = mdp.data(env)
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    diff_sq = (d.joint_pos[:, sh_ids[0]] - d.joint_pos[:, sh_ids[1]]).square() * mdp.upright(env)
    return torch.where(_is_on_flat_zone(env), diff_sq, torch.zeros_like(diff_sq))


def pre_contact_tread_mirror(env) -> torch.Tensor:
    """Keep 2-wheel symmetric rolling on stair treads until wheel/caster/nose bumps the next riser.

    Drops to 0 the instant SequentialStepProgress.contact_armed triggers, preventing blind
    pre-lifting in mid-tread before riser contact.
    """
    if "sequential_step_progress" not in env.reward_manager._term_names:
        return torch.zeros(env.num_envs, device=env.device)
    prog = env.reward_manager.get_term_cfg("sequential_step_progress").func
    active = (~_is_on_flat_zone(env)) & _is_straight_climb(env) & (~prog.contact_armed) & (prog.first_wheel < 0)
    d = mdp.data(env)
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    mirror_sq = (d.joint_pos[:, sh_ids[0]] - d.joint_pos[:, sh_ids[1]]).square()
    scan = env.scene["wheel_height_scan"].data
    wheel_z = torch.nan_to_num(scan.frame_pos_w[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
    early_lift = ((wheel_z - WHEEL_RADIUS - prog.current_tread_z[:, None] - 0.015).clamp_min(0.0) / 0.05).square().sum(dim=1)
    pen = (mirror_sq + 0.4 * early_lift) * mdp.upright(env)
    return torch.where(active, pen, torch.zeros_like(pen))


def flat_zone_base_contact_penalty(env, force_threshold: float = 2.0) -> torch.Tensor:
    """Protect belly/nose on flat zones; 0 penalty on stairs so front nose pins can freely contact steps."""
    touching = (mdp.contacts(env, "base") > force_threshold).any(dim=1).float()
    return torch.where(_is_on_flat_zone(env), touching, torch.zeros_like(touching))


class LateralDriftPenalty:
    """Penalize lateral y drift relative to each episode's spawn_y (blind-compatible straightness).

    Measuring relative to env_origins[:, 1] unfairly taxes the blind Actor for random
    y_spawn in [-0.25, +0.25] m; measuring |y - spawn_y| is 0 at spawn and 0 when driving straight.
    """

    def __init__(self, cfg, env):
        del cfg
        self.spawn_y = torch.zeros(env.num_envs, device=env.device)
        self.initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.spawn_y[ids] = 0.0
        self.initialized[ids] = False

    def __call__(self, env, l1_weight: float = 0.25):
        y = torch.nan_to_num(mdp.data(env).root_link_pos_w[:, 1], nan=0.0)
        first = ~self.initialized
        self.spawn_y = torch.where(first, y, self.spawn_y)
        self.initialized[:] = True
        y_err = (y - self.spawn_y).abs()
        pen = y_err.square() + l1_weight * y_err
        return torch.where(_is_straight_climb(env) & ~first, pen, torch.zeros_like(pen))


def stair_lateral_vel_l2(env) -> torch.Tensor:
    """Directly penalize world lateral speed vy_w during straight climb (blocks diagonal crab-walking)."""
    d = mdp.data(env)
    vy_sq = d.root_link_lin_vel_w[:, 1].square() * mdp.upright(env)
    return torch.where(_is_straight_climb(env), vy_sq, torch.zeros_like(vy_sq))


def stair_retreat_penalty(env, max_back_vel: float = 0.15) -> torch.Tensor:
    d = mdp.data(env)
    back_excess = (-d.root_link_lin_vel_w[:, 0] - max_back_vel).clamp(min=0.0)
    return torch.where(_is_straight_climb(env), back_excess.square() * mdp.upright(env), torch.zeros_like(back_excess))


class StairClimbProgress:
    """Credit strictly new peak world +x climb distance (zero reward for oscillating/stalling)."""

    def __init__(self, cfg, env):
        del cfg
        self.max_dx = torch.zeros(env.num_envs, device=env.device)
        self.initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.max_dx[ids] = 0.0
        self.initialized[ids] = False

    def __call__(self, env, stair_start_dx: float = 1.30, stair_end_dx: float = 5.80, stair_bonus: float = 2.5):
        d, up = mdp.data(env), mdp.upright(env)
        dx = torch.nan_to_num(d.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0], nan=0.0)
        first = ~self.initialized
        self.max_dx = torch.where(first, dx, self.max_dx)
        self.initialized[:] = True

        delta = (dx - self.max_dx).clamp(0.0, 0.25)
        self.max_dx = torch.maximum(self.max_dx, dx)

        on_stairs = (dx >= stair_start_dx) & (dx <= stair_end_dx)
        mult = torch.where(on_stairs, stair_bonus, 1.0)
        rate = (delta / env.step_dt) * mult * up
        return torch.where(_is_straight_climb(env) & ~first, rate, torch.zeros_like(rate))


def _forward_impact_max(env, sensor_name: str) -> torch.Tensor:
    """Max forward (+heading) force exerted BY robot ON terrain across substep history.

    Verified in MuJoCo ContactSensor(primary=robot, secondary=terrain): bumping a vertical
    riser while moving in +heading produces POSITIVE +fx_heading (+50..+80 N).
    """
    sensor: ContactSensor = env.scene[sensor_name]
    forces = torch.nan_to_num(sensor.data.force_history, nan=0.0, posinf=0.0, neginf=0.0)
    yaw = mdp.data(env).heading_w[:, None, None]
    fx_fwd = forces[..., 0] * yaw.cos() + forces[..., 1] * yaw.sin()
    return fx_fwd.amax(dim=(1, 2))


class SequentialStepProgress:
    """Blind contact-triggered, order-agnostic single-leg sequential stair climbing reward.

    No forced caster conditions: casters are simply penalty-free on stairs so the policy
    uses them naturally whenever helpful for balance.
    1. Tactile trigger: bumping the riser with wheels (+fx >= 6 N), front casters (+fx >= 4 N),
       or nose (+fx >= 4 N) arms monotonic lift & forward-reach shaping for the current step.
    2. Single-leg lift & reach: rewards lifting ONE active wheel while the opposite stance wheel
       stays loaded (>= 4 N) and advancing that lifted wheel forward onto the upper tread.
    3. Sequential landings: credits 1st wheel landing (+2.5) and 2nd wheel landing (+4.0) onto
       the same upper tread; simultaneous two-wheel bunny-hop landings receive 0 bonus.
    """

    def __init__(self, cfg, env):
        del cfg
        n = env.num_envs
        dev = env.device
        self.env = env
        self.current_tread_z = env.scene.env_origins[:, 2].clone()
        self.target_tread_z = env.scene.env_origins[:, 2].clone()
        self.first_wheel = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.prev_first_wheel = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.contact_armed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.step_contact_armed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.step_alt_mult = torch.ones(n, device=dev)
        self.contact_x = torch.zeros((n, 2), device=dev)
        self.lift_peak = torch.zeros((n, 2), device=dev)
        self.reach_peak = torch.zeros((n, 2), device=dev)
        self.contact_steps = torch.zeros((n, 2), dtype=torch.long, device=dev)
        self.steps_cleared = torch.zeros(n, dtype=torch.long, device=dev)
        self.touched_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.alt_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.repeat_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.full_air_ticks = torch.zeros(n, dtype=torch.long, device=dev)
        self.lower_settle_ticks = torch.zeros(n, dtype=torch.long, device=dev)
        self.step_jump_tainted = torch.zeros(n, dtype=torch.bool, device=dev)
        self.caster_fz = torch.zeros(n, device=dev)
        self.single_lift_active = torch.zeros(n, dtype=torch.bool, device=dev)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        origin_z = self.env.scene.env_origins[ids, 2]
        self.current_tread_z[ids] = origin_z
        self.target_tread_z[ids] = origin_z
        self.first_wheel[ids] = -1
        self.prev_first_wheel[ids] = -1
        self.contact_armed[ids] = False
        self.step_contact_armed[ids] = False
        self.step_alt_mult[ids] = 1.0
        self.contact_x[ids] = 0.0
        self.lift_peak[ids] = 0.0
        self.reach_peak[ids] = 0.0
        self.contact_steps[ids] = 0
        self.steps_cleared[ids] = 0
        self.touched_steps[ids] = 0
        self.alt_steps[ids] = 0
        self.repeat_steps[ids] = 0
        self.full_air_ticks[ids] = 0
        self.lower_settle_ticks[ids] = 0
        self.step_jump_tainted[ids] = False
        self.caster_fz[ids] = 0.0
        self.single_lift_active[ids] = False

    def __call__(self, env, wheel_force_n: float = 5.0, front_force_n: float = 3.5):
        scan = env.scene["wheel_height_scan"].data
        wheel_x = torch.nan_to_num(scan.frame_pos_w[..., 0], nan=0.0, posinf=0.0, neginf=0.0)
        wheel_z = torch.nan_to_num(scan.frame_pos_w[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
        heights = torch.nan_to_num(scan.heights, nan=1.0, posinf=1.0, neginf=0.0)
        ground_z = wheel_z - heights
        wheel_bottom_z = wheel_z - WHEEL_RADIUS
        clearance = heights - WHEEL_RADIUS

        # Upward support reaction on robot (negated z of primary-on-secondary contact force).
        caster_fz = (-torch.nan_to_num(env.scene["casters"].data.force[..., 2], nan=0.0)).clamp_min(0.0).sum(dim=1)
        wheel_fz = (-torch.nan_to_num(env.scene["feet"].data.force[..., 2], nan=0.0)).clamp_min(0.0)
        self.caster_fz.copy_(caster_fz)

        up = (mdp.data(env).projected_gravity_b[:, 2] < -math.cos(0.55)) & ~env.termination_manager.terminated
        moving = _is_straight_climb(env)
        step_rise = _step_ahead_height(env, max_ahead_idx=12)
        has_first = self.first_wheel >= 0
        near_riser = (step_rise > 0.015) | has_first

        # Jump-taint gate: if BOTH wheels AND all casters leave the ground (>= 80 ms) while
        # attempting a step, invalidate sequential landing/shaping/promotion credit for this step.
        # Blocks 120-160 ms bunny-hops without false-tainting brief 20-60 ms blind weight transfers.
        full_air = (wheel_fz[:, 0] < 3.0) & (wheel_fz[:, 1] < 3.0) & (caster_fz < 3.0)
        self.full_air_ticks = torch.where(near_riser & full_air, self.full_air_ticks + 1, 0)
        self.step_jump_tainted = self.step_jump_tainted | (self.full_air_ticks >= 4)
        both_on_lower = (
            (~has_first)
            & (wheel_fz >= 5.0).all(dim=1)
            & (ground_z <= self.current_tread_z[:, None] + 0.025).all(dim=1)
        )
        self.lower_settle_ticks = torch.where(both_on_lower, self.lower_settle_ticks + 1, 0)
        self.step_jump_tainted = torch.where(self.lower_settle_ticks >= 5, False, self.step_jump_tainted)
        clean_step = ~self.step_jump_tainted

        # Blind tactile cue: wheel, caster, or nose bumps the riser while approaching.
        wheel_hit = _forward_impact_max(env, "feet") >= wheel_force_n
        caster_hit = _forward_impact_max(env, "casters") >= front_force_n
        nose_hit = _forward_impact_max(env, "base") >= front_force_n
        newly_armed = near_riser & moving & up & (wheel_hit | caster_hit | nose_hit)
        first_arm = newly_armed & (~self.contact_armed)
        self.contact_x = torch.where(first_arm[:, None], wheel_x, self.contact_x)
        self.contact_armed = self.contact_armed | first_arm

        expected_rise = torch.where(
            has_first,
            (self.target_tread_z - self.current_tread_z).clamp(0.035, 0.25),
            step_rise.clamp(0.035, 0.25),
        )

        wheel_idx = torch.arange(2, device=env.device)[None, :]
        is_second_w = has_first[:, None] & (wheel_idx != self.first_wheel[:, None])
        active = (~has_first[:, None]) | is_second_w

        # Opposite stance wheel must bear load (prevents simultaneous two-wheel bunny-hop credit);
        # once first wheel is on the upper tread, allow caster-bridged support while pulling up the 2nd wheel.
        opp_loaded = wheel_fz.flip(dims=(1,)) >= 4.0
        first_on_upper = (
            (ground_z > self.target_tread_z[:, None] - 0.025)
            & (clearance.abs() < 0.035)
            & ((wheel_fz >= 4.0) | (caster_fz[:, None] >= 10.0))
        )
        stance = torch.where(has_first[:, None], first_on_upper.flip(dims=(1,)), opp_loaded) & up[:, None]
        shaping_armed = self.contact_armed | has_first

        # 1) Monotonic single-leg vertical lift shaping (post-contact, jump-free only).
        single_lift = (
            active
            & stance
            & shaping_armed[:, None]
            & clean_step[:, None]
            & moving[:, None]
            & near_riser[:, None]
            & (wheel_fz < 4.0)
        )
        rel_lift = ((wheel_bottom_z - self.current_tread_z[:, None]) / expected_rise[:, None]).clamp(0.0, 1.1)
        lift_gain = torch.where(single_lift, (rel_lift - self.lift_peak).clamp_min(0.0), 0.0)
        self.lift_peak.add_(lift_gain)

        # 2) Monotonic forward reach shaping: guide lifted wheel across the lip onto the upper tread.
        over_tread = (ground_z > self.current_tread_z[:, None] + 0.025) & (wheel_bottom_z > ground_z - 0.012)
        adv_frac = ((wheel_x - self.contact_x) / 0.14).clamp(0.0, 1.0)
        reach_target = torch.where(over_tread, torch.ones_like(adv_frac), 0.55 * adv_frac)
        reach_ready = single_lift & ((rel_lift > 0.35) | over_tread)
        reach_gain = torch.where(reach_ready, (reach_target - self.reach_peak).clamp_min(0.0), 0.0)
        self.reach_peak.add_(reach_gain)

        self.single_lift_active.copy_((single_lift & (rel_lift > 0.10)).any(dim=1))

        # 3) Verified sequential tread landings (2 consecutive control ticks = 40 ms clean support).
        on_upper_new = (
            (ground_z > self.current_tread_z[:, None] + 0.025)
            & (clearance.abs() < 0.025)
            & (wheel_fz >= 5.0)
            & up[:, None]
        )
        on_upper_second = (
            ((ground_z - self.target_tread_z[:, None]).abs() < 0.025)
            & (clearance.abs() < 0.025)
            & (wheel_fz >= 5.0)
            & up[:, None]
        )
        on_upper = torch.where(has_first[:, None], is_second_w & on_upper_second, on_upper_new)
        self.contact_steps = torch.where(on_upper, self.contact_steps + 1, 0)
        landed = self.contact_steps >= 2

        both_same_tread = (~has_first) & landed.all(dim=1) & ((ground_z[:, 0] - ground_z[:, 1]).abs() < 0.025)
        first_hit = (~has_first) & (~both_same_tread) & landed.any(dim=1)
        second_hit = has_first & landed.any(dim=1)
        step_done = both_same_tread | second_hit

        higher = (ground_z[:, 1] > ground_z[:, 0]).long()
        which_first = torch.where(
            landed[:, 0] & ~landed[:, 1],
            0,
            torch.where(landed[:, 1] & ~landed[:, 0], 1, higher),
        )
        first_z = ground_z.gather(1, which_first[:, None]).squeeze(1)

        # Dense alternating preference: on Step 2+ lift shaping, lifting the opposite wheel pays 1.35x vs 0.45x.
        has_prev = self.prev_first_wheel >= 0
        alt_wheel_scale = torch.where(
            (~has_first[:, None]) & has_prev[:, None],
            torch.where(wheel_idx != self.prev_first_wheel[:, None], 1.35, 0.45),
            torch.ones((env.num_envs, 2), device=env.device),
        )

        # Credit ONLY jump-free sequential single-leg landings; strongly prefer touch-then-lift (1.0x vs 0.15x)
        # and alternating L/R leading legs (1.35x opposite vs 1.0x first step vs 0.45x same-side repeat).
        first_touch_mult = torch.where(self.contact_armed, 1.0, 0.15)
        alt_mult_now = torch.where(
            ~has_prev,
            1.0,
            torch.where(which_first != self.prev_first_wheel, 1.35, 0.45),
        )
        first_reward = 2.5 * first_touch_mult * alt_mult_now * (first_hit & clean_step).float()

        self.step_contact_armed = torch.where(first_hit, self.contact_armed, self.step_contact_armed)
        self.step_alt_mult = torch.where(first_hit, alt_mult_now, self.step_alt_mult)

        second_touch_mult = torch.where(self.step_contact_armed, 1.0, 0.15)
        complete_reward = 4.0 * second_touch_mult * self.step_alt_mult * (second_hit & clean_step).float()

        # If first wheel landed without a prior riser bump, still latch contact_x so the 2nd wheel can finish.
        smooth_arm = first_hit & (~self.contact_armed)
        self.contact_x = torch.where(smooth_arm[:, None], wheel_x, self.contact_x)
        self.contact_armed = self.contact_armed | smooth_arm

        self.first_wheel = torch.where(first_hit, which_first, self.first_wheel)
        self.target_tread_z = torch.where(first_hit, first_z, self.target_tread_z)

        new_tread_z = torch.where(both_same_tread, ground_z.amin(dim=1), self.target_tread_z)
        clean_second = second_hit & clean_step
        self.touched_steps = self.touched_steps + (clean_second & self.step_contact_armed).long()
        self.alt_steps = self.alt_steps + (clean_second & has_prev & (self.first_wheel != self.prev_first_wheel)).long()
        self.repeat_steps = self.repeat_steps + (clean_second & has_prev & (self.first_wheel == self.prev_first_wheel)).long()
        self.prev_first_wheel = torch.where(second_hit, self.first_wheel, self.prev_first_wheel)

        # Curriculum promotion requires jump-free touch-then-lift steps.
        self.steps_cleared = self.steps_cleared + (clean_second & self.step_contact_armed).long()
        self.current_tread_z = torch.where(step_done, new_tread_z, self.current_tread_z)
        self.target_tread_z = torch.where(step_done, new_tread_z, self.target_tread_z)
        self.first_wheel = torch.where(step_done, -1, self.first_wheel)
        self.contact_armed = torch.where(step_done, False, self.contact_armed)
        self.step_contact_armed = torch.where(step_done, False, self.step_contact_armed)
        self.step_alt_mult = torch.where(step_done, 1.0, self.step_alt_mult)
        self.contact_x = torch.where(step_done[:, None], 0.0, self.contact_x)
        self.lift_peak = torch.where(step_done[:, None], 0.0, self.lift_peak)
        self.reach_peak = torch.where(step_done[:, None], 0.0, self.reach_peak)
        self.contact_steps = torch.where(step_done[:, None], 0, self.contact_steps)
        self.full_air_ticks = torch.where(step_done, 0, self.full_air_ticks)
        self.lower_settle_ticks = torch.where(step_done, 0, self.lower_settle_ticks)
        self.step_jump_tainted = torch.where(step_done, False, self.step_jump_tainted)

        shaping = ((1.0 * lift_gain + 0.8 * reach_gain) * alt_wheel_scale).sum(dim=1)
        return (shaping + first_reward + complete_reward) / env.step_dt


def full_airborne_penalty(env) -> torch.Tensor:
    """Strongly penalize jumping with both wheels AND all 4 casters off the ground."""
    wheel_fz = (-torch.nan_to_num(env.scene["feet"].data.force[..., 2], nan=0.0)).clamp_min(0.0)
    caster_fz = (-torch.nan_to_num(env.scene["casters"].data.force[..., 2], nan=0.0)).clamp_min(0.0).sum(dim=1)
    both_wheels_off = (wheel_fz[:, 0] < 3.0) & (wheel_fz[:, 1] < 3.0)
    return (both_wheels_off & (caster_fz < 3.0)).float()


def both_wheels_airborne_penalty(env, caster_bridge_scale: float = 0.125) -> torch.Tensor:
    """Block simultaneous two-wheel jumps while allowing gentle caster-bridged weight transfer on stairs."""
    wheel_fz = (-torch.nan_to_num(env.scene["feet"].data.force[..., 2], nan=0.0)).clamp_min(0.0)
    caster_fz = (-torch.nan_to_num(env.scene["casters"].data.force[..., 2], nan=0.0)).clamp_min(0.0).sum(dim=1)
    both_off = ((wheel_fz[:, 0] < 3.0) & (wheel_fz[:, 1] < 3.0)).float()
    scale = torch.where(caster_fz >= 10.0, caster_bridge_scale, 1.0)
    return both_off * scale


def caster_step_posture_l2(env, roll_free: float = 0.28, pitch_free: float = 0.36) -> torch.Tensor:
    """Deadzone roll/pitch penalty: free weight-shift within +-16 deg roll / +-20.6 deg pitch."""
    roll, pitch, _ = euler_xyz_from_quat(mdp.data(env).root_link_quat_w)
    return (roll.abs() - roll_free).clamp_min(0.0).square() + (pitch.abs() - pitch_free).clamp_min(0.0).square()


def riser_horizontal_impact_l2(env, force_threshold_n: float = 18.0) -> torch.Tensor:
    forces_w = env.scene["feet"].data.force
    yaw = mdp.data(env).heading_w
    fx_heading = yaw.cos().unsqueeze(1) * forces_w[:, :, 0] + yaw.sin().unsqueeze(1) * forces_w[:, :, 1]
    scrape = (-fx_heading - force_threshold_n).clamp(min=0.0)
    return (scrape / 25.0).square().sum(dim=1)


def flat_airborne_penalty(env, max_ahead_idx: int = 12) -> torch.Tensor:
    step_rise = _step_ahead_height(env, max_ahead_idx=max_ahead_idx)
    on_flat = step_rise < 0.01
    contacts = _wheel_contacts(env)
    both_airborne = ((~contacts[:, 0]) & (~contacts[:, 1])).float()
    sensor: TerrainHeightSensor = env.scene["wheel_height_scan"]
    lift = (sensor.data.heights - WHEEL_RADIUS - 0.020).clamp(min=0.0).mean(dim=1) * 10.0
    return torch.where(on_flat, (both_airborne + lift) * mdp.upright(env), torch.zeros_like(both_airborne))


def air_wheel_speed_match_l2(env) -> torch.Tensor:
    d = mdp.data(env)
    joint_names = env.scene["robot"].joint_names
    wheel_ids = [joint_names.index(n) for n in WHEEL_JOINTS]
    wheel_v = d.joint_vel[:, wheel_ids] * WHEEL_RADIUS
    vx_h = _horizontal_forward_speed(env).unsqueeze(1)
    airborne = (~_wheel_contacts(env)).float()
    return ((wheel_v - vx_h).square() * airborne).sum(dim=1) * mdp.upright(env)


def pitch_flat_exp(env, sharpness: float = 15.0) -> torch.Tensor:
    _, pitch, _ = euler_xyz_from_quat(mdp.data(env).root_link_quat_w)
    return torch.exp(-sharpness * pitch.square()) * mdp.upright(env) * _moving_progress_gate(env)


def pitch_gravity_l2(env) -> torch.Tensor:
    return mdp.data(env).projected_gravity_b[:, 0].square() * mdp.upright(env)


def roll_gravity_l2(env) -> torch.Tensor:
    return mdp.data(env).projected_gravity_b[:, 1].square() * mdp.upright(env)


def excessive_vertical_speed_l2(env, max_vz: float = 1.2) -> torch.Tensor:
    vz = mdp.data(env).root_link_lin_vel_w[:, 2]
    return (vz.abs() - max_vz).clamp(min=0.0).square() * mdp.upright(env)


def moving_flat_caster_contact(env, always_flat: bool = False, force_threshold: float = 1.0) -> torch.Tensor:
    """Keep fixed-axis casters off the ground on flat zones (both standstill and driving); free on stairs."""
    touching = mdp.contacts(env, "casters") > force_threshold
    any_touch = touching.any(dim=1).float()
    frac_touch = touching.float().mean(dim=1)
    pen = (0.7 * any_touch + 0.3 * frac_touch) * mdp.upright(env)
    on_flat = torch.ones_like(any_touch, dtype=torch.bool) if always_flat else _is_on_flat_zone(env)
    return torch.where(on_flat, pen, torch.zeros_like(pen))


def moving_flat_standing_posture(
    env,
    default_sh: float = DEFAULT_SHOULDER_Q,
    target_height: float = NOMINAL_BASE_HEIGHT,
    always_flat: bool = False,
) -> torch.Tensor:
    """Enforce upright 2-wheel posture on flat zones (both standstill and driving); free on stairs."""
    d, up = mdp.data(env), mdp.upright(env)
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    sh_err = (d.joint_pos[:, sh_ids] - default_sh).abs().sum(dim=1)
    if always_flat:
        rel_z = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    else:
        _, hit_z = _scan_hit_z(env, "terrain_scan")
        under_z = hit_z.reshape(env.num_envs, 2, 16)[:, :, :4].mean(dim=(1, 2))
        rel_z = d.root_link_pos_w[:, 2] - under_z
    h_err_sq = ((rel_z - target_height) / 0.10).square()
    pen = (0.6 * sh_err + 0.8 * h_err_sq) * up
    on_flat = torch.ones_like(sh_err, dtype=torch.bool) if always_flat else _is_on_flat_zone(env)
    return torch.where(on_flat, pen, torch.zeros_like(pen))


def zero_command_stillness_exp(
    env, default_sh: float = DEFAULT_SHOULDER_Q, track_shoulder: bool = True
) -> torch.Tensor:
    d, v, up = mdp.data(env), mdp.velocity(env), mdp.upright(env)
    near_zero = (v.command.abs() <= v.command.new_tensor([0.02, 0.02, 0.03])).all(dim=1)
    joint_names = env.scene["robot"].joint_names
    wh_ids = [joint_names.index(n) for n in WHEEL_JOINTS]
    v_xy_sq = d.root_link_lin_vel_b[:, :2].square().sum(dim=1)
    wz_sq = d.root_link_ang_vel_b[:, 2].square()
    wy_sq = d.root_link_ang_vel_b[:, 1].square()
    wh_sq = d.joint_vel[:, wh_ids].square().mean(dim=1)
    cost = 4.0 * v_xy_sq + 2.0 * wz_sq + 1.5 * wy_sq + 0.08 * wh_sq
    if track_shoulder:
        sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
        cost = cost + 6.0 * (d.joint_pos[:, sh_ids] - default_sh).square().sum(dim=1)
    return torch.where(near_zero, torch.exp(-cost) * up, torch.zeros_like(cost))


def zero_command_oscillation_l2(env) -> torch.Tensor:
    d, v, up = mdp.data(env), mdp.velocity(env), mdp.upright(env)
    near_zero = (v.command.abs() <= v.command.new_tensor([0.02, 0.02, 0.03])).all(dim=1)
    joint_names = env.scene["robot"].joint_names
    wh_ids = [joint_names.index(n) for n in WHEEL_JOINTS]
    wy_sq = d.root_link_ang_vel_b[:, 1].square()
    wh_sq = d.joint_vel[:, wh_ids].square().mean(dim=1)
    act_rate = (env.action_manager.action - env.action_manager.prev_action).square().sum(dim=1)
    pen = (0.5 * wy_sq + 0.04 * wh_sq + 0.5 * act_rate) * up
    return torch.where(near_zero, pen, torch.zeros_like(pen))


def shoulder_limit_penalty(
    env,
    soft_lo: float = -0.755,
    soft_hi: float = 0.045,
    near_lo_start: float = -0.745,
    lo_margin: float = 0.015,
) -> torch.Tensor:
    d = mdp.data(env)
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    q = d.joint_pos[:, sh_ids]
    qd = d.joint_vel[:, sh_ids]
    lo_pen = ((soft_lo - q).clamp(min=0.0) / lo_margin).square()
    hi_pen = ((q - soft_hi).clamp(min=0.0) / 0.03).square()
    near_span = max(0.02, near_lo_start - SHOULDER_TARGET_LIMITS[0])
    near_lo = ((near_lo_start - q).clamp(min=0.0) / near_span).clamp(0.0, 1.5)
    fast_ext = ((-qd).clamp(min=0.0) / 5.0).square()
    return (lo_pen + hi_pen + 0.5 * near_lo * fast_ext).sum(dim=1)


def excessive_tilt_penalty(env, soft_rad: float = 0.50, scale: float = 0.10) -> torch.Tensor:
    g_z = (-mdp.data(env).projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
    tilt = torch.acos(g_z)
    return ((tilt - soft_rad).clamp(min=0.0) / scale).square()


def stairs_terrain_levels(
    env,
    env_ids: torch.Tensor,
    promotion_steps: int = 3,
    demote_dx: float = 1.8,
    challenge_stride: int = 0,
    challenge_min_height: float = 0.14,
) -> dict[str, torch.Tensor]:
    """Advance stair riser curriculum after verified multi-step completions."""
    terrain = env.scene.terrain
    assert terrain is not None and terrain.cfg.terrain_generator is not None
    generator = terrain.cfg.terrain_generator
    low, high = next(iter(generator.sub_terrains.values())).step_height_range
    max_rows = max(generator.num_rows - 1, 1)
    height_increment = (high - low) / max_rows

    progress: SequentialStepProgress = env.reward_manager.get_term_cfg("sequential_step_progress").func
    dx = mdp.data(env).root_link_pos_w[env_ids, 0] - env.scene.env_origins[env_ids, 0]
    cmd_vx = mdp.velocity(env).target[env_ids, 0]

    move_up = progress.steps_cleared[env_ids] >= promotion_steps
    move_down = (dx < demote_dx) & (~move_up) & (cmd_vx >= 0.10)

    if env.common_step_counter == 0:
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)

    terrain.update_env_origins(env_ids, move_up, move_down)
    if challenge_stride > 0:
        challenge_ids = env_ids[env_ids.remainder(challenge_stride) == 0]
        first_row = (
            min(generator.num_rows - 1, max(0, math.ceil((challenge_min_height - low) / height_increment)))
            if height_increment > 0.0 else 0
        )
        sampled = torch.randint_like(challenge_ids, first_row, generator.num_rows)
        terrain.terrain_levels[challenge_ids] = sampled
        terrain.env_origins[challenge_ids] = terrain.terrain_origins[
            sampled, terrain.terrain_types[challenge_ids]
        ]

    levels = terrain.terrain_levels.float()
    if hasattr(env, "cfg"):
        env.cfg.preview_terrain_level = max(2, int(round(float(levels.mean()))))
    return {
        "terrain_level_mean": levels.mean(),
        "terrain_level_max": levels.max(),
        "step_height_mean_cm": (low + levels * height_increment).mean() * 100.0,
    }


def metric_pitch_deg(env) -> torch.Tensor:
    _, pitch, _ = euler_xyz_from_quat(mdp.data(env).root_link_quat_w)
    return pitch.abs() * (180.0 / math.pi)


def metric_climbed_dx(env) -> torch.Tensor:
    return mdp.data(env).root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]


def metric_steps_cleared(env) -> torch.Tensor:
    return env.reward_manager.get_term_cfg("sequential_step_progress").func.steps_cleared.float()


def metric_caster_fz(env) -> torch.Tensor:
    return env.reward_manager.get_term_cfg("sequential_step_progress").func.caster_fz


def metric_single_lift(env) -> torch.Tensor:
    return env.reward_manager.get_term_cfg("sequential_step_progress").func.single_lift_active.float()


def metric_lane_err_m(env) -> torch.Tensor:
    term = env.reward_manager.get_term_cfg("lane_deviation_l2").func
    y = torch.nan_to_num(mdp.data(env).root_link_pos_w[:, 1], nan=0.0)
    return torch.where(term.initialized, (y - term.spawn_y).abs(), torch.zeros_like(y))


def metric_yaw_abs_deg(env) -> torch.Tensor:
    return wrap_to_pi(mdp.data(env).heading_w).abs() * (180.0 / math.pi)


def metric_alt_step_frac(env) -> torch.Tensor:
    prog = env.reward_manager.get_term_cfg("sequential_step_progress").func
    total = (prog.alt_steps + prog.repeat_steps).float()
    return torch.where(total > 0, prog.alt_steps.float() / total.clamp_min(1.0), torch.zeros_like(total))


# ---------------------------------------------------------------------------
# 6. Terrain Helper & Shared DR / Termination Builders
# ---------------------------------------------------------------------------

def configure_stair_terrain(
    cfg: FlamingoStairEnvCfg,
    *,
    num_steps: int | None = None,
    levels: int | None = None,
    min_height: float | None = None,
    max_height: float | None = None,
    tread_min: float | None = None,
    tread_max: float | None = None,
    max_init_level: int | None = None,
) -> None:
    """Adjust stair geometry and curriculum bounds in one explicit place."""
    generator = cfg.scene.terrain.terrain_generator
    assert generator is not None
    if levels is not None:
        generator.num_rows = int(levels)
    for sub in generator.sub_terrains.values():
        if num_steps is not None:
            sub.num_steps = int(num_steps)
        if min_height is not None or max_height is not None:
            lo = sub.step_height_range[0] if min_height is None else float(min_height)
            hi = sub.step_height_range[1] if max_height is None else float(max_height)
            sub.step_height_range = (lo, hi)
        if tread_min is not None or tread_max is not None:
            t_lo = sub.step_width_range[0] if tread_min is None else float(tread_min)
            t_hi = sub.step_width_range[1] if tread_max is None else float(tread_max)
            sub.step_width_range = (t_lo, t_hi)
            if t_lo < t_hi:
                generator.num_cols = max(generator.num_cols, 4)

    sub0 = next(iter(generator.sub_terrains.values()))
    needed_x = max(11.0, sub0.approach_length + sub0.num_steps * sub0.step_width_range[1] + 3.0)
    generator.size = (needed_x, generator.size[1])
    if max_init_level is not None:
        cfg.scene.terrain.max_init_terrain_level = min(int(max_init_level), generator.num_rows - 1)
    if "stair_climb_progress" in cfg.rewards:
        cfg.rewards["stair_climb_progress"].params["stair_end_dx"] = round(
            (sub0.approach_length - sub0.spawn_x) + sub0.num_steps * sub0.step_width_range[1] + 0.6, 2
        )
    if "stairs_levels" in cfg.curriculum:
        cfg.curriculum["stairs_levels"].params["promotion_steps"] = min(3, sub0.num_steps)


def _make_common_events(play: bool, stair_reset: bool) -> dict:
    events = {
        "physics_material": EventTermCfg(
            func=dr.geom_friction,
            mode="startup",
            params={"ranges": (0.50, 1.30) if stair_reset else (0.40, 1.30)},
        ),
        "base_mass_and_inertia": EventTermCfg(
            func=randomize_mass_and_inertia_v9,
            mode="startup",
            params={
                "mass_add_range": (3.0, 5.0),
                "link_mass_scale_range": (0.85, 1.15),
                "inertia_scale_range": (0.85, 1.15),
            },
        ),
        "add_base_com": EventTermCfg(
            func=dr.body_ipos,
            mode="startup",
            params={"ranges": (-0.02, 0.02), "operation": "add", "asset_cfg": SceneEntityCfg("robot", body_names="base_link")},
        ),
        "reset_base": EventTermCfg(
            func=native.reset_root_state_uniform,
            mode="reset",
            params=(
                {
                    "pose_range": {
                        "x": (-0.20, 0.20),
                        "y": (-0.25, 0.25),
                        "z": (0.0, 0.015),
                        "roll": (0.0, 0.0),
                        "pitch": (0.0, 0.0),
                        "yaw": (-0.08, 0.08),
                    },
                    "velocity_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
                }
                if stair_reset
                else {
                    "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
                    "velocity_range": {axis: (-0.3, 0.3) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
                }
            ),
        ),
        "reset_joints": EventTermCfg(
            func=mdp.reset_joints,
            mode="reset",
            params={"shoulder_offset_range": (-0.05, 0.06) if stair_reset else (-0.06, 0.08)},
        ),
        "randomize_motors": EventTermCfg(func=randomize_motors_v73, mode="reset"),
    }
    if not play:
        # Real-hardware drivetrain resistance DR (measured on CHN4 2026-12-15: wheel f_c~0.15 Nm, b~0.042 Nm*s/rad).
        events["wheel_frictionloss"] = EventTermCfg(
            func=dr.joint_friction,
            mode="startup",
            params={
                "ranges": (0.0, 0.28),
                "operation": "abs",
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
            },
        )
        events["wheel_damping"] = EventTermCfg(
            func=dr.joint_damping,
            mode="startup",
            params={
                "ranges": (0.0, 0.08),
                "operation": "abs",
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
            },
        )
        events["shoulder_frictionloss"] = EventTermCfg(
            func=dr.joint_friction,
            mode="startup",
            params={
                "ranges": (0.0, 0.25),
                "operation": "abs",
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*_shoulder_joint"),
            },
        )
        events["push_robot"] = EventTermCfg(
            func=native.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(8.0, 12.0) if stair_reset else (10.0, 15.0),
            params={"velocity_range": {"x": (-0.20, 0.20), "y": (-0.15, 0.15)} if stair_reset else {"x": (-0.45, 0.45), "y": (-0.45, 0.45)}},
        )
    return events


def _make_v73_terminations() -> dict:
    return {
        "time_out": TerminationTermCfg(func=mdp.timeout, time_out=True),
        "bad_orientation": TerminationTermCfg(
            func=mdp.bad_orientation,
            params={"min_cos_tilt": math.cos(RUNNER_TILT_LIMIT_RAD)},
        ),
        "shoulder_pos_limit": TerminationTermCfg(
            func=shoulder_trip,
            params={"min_rad": SHOULDER_TARGET_LIMITS[0], "max_rad": SHOULDER_TARGET_LIMITS[1]},
        ),
    }


# ---------------------------------------------------------------------------
# 7. Flat, Unwrapped Environment Configs (Direct ManagerBasedRlEnvCfg subclasses)
# ---------------------------------------------------------------------------

class FlamingoStairEnvCfg(ManagerBasedRlEnvCfg):
    """Blind multi-step caster-assisted stair climbing (v7.3 HW + front nose pins)."""

    def __init__(
        self,
        num_envs: int = 1024,
        play: bool = False,
        *,
        num_steps: int = 10,
        stair_levels: int = 8,
        stair_min_height: float = 0.06,
        stair_max_height: float = 0.20,
        stair_tread_min: float = 0.28,
        stair_tread_max: float = 0.38,
        stair_max_init_level: int = 3,
        shoulder_kp: float = SHOULDER_KP_EFF,
        shoulder_kd: float = SHOULDER_KD_EFF,
        shoulder_effort: float = SHOULDER_EFFORT,
        wheel_kd: float = WHEEL_KD_EFF,
        wheel_effort: float = WHEEL_EFFORT,
        with_nose_pins: bool = True,
    ):
        decimation = 4
        approach_length = 3.0
        spawn_x = 1.6
        needed_x = max(11.0, approach_length + num_steps * stair_tread_max + 3.0)

        stair_generator = TerrainGeneratorCfg(
            seed=42,
            curriculum=True,
            size=(needed_x, 3.6),
            border_width=0.5,
            border_height=0.8,
            num_rows=stair_levels,
            num_cols=4 if stair_tread_min < stair_tread_max else 2,
            color_scheme="none",
            sub_terrains={
                "linear_stairs": BoxLinearStairsTerrainCfg(
                    proportion=1.0,
                    step_height_range=(stair_min_height, stair_max_height),
                    step_width_range=(stair_tread_min, stair_tread_max),
                    num_steps=num_steps,
                    approach_length=approach_length,
                    spawn_x=spawn_x,
                ),
            },
        )

        rewards = {
            # 1. Velocity tracking (no artificial stall slowdown), monotonic +x progress & anti-camping
            "alive_upright": RewardTermCfg(func=alive_upright, weight=0.25),
            "track_horiz_vel": RewardTermCfg(func=track_horiz_vel_exp, weight=1.5, params={"std": 0.18}),
            "stall_penalty": RewardTermCfg(
                func=ProgressStallPenalty,
                weight=-1.5,
                params={
                    "min_advance_m": 0.025,
                    "grace_s": 2.0,
                    "ramp_s": 1.5,
                    "max_dx_cap": round((approach_length - spawn_x) + num_steps * stair_tread_max + 0.6, 2),
                },
            ),
            "stair_climb_progress": RewardTermCfg(
                func=StairClimbProgress,
                weight=3.0,
                params={
                    "stair_start_dx": 1.30,
                    "stair_end_dx": round((approach_length - spawn_x) + num_steps * stair_tread_max + 0.6, 2),
                    "stair_bonus": 2.5,
                },
            ),
            "stair_retreat": RewardTermCfg(func=stair_retreat_penalty, weight=-3.0, params={"max_back_vel": 0.15}),
            "ang_vel_z_err_l2": RewardTermCfg(func=ang_vel_z_error_l2, weight=-0.8),
            "heading_deviation_l2": RewardTermCfg(func=heading_deviation_l2, weight=-2.0),
            "lane_deviation_l2": RewardTermCfg(func=LateralDriftPenalty, weight=-3.0, params={"l1_weight": 0.0}),
            "stair_lateral_vel_l2": RewardTermCfg(func=stair_lateral_vel_l2, weight=-0.8),
            # 2. Blind contact-triggered single-leg sequential climbing (80ms jump-taint; casters & nose pins free)
            "sequential_step_progress": RewardTermCfg(func=SequentialStepProgress, weight=1.5),
            "full_airborne": RewardTermCfg(func=full_airborne_penalty, weight=-15.0),
            "both_wheels_airborne": RewardTermCfg(func=both_wheels_airborne_penalty, weight=-4.0),
            "air_wheel_speed_match": RewardTermCfg(func=air_wheel_speed_match_l2, weight=-0.2),
            # 3. Crisp 2-wheel upright posture on flat zones; free casters & deadzone posture on stairs
            "moving_flat_caster_contact": RewardTermCfg(
                func=moving_flat_caster_contact,
                weight=-6.0,
                params={"always_flat": False},
            ),
            "moving_flat_posture": RewardTermCfg(
                func=moving_flat_standing_posture,
                weight=-3.0,
                params={"always_flat": False},
            ),
            "flat_zone_orientation_l2": RewardTermCfg(func=flat_zone_orientation_l2, weight=-8.0),
            "flat_zone_joint_mirror": RewardTermCfg(func=flat_zone_joint_mirror, weight=-1.5),
            "pre_contact_tread_mirror": RewardTermCfg(func=pre_contact_tread_mirror, weight=-2.0),
            "stair_posture_deadzone": RewardTermCfg(
                func=caster_step_posture_l2,
                weight=-6.0,
                params={"roll_free": 0.32, "pitch_free": 0.42},
            ),
            "ang_vel_pitch_l2": RewardTermCfg(func=mdp.reward, weight=-0.25, params={"kind": "ang_vel_axis_l2", "axis": 1}),
            "ang_vel_roll_l2": RewardTermCfg(func=mdp.reward, weight=-0.15, params={"kind": "ang_vel_axis_l2", "axis": 0}),
            "excessive_vz_l2": RewardTermCfg(func=excessive_vertical_speed_l2, weight=-1.5, params={"max_vz": 0.8}),
            # 4. Standstill stability (cmd == 0 only)
            "zero_command_position_drift": RewardTermCfg(func=mdp.reward, weight=1.5, params={"kind": "zero_command_position_drift"}),
            "zero_command_heading_drift": RewardTermCfg(func=mdp.reward, weight=1.2, params={"kind": "zero_command_heading_drift"}),
            "zero_command_stillness": RewardTermCfg(func=zero_command_stillness_exp, weight=2.0, params={"track_shoulder": True}),
            "zero_command_oscillation": RewardTermCfg(func=zero_command_oscillation_l2, weight=-4.0),
            # 5. Hardware limits, flat-only base protection (nose pins free on stairs) & smoothness
            "shoulder_limit_penalty": RewardTermCfg(func=shoulder_limit_penalty, weight=-4.0),
            "excessive_tilt": RewardTermCfg(func=excessive_tilt_penalty, weight=-4.0, params={"soft_rad": 0.50, "scale": 0.10}),
            "base_contact": RewardTermCfg(func=flat_zone_base_contact_penalty, weight=-4.0),
            "undesired_contacts": RewardTermCfg(func=mdp.reward, weight=-1.0, params={"kind": "undesired_contacts"}),
            "action_rate_l2": RewardTermCfg(func=mdp.reward, weight=-0.020, params={"kind": "action_rate_l2"}),
            "dof_torques_l2": RewardTermCfg(func=mdp.reward, weight=-2e-5, params={"kind": "joint_torques_l2"}),
            "dof_acc_l2": RewardTermCfg(func=mdp.reward, weight=-2.5e-7, params={"kind": "joint_acc_l2"}),
            "termination": RewardTermCfg(func=mdp.reward, weight=-250.0, params={"kind": "termination"}),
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
                        wheel_kd=wheel_kd,
                        wheel_effort=wheel_effort,
                        decimation=decimation,
                        with_nose_pins=with_nose_pins,
                    ),
                },
                terrain=TerrainEntityCfg(
                    terrain_type="generator",
                    terrain_generator=stair_generator,
                    max_init_terrain_level=min(stair_max_init_level, stair_levels - 1) if not play else min(3, stair_levels - 1),
                    textures=(),
                    materials=(),
                ),
                sensors=make_sensors(decimation=decimation),
            ),
            decimation=decimation,
            episode_length_s=28.0,
            auto_reset=False,
            sim=SimulationCfg(
                mujoco=MujocoCfg(timestep=0.005, cone="elliptic", iterations=30, ls_iterations=10),
                nconmax=64,
                njmax=256,
                contact_sensor_maxmatch=200,
            ),
            viewer=ViewerConfig(
                height=540,
                width=720,
                distance=1.55,
                elevation=-28.0,
                azimuth=-24.0,
                origin_type=ViewerConfig.OriginType.ASSET_ROOT,
                entity_name="robot",
            ),
            observations={
                "policy": build_policy_obs(play=play),
                "critic": build_critic_obs(),
            },
            actions=make_v73_actions(),
            rewards=rewards,
            events=_make_common_events(play=play, stair_reset=True),
            commands={
                "base_velocity": StairVelocityCommandCfg(
                    lin_vel_x=(0.0, 0.38),
                    climb_lin_vel_x=(0.12, 0.38),
                    lin_vel_y=(0.0, 0.0),
                    ang_vel_z=(-0.30, 0.30),
                    rel_standing_envs=0.0 if play else 0.08,
                    rel_straight_envs=1.0 if play else 0.90,
                    initial_phase_time=1.2,
                    ramp_rate=1.0,
                    resampling_time_range=(1e9, 1e9),
                    sensor_bias=not play,
                    wheel_error_velocity_thresholds=(0.1, 0.15),
                    wheel_error_moving_anchor=True,
                ),
            },
            terminations=_make_v73_terminations(),
            curriculum={
                "stairs_levels": CurriculumTermCfg(
                    func=stairs_terrain_levels,
                    params={
                        "promotion_steps": min(3, num_steps),
                        "demote_dx": 1.8,
                        "challenge_stride": 8,
                        "challenge_min_height": 0.12,
                    },
                ),
            },
            metrics={
                "pitch_abs_deg": MetricsTermCfg(func=metric_pitch_deg),
                "climbed_dx_m": MetricsTermCfg(func=metric_climbed_dx),
                "steps_cleared": MetricsTermCfg(func=metric_steps_cleared),
                "caster_fz_n": MetricsTermCfg(func=metric_caster_fz),
                "single_lift_frac": MetricsTermCfg(func=metric_single_lift),
                "lane_err_m": MetricsTermCfg(func=metric_lane_err_m),
                "yaw_abs_deg": MetricsTermCfg(func=metric_yaw_abs_deg),
                "alt_step_frac": MetricsTermCfg(func=metric_alt_step_frac),
            },
        )
        self.preview_terrain_level = min(4, stair_levels - 1) if play else min(2, stair_levels - 1)


class FlamingoFlatEnvCfg(ManagerBasedRlEnvCfg):
    """Matching v7.3 flat 2-wheel driving & steering scene (identical 69/75 obs contract)."""

    def __init__(
        self,
        num_envs: int = 1024,
        play: bool = False,
        *,
        shoulder_kp: float = SHOULDER_KP_EFF,
        shoulder_kd: float = SHOULDER_KD_EFF,
        shoulder_effort: float = SHOULDER_EFFORT,
        wheel_kd: float = WHEEL_KD_EFF,
        wheel_effort: float = WHEEL_EFFORT,
        with_nose_pins: bool = True,
    ):
        decimation = 4
        rewards = {
            "track_lin_vel_xy_exp": RewardTermCfg(func=mdp.reward, weight=2.0, params={"kind": "track_lin_vel_xy_exp", "std": math.sqrt(0.25)}),
            "track_lin_vel_xy_exp_2": RewardTermCfg(func=mdp.reward, weight=0.5, params={"kind": "track_lin_vel_xy_exp", "std": math.sqrt(0.0625)}),
            "track_lin_vel_xy_exp_3": RewardTermCfg(func=mdp.reward, weight=0.5, params={"kind": "track_lin_vel_xy_exp", "std": math.sqrt(0.03125)}),
            "track_ang_vel_z_exp": RewardTermCfg(func=mdp.reward, weight=1.8, params={"kind": "track_ang_vel_z_exp", "std": 0.30}),
            "track_ang_vel_z_exp_tight": RewardTermCfg(func=mdp.reward, weight=0.8, params={"kind": "track_ang_vel_z_exp", "std": 0.12}),
            "lin_vel_z_l2": RewardTermCfg(func=mdp.reward, weight=-3.0, params={"kind": "lin_vel_z_l2"}),
            "flat_ground_airborne": RewardTermCfg(func=mdp.reward, weight=-2.0, params={"kind": "flat_ground_airborne"}),
            "ang_vel_xy_l2": RewardTermCfg(func=mdp.reward, weight=-0.50, params={"kind": "ang_vel_xy_l2"}),
            "flat_orientation_l2": RewardTermCfg(func=mdp.reward, weight=-8.0, params={"kind": "flat_orientation_l2"}),
            "base_height_l2": RewardTermCfg(func=mdp.reward, weight=-12.0, params={"kind": "base_height_l2", "target_height": NOMINAL_BASE_HEIGHT}),
            "joint_deviation_shoulder": RewardTermCfg(func=mdp.reward, weight=-0.6, params={"kind": "joint_deviation_shoulder"}),
            "joint_mirror": RewardTermCfg(func=mdp.reward, weight=-1.0, params={"kind": "joint_mirror"}),
            "moving_caster_contact": RewardTermCfg(func=moving_flat_caster_contact, weight=-6.0, params={"always_flat": True}),
            "moving_flat_posture": RewardTermCfg(func=moving_flat_standing_posture, weight=-2.5, params={"always_flat": True}),
            "zero_command_position_drift": RewardTermCfg(func=mdp.reward, weight=2.0, params={"kind": "zero_command_position_drift"}),
            "zero_command_heading_drift": RewardTermCfg(func=mdp.reward, weight=1.5, params={"kind": "zero_command_heading_drift"}),
            "zero_command_wheel_action": RewardTermCfg(func=mdp.reward, weight=-0.05, params={"kind": "zero_command_wheel_action"}),
            "zero_command_stillness": RewardTermCfg(
                func=zero_command_stillness_exp,
                weight=2.5,
                params={"default_sh": DEFAULT_SHOULDER_Q, "track_shoulder": True},
            ),
            "zero_command_oscillation": RewardTermCfg(func=zero_command_oscillation_l2, weight=-3.0),
            "shoulder_limit_penalty": RewardTermCfg(func=shoulder_limit_penalty, weight=-4.0),
            "excessive_tilt": RewardTermCfg(func=excessive_tilt_penalty, weight=-4.0, params={"soft_rad": 0.50, "scale": 0.10}),
            "base_contact": RewardTermCfg(func=mdp.reward, weight=-4.0, params={"kind": "base_contact_penalty"}),
            "undesired_contacts": RewardTermCfg(func=mdp.reward, weight=-1.0, params={"kind": "undesired_contacts"}),
            "action_rate_l2": RewardTermCfg(func=mdp.reward, weight=-0.050, params={"kind": "action_rate_l2"}),
            "dof_torques_l2": RewardTermCfg(func=mdp.reward, weight=-2e-5, params={"kind": "joint_torques_l2"}),
            "dof_acc_l2": RewardTermCfg(func=mdp.reward, weight=-2.5e-7, params={"kind": "joint_acc_l2"}),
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
                height=480,
                width=640,
                distance=1.6,
                elevation=-15.0,
                azimuth=120.0,
                origin_type=ViewerConfig.OriginType.ASSET_ROOT,
                entity_name="robot",
            ),
            observations={
                "policy": build_policy_obs(play=play),
                "critic": build_critic_obs(),
            },
            actions=make_v73_actions(),
            rewards=rewards,
            events=_make_common_events(play=play, stair_reset=False),
            commands={
                "base_velocity": FlatBrakeVelocityCommandCfg(
                    lin_vel_x=(-0.55, 0.60),
                    lin_vel_y=(0.0, 0.0),
                    ang_vel_z=(-1.20, 1.20),
                    rel_standing_envs=0.0 if play else 0.30,
                    rel_straight_envs=0.0 if play else 0.35,
                    initial_phase_time=0.0 if play else 0.8,
                    ramp_rate=1.0,
                    resampling_time_range=(3.0, 5.0),
                    sensor_bias=not play,
                ),
            },
            terminations=_make_v73_terminations(),
        )


def make_stair_mix_cfgs(
    num_envs: int,
    flat_fraction: float = 0.25,
    play: bool = False,
    **kwargs,
) -> dict:
    """Split num_envs into multi-step caster stairs and flat driving with shared v7.3 contract."""
    flat = round(num_envs * flat_fraction)
    if not 0 < flat < num_envs:
        raise ValueError(f"flat_fraction must leave >=1 env in each task, got flat={flat} / num_envs={num_envs}")
    flat_kwargs = {
        k: kwargs[k]
        for k in ("shoulder_kp", "shoulder_kd", "shoulder_effort", "wheel_kd", "wheel_effort", "with_nose_pins")
        if k in kwargs
    }
    return {
        "stairs": FlamingoStairEnvCfg(num_envs=num_envs - flat, play=play, **kwargs),
        "flat": FlamingoFlatEnvCfg(num_envs=flat, play=play, **flat_kwargs),
    }
