"""Unitree Go2 MJCF specification and PD actuator configuration for MuJoCo Warp."""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'assets').is_dir() and ((p / 'lab').is_dir() or (p / 'mj_lab').is_dir()))
ROBOT_XML = REPO_ROOT / "assets/unitree_go2/go2.xml"

FRONT_JOINTS = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
)
REAR_JOINTS = (
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
)
JOINTS = FRONT_JOINTS + REAR_JOINTS

# Support feet (rear) come first ([:2]), lifted feet (front) second ([2:]),
# matching the Wolf bipedal support/lifted indexing convention.
REAR_FOOT_GEOMS = ("RL", "RR")
FRONT_FOOT_GEOMS = ("FL", "FR")
FOOT_GEOMS = REAR_FOOT_GEOMS + FRONT_FOOT_GEOMS

BASE_BODY = "base"
FOOT_RADIUS = 0.022
NOMINAL_QUAD_HEIGHT = 0.2884

DEFAULT_JOINT_POS = {
    "FL_hip_joint": 0.0,
    "FL_thigh_joint": 0.9,
    "FL_calf_joint": -1.8,
    "FR_hip_joint": 0.0,
    "FR_thigh_joint": 0.9,
    "FR_calf_joint": -1.8,
    "RL_hip_joint": 0.0,
    "RL_thigh_joint": 0.9,
    "RL_calf_joint": -1.8,
    "RR_hip_joint": 0.0,
    "RR_thigh_joint": 0.9,
    "RR_calf_joint": -1.8,
}

ACTION_SCALE = {
    "FL_hip_joint": 0.35,
    "FL_thigh_joint": 0.55,
    "FL_calf_joint": 0.55,
    "FR_hip_joint": 0.35,
    "FR_thigh_joint": 0.55,
    "FR_calf_joint": 0.55,
    "RL_hip_joint": 0.35,
    "RL_thigh_joint": 0.65,
    "RL_calf_joint": 0.65,
    "RR_hip_joint": 0.35,
    "RR_thigh_joint": 0.65,
    "RR_calf_joint": 0.65,
}


def make_spec_fn(
    hip_effort: float = 23.7,
    knee_effort: float = 45.43,
):
    """Build a portable MjSpec loader for Unitree Go2."""

    def get_spec() -> mujoco.MjSpec:
        import importlib

        _rc = importlib.import_module("mj_lab.robots.go2.robot_cfg")
        if not _rc.ROBOT_XML.is_file():
            raise FileNotFoundError(f"Unitree Go2 MJCF not found at {_rc.ROBOT_XML}")
        spec = mujoco.MjSpec.from_file(str(_rc.ROBOT_XML))

        # Reset child <option> fields to MuJoCo defaults so MjSpec.attach() has no conflicts;
        # scene-level solver settings come from SimulationCfg.
        spec.option.timestep = 0.002
        spec.option.iterations = 100
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
        spec.option.jacobian = mujoco.mjtJacobian.mjJAC_AUTO
        spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        spec.option.impratio = 1.0

        base = spec.body(BASE_BODY)
        if base is not None:
            base.pos = [0.0, 0.0, 1.0]

        # Remove standalone XML motors and keyframes; mjlab owns PD actuators and reset states.
        for actuator in list(spec.actuators):
            spec.delete(actuator)
        for key in list(spec.keys):
            spec.delete(key)

        # Clear XML default passive joint drag (damping=2, frictionloss=0.2 in Menagerie go2.xml)
        # so IdealPdActuatorCfg gains define exact joint impedance.
        go2_def = spec.find_default("go2")
        if go2_def is not None:
            go2_def.joint.damping = [0.0, 0.0, 0.0]
            go2_def.joint.frictionloss = 0.0

        for joint in spec.joints:
            if not joint.name:
                continue
            joint.damping = [0.0, 0.0, 0.0]
            joint.frictionloss = 0.0
            limit = float(knee_effort) if joint.name.endswith("_calf_joint") else float(hip_effort)
            joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
            joint.actfrcrange = [-limit, limit]

        # Name every non-foot collision primitive so ContactSensor can distinguish
        # true rear-foot sphere support from shin/calf/thigh/hip/base ground contact.
        per_body_counts: dict[str, int] = {}
        foot_set = set(FOOT_GEOMS)
        for geom in spec.geoms:
            is_visual = geom.group == 2 and geom.contype == 0 and geom.conaffinity == 0
            if is_visual:
                continue
            if geom.name in foot_set:
                geom.contype = 1
                geom.conaffinity = 1
                geom.condim = 3
                geom.priority = 1
                geom.friction = [1.0, 0.02, 0.01]
                geom.margin = 0.0
            else:
                body_name = geom.parent.name if geom.parent is not None else "body"
                idx = per_body_counts.get(body_name, 0)
                per_body_counts[body_name] = idx + 1
                if not geom.name:
                    geom.name = f"{body_name}_collision_{idx}"
                geom.contype = 1
                geom.conaffinity = 1
                geom.condim = 3
                geom.friction = [0.6, 0.005, 0.0001]
                geom.margin = 0.0

        return spec

    return get_spec


def robot_cfg(
    hip_kp: float = 45.0,
    hip_kd: float = 1.2,
    hip_effort: float = 23.7,
    knee_kp: float = 80.0,
    knee_kd: float = 2.0,
    knee_effort: float = 45.43,
    delay_min_lag: int = 0,
    delay_max_lag: int = 6,
) -> EntityCfg:
    """Create Unitree Go2 EntityCfg with realistic torque limits, PD impedance, and 0..30 ms delay DR."""
    common = dict(
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
        delay_hold_prob=0.85,
        delay_update_period=40,
        armature=0.01,
        frictionloss=0.0,
        viscous_damping=0.0,
    )
    return EntityCfg(
        spec_fn=make_spec_fn(hip_effort=hip_effort, knee_effort=knee_effort),
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, NOMINAL_QUAD_HEIGHT + 0.006),
            joint_pos=dict(DEFAULT_JOINT_POS),
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            soft_joint_pos_limit_factor=0.92,
            actuators=(
                IdealPdActuatorCfg(
                    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
                    stiffness=hip_kp,
                    damping=hip_kd,
                    effort_limit=hip_effort,
                    **common,
                ),
                IdealPdActuatorCfg(
                    target_names_expr=(".*_calf_joint",),
                    stiffness=knee_kp,
                    damping=knee_kd,
                    effort_limit=knee_effort,
                    **common,
                ),
            ),
        ),
    )
