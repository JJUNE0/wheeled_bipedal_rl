"""TRAINING_SIM: Flamingo Light v01_2_2 model and delayed PD motors for MuJoCo Warp."""

import os
from pathlib import Path

import mujoco
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'assets').is_dir() and ((p / 'lab').is_dir() or (p / 'mj_lab').is_dir()))
ROBOT_XML = REPO_ROOT / "assets/flamingo_light_v01_2_2/assets/xml/flamingo_light_v01_2_2.xml"

SHOULDER_JOINTS = ("left_shoulder_joint", "right_shoulder_joint")
WHEEL_JOINTS = ("left_wheel_joint", "right_wheel_joint")
ACTUATED_JOINTS = SHOULDER_JOINTS + WHEEL_JOINTS
OBS_JOINTS = ACTUATED_JOINTS
PASSIVE_LEG_JOINTS = ("left_leg_joint", "right_leg_joint")
PASSIVE_UPPER_JOINTS = ("left_upper_joint", "right_upper_joint")
CASTER_JOINTS = ("FL_caster_joint", "FR_caster_joint", "RL_caster_joint", "RR_caster_joint")

WHEELS = ("left_wheel_link", "right_wheel_link")
LEGS = ("left_leg_link", "right_leg_link")
BASE_BODY = ("base_link",)
CASTERS = ("FL_caster_link", "FR_caster_link", "RL_caster_link", "RR_caster_link")
BASE_BODIES = BASE_BODY + CASTERS

WHEEL_RADIUS = 0.076
WHEEL_TRACK_HALF_Y = 0.172
NOMINAL_BASE_HEIGHT = 0.269
DEFAULT_SHOULDER_Q = -0.62

# Zero-gravity closed-loop 4-bar kinematic fit over shoulder in [-0.75, 0.0] rad
# (max error < 0.0024 rad on leg_joint and < 0.0005 rad on upper_joint).
_LEG_POLY = (0.884241, 0.490503, -0.036726, -1.725509, 0.001267)
_UPPER_POLY = (-0.240227, -0.266885, -0.205502, 0.926097, -0.000182)


def _eval_poly(coeffs, x):
    y = coeffs[0]
    for c in coeffs[1:]:
        y = y * x + c
    return y


def four_bar_passive_angles(q_shoulder):
    """Return closed-loop (q_leg, q_upper) matching the 4-bar connect constraint."""
    return _eval_poly(_LEG_POLY, q_shoulder), _eval_poly(_UPPER_POLY, q_shoulder)


def default_joint_pos_dict(shoulder_q: float = DEFAULT_SHOULDER_Q) -> dict[str, float]:
    q_leg, q_upper = four_bar_passive_angles(shoulder_q)
    return {
        "left_shoulder_joint": float(shoulder_q),
        "right_shoulder_joint": float(shoulder_q),
        "left_leg_joint": float(q_leg),
        "right_leg_joint": float(q_leg),
        "left_upper_joint": float(q_upper),
        "right_upper_joint": float(q_upper),
        "left_wheel_joint": 0.0,
        "right_wheel_joint": 0.0,
        **{name: 0.0 for name in CASTER_JOINTS},
    }


def make_spec_fn(
    shoulder_effort: float = 30.0,
    wheel_effort: float = 17.0,
    xml_name: str | None = None,
    remove_shoulder_limits: bool = False,
):
    def get_spec():
        # Resolve XML path dynamically via current machine's module so GCP env.pkl stays portable.
        from mj_lab.robots.flamingo_light.common import robot_cfg as _rc

        xml = _rc.ROBOT_XML.with_name(xml_name) if xml_name is not None else _rc.ROBOT_XML
        asset_dir = os.environ.get("FLAMINGO_ASSET_DIR")
        if asset_dir:
            xml = Path(asset_dir).expanduser() / "assets" / "xml" / xml.name
        if not xml.is_file():
            raise FileNotFoundError(
                f"Flamingo model missing at {xml}. Set FLAMINGO_ASSET_DIR to the "
                "flamingo_light_v01_2_2 model folder containing assets/xml and assets/mesh."
            )
        spec = mujoco.MjSpec.from_file(str(xml))
        # Reset child <option> fields to MuJoCo defaults so MjSpec.attach() has no conflicts;
        # scene-level solver settings come from SimulationCfg.
        spec.option.timestep = 0.002
        spec.option.iterations = 100
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
        spec.option.jacobian = mujoco.mjtJacobian.mjJAC_AUTO
        spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        spec.option.impratio = 1.0
        # Keep compile-time qpos0 well above tall staircases (e.g. 78-step eval ~13 m);
        # env.reset() always teleports the root to env_origin + init_state.pos.
        base = spec.body("base_link")
        if base is not None:
            base.pos = [0.0, 0.0, 50.0]
        # Remove the standalone XML ground plane and raw motors; mjlab owns terrain & PD actuators.
        for geom in list(spec.geoms):
            if geom.name == "ground":
                spec.delete(geom)
        for actuator in list(spec.actuators):
            spec.delete(actuator)
        # Override joint actuatorfrcrange so shoulder joints can deliver full shoulder_effort.
        for joint in spec.joints:
            if joint.name in SHOULDER_JOINTS:
                joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
                joint.actfrcrange = [-float(shoulder_effort), float(shoulder_effort)]
                if remove_shoulder_limits:
                    # Match real f4-light-core: no phantom MuJoCo hard stop; E-stop is enforced by shoulder_trip.
                    joint.limited = mujoco.mjtLimited.mjLIMITED_FALSE
            elif joint.name in WHEEL_JOINTS:
                joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
                joint.actfrcrange = [-float(wheel_effort), float(wheel_effort)]
        for geom in spec.geoms:
            if geom.contype or geom.conaffinity:
                # Ground contacts only (disable self-collision); preserve authored wheel cylinders.
                geom.contype, geom.conaffinity, geom.condim = 0, 1, 3
                geom.priority = 1  # Robot friction DR overrides terrain friction.
                geom.friction = [1.0, 0.005, 0.0001]
                geom.margin = 0.0
        return spec

    return get_spec


def robot_cfg(
    shoulder_kp: float = 70.0,
    shoulder_kd: float = 2.0,
    shoulder_effort: float = 30.0,
    wheel_kd: float = 1.5,
    wheel_effort: float = 17.0,
    default_shoulder_q: float = DEFAULT_SHOULDER_Q,
) -> EntityCfg:
    common = dict(
        delay_min_lag=0,
        delay_max_lag=4,
        delay_hold_prob=1.0,
        armature=0.01,
        frictionloss=0.0,
        viscous_damping=0.0,
    )
    return EntityCfg(
        spec_fn=make_spec_fn(shoulder_effort=shoulder_effort, wheel_effort=wheel_effort),
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, NOMINAL_BASE_HEIGHT + 0.006),
            joint_pos=default_joint_pos_dict(default_shoulder_q),
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            soft_joint_pos_limit_factor=0.9,
            actuators=(
                IdealPdActuatorCfg(
                    target_names_expr=(".*_shoulder_joint",),
                    stiffness=shoulder_kp,
                    damping=shoulder_kd,
                    effort_limit=shoulder_effort,
                    **common,
                ),
                IdealPdActuatorCfg(
                    target_names_expr=(".*_wheel_joint",),
                    stiffness=0.0,
                    damping=wheel_kd,
                    effort_limit=wheel_effort,
                    **common,
                ),
            ),
        ),
    )
