"""TRAINING_SIM: Flamingo Light v01_2_2 flat driving task on mjlab/MuJoCo Warp.

Policy/critic 23/27 (extended to 23/71 when paired with stairs_blind), native
actions 4 (L/R shoulder pos + L/R wheel vel), physics/control 200/50 Hz.
Roll and pitch targets are fixed at 0; base height tracks 0.269 m.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as native
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer.viewer_config import ViewerConfig

from ..common import mdp
from ..common.robot_cfg import (
    ACTUATED_JOINTS,
    BASE_BODY,
    LEGS,
    NOMINAL_BASE_HEIGHT,
    WHEELS,
    robot_cfg,
)


def observations(critic: bool = False, history_length: int | None = None) -> ObservationGroupCfg:
    terms = {}
    if critic:
        terms["base_lin_vel"] = ObservationTermCfg(
            func=mdp.observation,
            params={"kind": "base_lin_vel", "critic": True},
            scale=2.0,
            clip=(-100, 100),
        )
    for name, scale, noise in (
        ("base_ang_vel", 0.25, 0.2),
        ("projected_gravity", 1.0, 0.05),
        ("velocity_commands", (2.0, 2.0, 0.25), 0),
        ("joint_pos", 1.0, 0.01),
        ("joint_vel", 0.05, 1.5),
        ("actions", 1.0, 0),
        ("wheel_position_error", 5.0, 0.005),
        *(([("heading_drift_error", 2.0, 0)]) if critic else []),
        ("heading_error", 2.0, 0.003),
    ):
        terms[name] = ObservationTermCfg(
            func=mdp.observation,
            params={"kind": name, "critic": critic},
            scale=scale,
            clip=(-3.2, 3.2) if name == "heading_drift_error" else (-100, 100),
            noise=UniformNoiseCfg(n_min=-noise, n_max=noise) if noise and not critic else None,
        )
    return ObservationGroupCfg(
        terms=terms,
        concatenate_terms=True,
        enable_corruption=not critic,
        history_length=history_length,
        flatten_history_dim=True,
    )


def contact_sensor(name: str, bodies) -> ContactSensorCfg:
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode="body", pattern=bodies, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
        history_length=4,
    )


class FlamingoLightFlatEnvCfg(ManagerBasedRlEnvCfg):
    def __init__(self, num_envs: int = 1024, play: bool = False):
        # Normalized actor actions in [-1, 1] map directly to physical targets:
        # - Shoulders: default -0.62 +/- 0.70 rad -> [-1.32, +0.08] (full 30 Nm push/retract authority)
        # - Wheels:    +/- 10 rad/s (~0.76 m/s max no-load speed; TITA baseline wheel kd=0.5)
        actions = {
            "joint_pos_0": JointPositionActionCfg(
                entity_name="robot",
                actuator_names=(ACTUATED_JOINTS[0],),
                scale=0.70,
                clip={".*": (-100.0, 100.0)},
                use_default_offset=True,
            ),
            "joint_pos_1": JointPositionActionCfg(
                entity_name="robot",
                actuator_names=(ACTUATED_JOINTS[1],),
                scale=0.70,
                clip={".*": (-100.0, 100.0)},
                use_default_offset=True,
            ),
            "joint_vel_2": JointVelocityActionCfg(
                entity_name="robot",
                actuator_names=(ACTUATED_JOINTS[2],),
                scale=10.0,
                clip={".*": (-100.0, 100.0)},
                use_default_offset=True,
            ),
            "joint_vel_3": JointVelocityActionCfg(
                entity_name="robot",
                actuator_names=(ACTUATED_JOINTS[3],),
                scale=10.0,
                clip={".*": (-100.0, 100.0)},
                use_default_offset=True,
            ),
        }

        weights = {
            "track_lin_vel_xy_exp": 2.0,
            "track_lin_vel_xy_exp_2": 0.5,
            "track_lin_vel_xy_exp_3": 0.5,
            "track_ang_vel_z_exp": 1.0,
            "lin_vel_z_l2": -3.0,
            "flat_ground_airborne": -2.0,
            "ang_vel_xy_l2": -0.05,
            "dof_torques_l2": -2e-5,
            "dof_acc_l2": -2.5e-7,
            "action_rate_l2": -0.015,
            "joint_mirror": -1.0,
            "undesired_contacts": -1.0,
            "base_contact": -4.0,
            "flat_orientation_l2": -8.0,
            "base_height_l2": -12.0,
            "joint_deviation_shoulder": -0.5,
            "zero_command_position_drift": 1.0,
            "zero_command_wheel_action": -0.05,
            "zero_command_heading_drift": 1.0,
        }
        rewards = {}
        for name, weight in weights.items():
            kind = {
                "dof_torques_l2": "joint_torques_l2",
                "dof_acc_l2": "joint_acc_l2",
                "track_lin_vel_xy_exp_2": "track_lin_vel_xy_exp",
                "track_lin_vel_xy_exp_3": "track_lin_vel_xy_exp",
                "base_contact": "base_contact_penalty",
            }.get(name, name)
            params = {"kind": kind}
            if name.startswith("track_lin_vel"):
                params["std"] = math.sqrt(
                    {
                        "track_lin_vel_xy_exp": 0.25,
                        "track_lin_vel_xy_exp_2": 0.0625,
                        "track_lin_vel_xy_exp_3": 0.03125,
                    }[name]
                )
            elif name == "base_height_l2":
                params["target_height"] = NOMINAL_BASE_HEIGHT
            rewards[name] = RewardTermCfg(func=mdp.reward, weight=weight, params=params)

        events = {
            "physics_material": EventTermCfg(func=dr.geom_friction, mode="startup", params={"ranges": (0.3, 1.5)}),
            "base_mass_and_inertia": EventTermCfg(
                func=mdp.randomize_base_mass_and_inertia,
                mode="startup",
                params={"mass_add_range": (3.0, 5.0), "inertia_scale_range": (0.85, 1.15)},
            ),
            "add_base_com": EventTermCfg(
                func=dr.body_ipos,
                mode="startup",
                params={"ranges": (-0.01, 0.01), "operation": "add", "asset_cfg": SceneEntityCfg("robot", body_names="base_link")},
            ),
            "reset_base": EventTermCfg(
                func=native.reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
                    "velocity_range": {axis: (-0.3, 0.3) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
                },
            ),
            "reset_joints": EventTermCfg(
                func=mdp.reset_joints,
                mode="reset",
                params={"shoulder_offset_range": (-0.08, 0.08)},
            ),
            "randomize_motors": EventTermCfg(func=mdp.randomize_motors, mode="reset"),
            "push_robot": EventTermCfg(
                func=native.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(10.0, 15.0),
                params={"velocity_range": {"x": (-0.35, 0.35), "y": (-0.35, 0.35)}},
            ),
        }

        super().__init__(
            scene=SceneCfg(
                num_envs=num_envs,
                env_spacing=2.5,
                entities={"robot": robot_cfg()},
                terrain=TerrainEntityCfg(terrain_type="plane"),
                sensors=(
                    contact_sensor("feet", WHEELS),
                    contact_sensor("legs", LEGS),
                    # Track base_link chassis shell only; 4 rolling casters are allowed free contact.
                    contact_sensor("base", BASE_BODY),
                ),
            ),
            decimation=4,
            episode_length_s=18.0,
            auto_reset=False,
            # Extra Newton iterations (30) keep the 4-bar connect constraints tight during hard impacts.
            sim=SimulationCfg(
                mujoco=MujocoCfg(timestep=0.005, cone="elliptic", iterations=30, ls_iterations=10),
                nconmax=64,
                njmax=256,
            ),
            viewer=ViewerConfig(
                height=480,
                width=640,
                distance=1.6,
                elevation=-15,
                azimuth=120,
                origin_type=ViewerConfig.OriginType.ASSET_ROOT,
                entity_name="robot",
            ),
            observations={
                "policy": observations(critic=False, history_length=3),
                "critic": observations(critic=True, history_length=None),
            },
            actions=actions,
            rewards=rewards,
            events=events,
            commands={"base_velocity": mdp.VelocityCommandCfg(resampling_time_range=(6.0, 8.0))},
            terminations={
                "time_out": TerminationTermCfg(func=mdp.timeout, time_out=True),
                "bad_orientation": TerminationTermCfg(func=mdp.bad_orientation, params={"min_cos_tilt": 0.55}),
            },
        )
        if play:
            self.observations["policy"].enable_corruption = False
            self.commands["base_velocity"].sensor_bias = False


def make_flat_env_cfg(num_envs: int = 1024, play: bool = False) -> FlamingoLightFlatEnvCfg:
    return FlamingoLightFlatEnvCfg(num_envs=num_envs, play=play)
