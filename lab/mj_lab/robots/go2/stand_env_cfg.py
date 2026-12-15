"""Unitree Go2 rear-leg bipedal standing environment configuration for mjlab + SAC++."""

from __future__ import annotations

import json
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as native
from mjlab.envs.mdp import dr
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

from . import mdp
from .robot_cfg import ACTION_SCALE, BASE_BODY, FOOT_GEOMS, JOINTS, robot_cfg

REFERENCE = json.loads(Path(__file__).with_name("rear_stand_reference.json").read_text())


def _policy_observations(history_length: int | None = 3) -> ObservationGroupCfg:
    terms = {
        "joint_pos": ObservationTermCfg(
            func=mdp.obs_joint_pos_rel,
            scale=1.0,
            clip=(-100.0, 100.0),
            noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.obs_joint_vel,
            scale=0.05,
            clip=(-100.0, 100.0),
            noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
        ),
        "base_ang_vel": ObservationTermCfg(
            func=mdp.obs_base_ang_vel,
            scale=0.25,
            clip=(-100.0, 100.0),
            noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.obs_projected_gravity,
            scale=1.0,
            clip=(-100.0, 100.0),
            noise=UniformNoiseCfg(n_min=-0.03, n_max=0.03),
        ),
        "actions": ObservationTermCfg(
            func=mdp.obs_last_action,
            scale=1.0,
            clip=(-100.0, 100.0),
        ),
        "commands": ObservationTermCfg(
            func=mdp.obs_stand_command,
            scale=1.0,
            clip=(-100.0, 100.0),
        ),
        "reference_error": ObservationTermCfg(
            func=mdp.obs_reference_error,
            scale=1.0,
            clip=(-100.0, 100.0),
            noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
        ),
    }
    return ObservationGroupCfg(
        terms=terms,
        concatenate_terms=True,
        enable_corruption=True,
        history_length=history_length,
        flatten_history_dim=True,
    )


def _critic_observations() -> ObservationGroupCfg:
    terms = {
        "joint_pos": ObservationTermCfg(func=mdp.obs_joint_pos_rel, scale=1.0, clip=(-100.0, 100.0)),
        "joint_vel": ObservationTermCfg(func=mdp.obs_joint_vel, scale=0.05, clip=(-100.0, 100.0)),
        "base_ang_vel": ObservationTermCfg(func=mdp.obs_base_ang_vel, scale=0.25, clip=(-100.0, 100.0)),
        "projected_gravity": ObservationTermCfg(func=mdp.obs_projected_gravity, scale=1.0, clip=(-100.0, 100.0)),
        "actions": ObservationTermCfg(func=mdp.obs_last_action, scale=1.0, clip=(-100.0, 100.0)),
        "commands": ObservationTermCfg(func=mdp.obs_stand_command, scale=1.0, clip=(-100.0, 100.0)),
        "reference_error": ObservationTermCfg(func=mdp.obs_reference_error, scale=1.0, clip=(-100.0, 100.0)),
        # Privileged critic state (matching Wolf HeightCriticCfg + COM offset)
        "base_lin_vel": ObservationTermCfg(func=mdp.obs_base_lin_vel, scale=2.0, clip=(-100.0, 100.0)),
        "heading_velocity": ObservationTermCfg(func=mdp.obs_heading_velocity, scale=2.0, clip=(-100.0, 100.0)),
        "height_info": ObservationTermCfg(func=mdp.obs_height_info, scale=2.0, clip=(-100.0, 100.0)),
        "com_balance": ObservationTermCfg(func=mdp.obs_com_balance_offset, scale=5.0, clip=(-100.0, 100.0)),
        "contacts": ObservationTermCfg(func=mdp.obs_contacts_privileged, scale=1.0, clip=(-100.0, 100.0)),
        "torques": ObservationTermCfg(func=mdp.obs_joint_torques, scale=0.02, clip=(-100.0, 100.0)),
    }
    return ObservationGroupCfg(
        terms=terms,
        concatenate_terms=True,
        enable_corruption=False,
        history_length=None,
        flatten_history_dim=True,
    )


class Go2BipedalStandEnvCfg(ManagerBasedRlEnvCfg):
    """Flat-ground Unitree Go2 quadruped -> rear-leg bipedal stand task (200 Hz sim / 50 Hz policy)."""

    def __init__(self, num_envs: int = 4096, play: bool = False):
        actions = {
            "joint_pos": mdp.ReferenceJointPositionActionCfg(
                entity_name="robot",
                actuator_names=JOINTS,
                preserve_order=True,
                use_default_offset=False,
                scale=dict(ACTION_SCALE),
            )
        }

        commands = {
            "stand": mdp.RearStandCommandCfg(
                reference_joints=[pose["joints"] for pose in REFERENCE["poses"]],
                reference_heights=[pose["height"] for pose in REFERENCE["poses"]],
                reference_pitches=[pose["pitch"] for pose in REFERENCE["poses"]],
                mode_delay=(0.8, 2.2),
                quadruped_fraction=0.0 if play else 0.10,
                rise_time=2.5,
                ready_hold_s=0.30,
                nonfoot_contact_threshold=5.0,
                # Canonical evaluation/play starts on 4 legs; training uses mixed pose + bidirectional sit/restand.
                upright_reset_fraction=0.0 if play else 0.40,
                transition_reset_fraction=0.0 if play else 0.20,
                sit_fraction=0.0 if play else 0.65,
                stand_hold_before_sit=(2.0, 4.5),
                restand_fraction=0.0 if play else 0.60,
                quad_hold_before_restand=(1.5, 2.5),
            )
        }

        joint_entity = SceneEntityCfg("robot", joint_names=JOINTS, preserve_order=True)
        rewards = {
            "posture": RewardTermCfg(func=mdp.posture_reward, weight=5.0, params={"std": 0.40}),
            "upright": RewardTermCfg(func=mdp.upright_reward, weight=3.0),
            "base_height": RewardTermCfg(func=mdp.height_tracking, weight=6.0, params={"std": 0.07}),
            "height_error": RewardTermCfg(func=mdp.height_error_l1, weight=-10.0),
            "quadruped_hold": RewardTermCfg(func=mdp.nominal_quadruped_hold, weight=4.0, params={"std": 0.15}),
            "quadruped_landed": RewardTermCfg(func=mdp.quadruped_landed_support, weight=5.0),
            "balance": RewardTermCfg(func=mdp.support_balance, weight=2.0, params={"std": 0.08}),
            "both_rear": RewardTermCfg(func=mdp.both_rear_support, weight=8.0),
            "missing_rear": RewardTermCfg(func=mdp.missing_rear_support, weight=-8.0),
            "front_clearance": RewardTermCfg(func=mdp.front_clearance, weight=1.5),
            "front_contact": RewardTermCfg(func=mdp.front_contact_penalty, weight=-3.0),
            "nonfoot_contact": RewardTermCfg(
                func=mdp.nonfoot_contact_penalty,
                weight=-15.0,
                params={"threshold": 5.0, "progress_threshold": 0.45},
            ),
            "track_zero_vel": RewardTermCfg(func=mdp.zero_velocity_tracking, weight=4.0, params={"std": 0.10}),
            "track_zero_yaw": RewardTermCfg(func=mdp.zero_yaw_tracking, weight=2.5, params={"std": 0.25}),
            "stance_reference": RewardTermCfg(func=mdp.stance_reference, weight=2.0, params={"std": 0.35}),
            "arms_deviation": RewardTermCfg(func=mdp.arms_deviation, weight=-0.30),
            "feet_slide": RewardTermCfg(func=mdp.feet_slide, weight=-2.0),
            "angular_quiet": RewardTermCfg(func=mdp.angular_quiet, weight=-0.30),
            "vertical_velocity": RewardTermCfg(func=mdp.vertical_velocity_penalty, weight=-0.50),
            "termination": RewardTermCfg(func=native.is_terminated, weight=-150.0),
            "torque": RewardTermCfg(func=native.joint_torques_l2, weight=-2.0e-5),
            "acceleration": RewardTermCfg(func=native.joint_acc_l2, weight=-1.0e-7, params={"asset_cfg": joint_entity}),
            "smoothness": RewardTermCfg(func=native.action_rate_l2, weight=-0.06),
            "joint_limits": RewardTermCfg(func=native.joint_pos_limits, weight=-2.0, params={"asset_cfg": joint_entity}),
        }

        events = {
            "physics_material": EventTermCfg(func=dr.geom_friction, mode="startup", params={"ranges": (0.45, 1.30)}),
            "base_mass": EventTermCfg(
                func=mdp.randomize_base_mass,
                mode="startup",
                params={"mass_add_range": (-3.0, 3.0), "inertia_scale_range": (0.85, 1.15)},
            ),
            "add_base_com": EventTermCfg(
                func=dr.body_ipos,
                mode="startup",
                params={
                    "ranges": (-0.025, 0.025),
                    "operation": "add",
                    "asset_cfg": SceneEntityCfg("robot", body_names=BASE_BODY),
                },
            ),
            "reset_robot": EventTermCfg(
                func=mdp.reset_robot,
                mode="reset",
                params={
                    "xy_range": (0.0, 0.0) if play else (-0.35, 0.35),
                    "yaw_range": (0.0, 0.0) if play else (-3.14159, 3.14159),
                    "joint_noise": 0.0 if play else 0.03,
                },
            ),
            "randomize_motors": EventTermCfg(
                func=mdp.randomize_motors,
                mode="reset",
                params={
                    "kp_range": (1.0, 1.0) if play else (0.85, 1.15),
                    "kd_range": (1.0, 1.0) if play else (0.80, 1.20),
                    "min_lag": 0,
                    "max_lag": 0 if play else 6,
                },
            ),
        }
        if not play:
            events["push_robot"] = EventTermCfg(
                func=native.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(8.0, 12.0),
                params={"velocity_range": {"x": (-0.20, 0.20), "y": (-0.20, 0.20)}},
            )

        sensors = (
            ContactSensorCfg(
                name="feet",
                primary=ContactMatch(mode="geom", pattern=FOOT_GEOMS, entity="robot"),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found", "force"),
                reduce="netforce",
                num_slots=1,
                track_air_time=True,
                history_length=3,
            ),
            ContactSensorCfg(
                name="nonfoot",
                primary=ContactMatch(mode="geom", pattern=r".*_collision_\d+", entity="robot"),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found", "force"),
                reduce="netforce",
                num_slots=1,
                track_air_time=False,
                history_length=3,
            ),
            ContactSensorCfg(
                name="base",
                primary=ContactMatch(mode="body", pattern=BASE_BODY, entity="robot"),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found", "force"),
                reduce="netforce",
                num_slots=1,
                track_air_time=False,
                history_length=3,
            ),
        )

        super().__init__(
            scene=SceneCfg(
                num_envs=num_envs,
                env_spacing=2.5,
                entities={"robot": robot_cfg(delay_min_lag=0, delay_max_lag=0 if play else 6)},
                terrain=TerrainEntityCfg(terrain_type="plane"),
                sensors=sensors,
            ),
            decimation=4,
            episode_length_s=16.0,
            auto_reset=False,
            sim=SimulationCfg(
                mujoco=MujocoCfg(timestep=0.005, cone="elliptic", iterations=25, ls_iterations=8),
                nconmax=64,
                njmax=256,
            ),
            viewer=ViewerConfig(
                height=480,
                width=640,
                distance=1.5,
                elevation=-15,
                azimuth=135,
                origin_type=ViewerConfig.OriginType.ASSET_ROOT,
                entity_name="robot",
            ),
            observations={
                "policy": _policy_observations(history_length=3),
                "critic": _critic_observations(),
            },
            actions=actions,
            rewards=rewards,
            events=events,
            commands=commands,
            terminations={
                "time_out": TerminationTermCfg(func=native.time_out, time_out=True),
                "base_contact": TerminationTermCfg(func=mdp.base_illegal_contact, params={"threshold": 5.0}),
                "fall": TerminationTermCfg(func=mdp.fall),
            },
        )
        if play:
            self.observations["policy"].enable_corruption = False


def make_go2_bipedal_stand_env_cfg(num_envs: int = 4096, play: bool = False) -> Go2BipedalStandEnvCfg:
    return Go2BipedalStandEnvCfg(num_envs=num_envs, play=play)
