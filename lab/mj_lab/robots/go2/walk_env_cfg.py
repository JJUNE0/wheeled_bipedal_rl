"""Unitree Go2 unified rear-leg bipedal walking (vx, wz) + 4<->2 leg sit/stand environment."""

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

from . import mdp, walk_mdp
from .robot_cfg import ACTION_SCALE, BASE_BODY, FOOT_GEOMS, JOINTS, robot_cfg

REFERENCE = json.loads(Path(__file__).with_name("rear_stand_reference.json").read_text())


def _walk_policy_observations(history_length: int | None = 3) -> ObservationGroupCfg:
    # 63-dim/frame x 3 = 189-dim Actor obs:
    # joint_pos(12) + joint_vel(12) + base_ang_vel(3) + projected_gravity(3) +
    # actions(12) + commands(7: mode,prog,ready,ref_h,vx,vy,wz) + reference_error(12) + gait_clock(2)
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
        "gait_clock": ObservationTermCfg(
            func=walk_mdp.obs_gait_clock,
            scale=1.0,
            clip=(-100.0, 100.0),
        ),
    }
    return ObservationGroupCfg(
        terms=terms,
        concatenate_terms=True,
        enable_corruption=True,
        history_length=history_length,
        flatten_history_dim=True,
    )


def _walk_critic_observations() -> ObservationGroupCfg:
    # 94-dim Privileged Critic obs (63-dim noiseless actor frame + 31-dim privileged state)
    terms = {
        "joint_pos": ObservationTermCfg(func=mdp.obs_joint_pos_rel, scale=1.0, clip=(-100.0, 100.0)),
        "joint_vel": ObservationTermCfg(func=mdp.obs_joint_vel, scale=0.05, clip=(-100.0, 100.0)),
        "base_ang_vel": ObservationTermCfg(func=mdp.obs_base_ang_vel, scale=0.25, clip=(-100.0, 100.0)),
        "projected_gravity": ObservationTermCfg(func=mdp.obs_projected_gravity, scale=1.0, clip=(-100.0, 100.0)),
        "actions": ObservationTermCfg(func=mdp.obs_last_action, scale=1.0, clip=(-100.0, 100.0)),
        "commands": ObservationTermCfg(func=mdp.obs_stand_command, scale=1.0, clip=(-100.0, 100.0)),
        "reference_error": ObservationTermCfg(func=mdp.obs_reference_error, scale=1.0, clip=(-100.0, 100.0)),
        "gait_clock": ObservationTermCfg(func=walk_mdp.obs_gait_clock, scale=1.0, clip=(-100.0, 100.0)),
        # Privileged state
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


class Go2BipedalWalkEnvCfg(ManagerBasedRlEnvCfg):
    """Flat-ground Unitree Go2 quadruped <-> rear-leg stand + velocity-tracked walking (vx, wz)."""

    def __init__(self, num_envs: int = 2048, play: bool = False, clap: bool = False):
        # Slightly wider rear-leg residual authority so Go2 can take full forward/backward strides.
        walk_scale = dict(ACTION_SCALE)
        for j in ("RL_thigh_joint", "RR_thigh_joint", "RL_calf_joint", "RR_calf_joint"):
            walk_scale[j] = 0.75
        for j in ("RL_hip_joint", "RR_hip_joint"):
            walk_scale[j] = 0.45

        actions = {
            "joint_pos": mdp.ReferenceJointPositionActionCfg(
                entity_name="robot",
                actuator_names=JOINTS,
                preserve_order=True,
                use_default_offset=False,
                scale=walk_scale,
            )
        }

        commands = {
            "stand": walk_mdp.RearWalkCommandCfg(
                reference_joints=[pose["joints"] for pose in REFERENCE["poses"]],
                reference_heights=[pose["height"] for pose in REFERENCE["poses"]],
                reference_pitches=[pose["pitch"] for pose in REFERENCE["poses"]],
                mode_delay=(0.8, 2.0),
                quadruped_fraction=0.0 if play else 0.08,
                rise_time=2.5,
                ready_hold_s=0.30,
                nonfoot_contact_threshold=5.0,
                upright_reset_fraction=0.0 if play else 0.40,
                transition_reset_fraction=0.0 if play else 0.15,
                sit_fraction=0.0 if play else 0.40,
                stand_hold_before_sit=(7.5, 11.5),
                restand_fraction=0.0 if play else 0.35,
                quad_hold_before_restand=(1.5, 2.5),
                sit_decel_lead_s=1.5,
                vx_range=(-0.40, 0.60),
                vy_range=(0.0, 0.0),
                yaw_range=(-0.80, 0.80),
                standing_fraction=0.0 if play else 0.25,
                velocity_ramp_s=0.80,
                velocity_slew_rate=0.70,
                velocity_change_interval=(4.0, 7.0),
                gait_frequency=1.6,
                clap_reference=(-0.725, 1.385, -2.424, 0.725, 1.385, -2.424) if clap else (),
            )
        }

        joint_entity = SceneEntityCfg("robot", joint_names=JOINTS, preserve_order=True)
        rewards = {
            # Core rise / upright / height / sit-down stability
            "posture": RewardTermCfg(func=mdp.posture_reward, weight=6.0, params={"std": 0.55}),
            "upright": RewardTermCfg(func=mdp.upright_reward, weight=4.0),
            "base_height": RewardTermCfg(func=mdp.height_tracking, weight=6.0, params={"std": 0.08}),
            "height_error": RewardTermCfg(func=mdp.height_error_l1, weight=-10.0),
            "quadruped_hold": RewardTermCfg(func=mdp.nominal_quadruped_hold, weight=4.0, params={"std": 0.15}),
            "quadruped_landed": RewardTermCfg(func=mdp.quadruped_landed_support, weight=5.0),
            "balance": RewardTermCfg(func=walk_mdp.balance_standing, weight=1.5, params={"std": 0.10}),
            # Stand vs Walk foot-support gating
            "both_rear": RewardTermCfg(func=walk_mdp.both_rear_standing, weight=8.0),
            "missing_rear": RewardTermCfg(func=walk_mdp.missing_rear_walk, weight=-8.0),
            "stance_reference": RewardTermCfg(func=walk_mdp.stance_reference_standing, weight=2.5, params={"std": 0.35}),
            # Front-arm clearance & anti-shin/belly contact
            "front_clearance": RewardTermCfg(func=mdp.front_clearance, weight=1.5),
            "front_contact": RewardTermCfg(func=mdp.front_contact_penalty, weight=-3.0),
            "nonfoot_contact": RewardTermCfg(
                func=mdp.nonfoot_contact_penalty,
                weight=-15.0,
                params={"threshold": 5.0, "progress_threshold": 0.45},
            ),
            # Velocity & yaw tracking + strict alternating bipedal gait shaping (v2 anti-shuffle + straight-line yaw)
            "track_velocity": RewardTermCfg(func=walk_mdp.track_lin_vel, weight=10.0, params={"std": 0.18}),
            "velocity_error": RewardTermCfg(func=walk_mdp.velocity_error_l2, weight=-3.0),
            "lateral_velocity": RewardTermCfg(func=walk_mdp.lateral_velocity_penalty, weight=-4.0),
            "track_yaw": RewardTermCfg(func=walk_mdp.track_yaw_vel, weight=7.0, params={"std": 0.16}),
            "yaw_rate_error": RewardTermCfg(func=walk_mdp.yaw_rate_error_l2, weight=-4.0),
            "moving_idle": RewardTermCfg(func=walk_mdp.moving_idle_penalty, weight=-4.0),
            "pre_walk_drift": RewardTermCfg(func=walk_mdp.pre_walk_drift_penalty, weight=-3.0),
            "gait_contact": RewardTermCfg(func=walk_mdp.gait_contact, weight=10.0, params={"duty_factor": 0.55}),
            "swing_clearance": RewardTermCfg(
                func=walk_mdp.swing_clearance,
                weight=10.0,
                params={"target_height": 0.075, "duty_factor": 0.55},
            ),
            "feet_air_time": RewardTermCfg(
                func=walk_mdp.biped_air_time,
                weight=4.0,
                params={"min_air": 0.05, "target_air": 0.25},
            ),
            # Quiet upper body, anti-skate foot slip, smoothness, hardware effort limits
            "arms_deviation": RewardTermCfg(func=mdp.arms_deviation, weight=-0.60),
            "feet_slide": RewardTermCfg(func=mdp.feet_slide, weight=-5.5),
            "angular_quiet": RewardTermCfg(func=walk_mdp.walk_angular_quiet, weight=-0.35),
            "vertical_velocity": RewardTermCfg(func=mdp.vertical_velocity_penalty, weight=-0.50),
            "termination": RewardTermCfg(func=native.is_terminated, weight=-150.0),
            "torque": RewardTermCfg(func=native.joint_torques_l2, weight=-2.0e-5),
            "acceleration": RewardTermCfg(func=native.joint_acc_l2, weight=-1.0e-7, params={"asset_cfg": joint_entity}),
            "smoothness": RewardTermCfg(func=native.action_rate_l2, weight=-0.04),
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
        if clap:
            rewards["clap_contact"] = RewardTermCfg(func=walk_mdp.clap_contact_reward, weight=2.5)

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
        if clap:
            sensors += (ContactSensorCfg(
                name="front_pair",
                primary=ContactMatch(mode="geom", pattern="FL", entity="robot"),
                secondary=ContactMatch(mode="geom", pattern="FR", entity="robot"),
                fields=("found", "force"),
                reduce="netforce",
            ),)

        super().__init__(
            scene=SceneCfg(
                num_envs=num_envs,
                env_spacing=3.0,
                entities={"robot": robot_cfg(delay_min_lag=0, delay_max_lag=0 if play else 6)},
                terrain=TerrainEntityCfg(terrain_type="plane"),
                sensors=sensors,
            ),
            decimation=4,
            episode_length_s=20.0,
            auto_reset=False,
            sim=SimulationCfg(
                mujoco=MujocoCfg(timestep=0.005, cone="elliptic", iterations=25, ls_iterations=8),
                nconmax=64,
                njmax=256,
            ),
            viewer=ViewerConfig(
                height=480,
                width=640,
                distance=1.7,
                elevation=-15,
                azimuth=135,
                origin_type=ViewerConfig.OriginType.ASSET_ROOT,
                entity_name="robot",
            ),
            observations={
                "policy": _walk_policy_observations(history_length=3),
                "critic": _walk_critic_observations(),
            },
            actions=actions,
            rewards=rewards,
            events=events,
            commands=commands,
            terminations={
                "time_out": TerminationTermCfg(func=native.time_out, time_out=True),
                "base_contact": TerminationTermCfg(func=mdp.base_illegal_contact, params={"threshold": 5.0}),
                "fall": TerminationTermCfg(func=walk_mdp.walk_fall),
            },
        )
        if play:
            self.observations["policy"].enable_corruption = False


def make_go2_bipedal_walk_env_cfg(num_envs: int = 2048, play: bool = False) -> Go2BipedalWalkEnvCfg:
    return Go2BipedalWalkEnvCfg(num_envs=num_envs, play=play)
