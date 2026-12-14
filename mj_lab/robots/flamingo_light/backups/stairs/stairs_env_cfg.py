"""TRAINING_SIM: Flamingo Light v01_2_2 ascending stair-climbing tasks (bunny-hop + pitch lock).

Follows TITA's stair curriculum and bilateral bunny-hop design, adapted for
Flamingo Light's 5.23 kg mass, 4-DOF closed-loop 4-bar kinematics, 0.076 m
wheels, and 0.269 m nominal base height:
- Unidirectional stair runway: 3.0m approach -> 10 continuous solid steps
  (2cm -> 16cm across 10 curriculum levels) -> top flat landing.
- Blind Actor (23-dim, no obs history, roll/pitch=0) + Privileged Critic (71-dim,
  including yaw-aligned 2x16 terrain_scan, wheel clearance, contact/air-time/forces).
"""

from mjlab.envs import mdp as native
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    MetricsTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.sensor import (
    ObjRef,
    RayCastSensorCfg,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg

from ...common import mdp
from ...common.robot_cfg import NOMINAL_BASE_HEIGHT, WHEELS
from ..flat_env_cfg import FlamingoLightFlatEnvCfg
from . import stairs_mdp


class FlamingoLightStairsEnvCfg(FlamingoLightFlatEnvCfg):
    """Perceptive stair-climbing baseline (Actor 55-dim, Critic 71-dim)."""

    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs=num_envs, play=play)
        self.preview_terrain_level = 5 if play else 2

        self.sim.nconmax = 64
        self.sim.njmax = 256
        self.sim.contact_sensor_maxmatch = 200
        self.episode_length_s = 18.0

        stair_generator = TerrainGeneratorCfg(
            seed=42,
            curriculum=True,
            size=(11.0, 3.6),
            border_width=0.5,
            border_height=0.8,
            num_rows=10,
            num_cols=2,
            color_scheme="none",
            sub_terrains={
                "stairs_40cm": stairs_mdp.BoxLinearStairsTerrainCfg(
                    proportion=0.5,
                    step_height_range=(0.02, 0.16),
                    step_width_range=(0.40, 0.40),
                    num_steps=10,
                    approach_length=3.0,
                    spawn_x=1.6,
                ),
                "stairs_34_40cm": stairs_mdp.BoxLinearStairsTerrainCfg(
                    proportion=0.5,
                    step_height_range=(0.02, 0.16),
                    step_width_range=(0.34, 0.40),
                    num_steps=10,
                    approach_length=3.0,
                    spawn_x=1.6,
                ),
            },
        )
        self.scene.terrain = TerrainEntityCfg(
            terrain_type="generator",
            terrain_generator=stair_generator,
            max_init_terrain_level=5 if play else 2,
            textures=(),
            materials=(),
        )

        terrain_scan = RayCastSensorCfg(
            name="terrain_scan",
            frame=ObjRef(type="body", name="base_link", entity="robot"),
            ray_alignment="yaw",
            pattern=stairs_mdp.StairScanPatternCfg(),
            max_distance=3.0,
            exclude_parent_body=True,
            include_geom_groups=(0,),
        )
        wheel_height_scan = TerrainHeightSensorCfg(
            name="wheel_height_scan",
            frame=tuple(ObjRef(type="body", name=w, entity="robot") for w in WHEELS),
            ray_alignment="yaw",
            pattern=RingPatternCfg.single_ring(radius=0.025, num_samples=4),
            max_distance=1.5,
            reduction="min",
            exclude_parent_body=True,
            include_geom_groups=(0,),
        )
        for sensor in self.scene.sensors:
            sensor.history_length = self.decimation
        self.scene.sensors = tuple(self.scene.sensors) + (terrain_scan, wheel_height_scan)

        velocity = self.commands["base_velocity"]
        velocity.lin_vel_x = (0.40, 0.62)
        velocity.lin_vel_y = (0.0, 0.0)
        velocity.ang_vel_z = (0.0, 0.0)
        velocity.rel_standing_envs = 0.0
        velocity.rel_straight_envs = 1.0
        velocity.initial_phase_time = 1.2
        velocity.ramp_rate = 1.0
        velocity.resampling_time_range = (1e9, 1e9)
        velocity.wheel_error_velocity_thresholds = (0.1, 0.15)
        velocity.wheel_error_moving_anchor = True

        self.observations["policy"].terms["terrain_scan"] = ObservationTermCfg(
            func=stairs_mdp.stair_observation,
            params={"kind": "terrain_scan", "critic": False, "sensor_name": "terrain_scan"},
            scale=2.0,
            clip=(-2.0, 2.0),
            noise=None if play else UniformNoiseCfg(n_min=-0.015, n_max=0.015),
        )
        self.observations["critic"].terms["terrain_scan"] = ObservationTermCfg(
            func=stairs_mdp.stair_observation,
            params={"kind": "terrain_scan", "critic": True, "sensor_name": "terrain_scan"},
            scale=2.0,
            clip=(-2.0, 2.0),
        )
        for name, kind in (
            ("wheel_clearance", "wheel_clearance"),
            ("foot_contact", "foot_contact"),
            ("foot_air_time", "foot_air_time"),
            ("foot_contact_forces", "foot_contact_forces"),
        ):
            sensor_name = "wheel_height_scan" if kind == "wheel_clearance" else "feet"
            self.observations["critic"].terms[name] = ObservationTermCfg(
                func=stairs_mdp.stair_observation,
                params={"kind": kind, "critic": True, "sensor_name": sensor_name},
                clip=(-10.0, 10.0),
            )

        self.events["reset_base"].params["pose_range"] = {
            "x": (-0.20, 0.20),
            "y": (-0.25, 0.25),
            "z": (0.0, 0.015),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-0.08, 0.08),
        }
        self.events["reset_base"].params["velocity_range"] = {
            axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.events["reset_joints"].params["shoulder_offset_range"] = (-0.04, 0.04)
        self.events["physics_material"].params["ranges"] = (0.6, 1.3)
        del self.events["push_robot"]

        for drop in (
            "track_lin_vel_xy_exp",
            "track_lin_vel_xy_exp_2",
            "track_lin_vel_xy_exp_3",
            "lin_vel_z_l2",
            "flat_ground_airborne",
            "ang_vel_xy_l2",
            "flat_orientation_l2",
            "base_height_l2",
            "joint_deviation_shoulder",
            "joint_mirror",
            "zero_command_wheel_action",
        ):
            self.rewards.pop(drop, None)

        self.rewards["track_ang_vel_z_exp"].weight = 0.5
        self.rewards["dof_acc_l2"].weight = -1.5e-7
        self.rewards["action_rate_l2"].weight = -0.015
        self.rewards.update(
            # 1. Velocity, strict +x climb progress & lane centering
            track_horiz_vel_coarse=RewardTermCfg(func=stairs_mdp.track_horiz_vel_exp, weight=2.0, params={"std": 0.40}),
            track_horiz_vel_tight=RewardTermCfg(func=stairs_mdp.track_horiz_vel_exp, weight=1.0, params={"std": 0.18}),
            forward_stair_progress=RewardTermCfg(func=stairs_mdp.forward_stair_progress, weight=2.5),
            stair_climb_progress=RewardTermCfg(
                func=stairs_mdp.StairClimbProgress,
                weight=2.0,
                params={"stair_start_dx": 1.30, "stair_end_dx": 6.00, "stair_bonus": 2.5},
            ),
            lane_and_heading=RewardTermCfg(func=stairs_mdp.lane_and_heading_hold, weight=1.0),
            lane_deviation_l2=RewardTermCfg(func=stairs_mdp.lane_deviation_l2, weight=-1.5),
            # 2. Simultaneous two-foot lift/bunny-hop & anti-riser-scrape
            sync_foot_contact=RewardTermCfg(func=stairs_mdp.sync_foot_contact_penalty, weight=-2.0),
            bilateral_leg_symmetry=RewardTermCfg(func=stairs_mdp.bilateral_leg_symmetry, weight=-1.5),
            stair_jump_clearance=RewardTermCfg(func=stairs_mdp.stair_jump_clearance, weight=2.5),
            riser_impact_l2=RewardTermCfg(func=stairs_mdp.riser_horizontal_impact_l2, weight=-0.4),
            # 3. Torso roll/pitch lock (0 rad) & smooth landing around base_z = 0.269 m
            pitch_flat_exp=RewardTermCfg(func=stairs_mdp.pitch_flat_exp, weight=1.2, params={"sharpness": 25.0}),
            pitch_gravity_l2=RewardTermCfg(func=stairs_mdp.pitch_gravity_l2, weight=-20.0),
            roll_gravity_l2=RewardTermCfg(func=stairs_mdp.roll_gravity_l2, weight=-8.0),
            ang_vel_pitch_l2=RewardTermCfg(func=mdp.reward, weight=-0.6, params={"kind": "ang_vel_axis_l2", "axis": 1}),
            ang_vel_roll_l2=RewardTermCfg(func=mdp.reward, weight=-0.1, params={"kind": "ang_vel_axis_l2", "axis": 0}),
            air_wheel_speed_match=RewardTermCfg(func=stairs_mdp.air_wheel_speed_match_l2, weight=-0.5),
            terrain_envelope_height=RewardTermCfg(
                func=stairs_mdp.terrain_envelope_height_l2,
                weight=-6.0,
                params={"target_height": NOMINAL_BASE_HEIGHT},
            ),
            excessive_vz_l2=RewardTermCfg(func=stairs_mdp.excessive_vertical_speed_l2, weight=-0.5),
            termination=RewardTermCfg(func=mdp.reward, weight=-20.0, params={"kind": "termination"}),
        )

        # Only severe tip-over terminates episodes; base_link and leg_link contacts are soft-penalized
        # (base_contact=-4.0, undesired_contacts=-1.0), and all 4 rolling casters are penalty-free.
        self.terminations["bad_orientation"] = TerminationTermCfg(
            func=stairs_mdp.bad_orientation, params={"min_cos_tilt": 0.55}
        )

        self.curriculum = {
            "stairs_levels": CurriculumTermCfg(
                func=stairs_mdp.stairs_terrain_levels,
                params={"promote_dx": 4.8, "demote_dx": 2.0},
            )
        }

        self.metrics.update(
            pitch_abs_deg=MetricsTermCfg(func=stairs_mdp.metric_pitch_deg),
            pitch_rate_deg_s=MetricsTermCfg(func=stairs_mdp.metric_pitch_rate_deg_s),
            both_airborne_frac=MetricsTermCfg(func=stairs_mdp.metric_sync_air_fraction),
            climbed_dx_m=MetricsTermCfg(func=stairs_mdp.metric_climbed_dx),
        )

        self.viewer.distance = 1.75
        self.viewer.elevation = -22.0
        self.viewer.azimuth = 135.0


class FlamingoLightStairsBlindEnvCfg(FlamingoLightStairsEnvCfg):
    """Sim-to-Real blind stair climbing: 69-dim (3x23) proprioceptive Actor + 71-dim privileged Critic."""

    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs=num_envs, play=play)

        # Actor is strictly proprioceptive (3-step history, no terrain_scan); Critic keeps full terrain_scan.
        self.observations["policy"].terms.pop("terrain_scan", None)

        self.commands["base_velocity"] = stairs_mdp.StairVelocityCommandCfg(
            lin_vel_x=(0.0, 0.62),
            climb_lin_vel_x=(0.40, 0.62),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.35, 0.35),
            rel_standing_envs=0.0 if play else 0.06,
            rel_straight_envs=1.0 if play else 0.88,
            initial_phase_time=1.2,
            ramp_rate=1.0,
            resampling_time_range=(1e9, 1e9),
            sensor_bias=not play,
            wheel_error_velocity_thresholds=(0.1, 0.15),
            wheel_error_moving_anchor=True,
        )

        self.events["physics_material"].params["ranges"] = (0.5, 1.3)
        if not play:
            self.events["push_robot"] = EventTermCfg(
                func=native.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(8.0, 12.0),
                params={"velocity_range": {"x": (-0.20, 0.20), "y": (-0.15, 0.15)}},
            )

        self.rewards["stair_jump_clearance"] = RewardTermCfg(
            func=stairs_mdp.stair_jump_clearance,
            weight=3.0,
            params={"require_forward_vel": False, "max_ahead_idx": 15},
        )
        self.rewards["riser_impact_l2"] = RewardTermCfg(
            func=stairs_mdp.riser_horizontal_impact_l2,
            weight=-0.25,
            params={"force_threshold_n": 18.0},
        )
        self.rewards["flat_airborne"] = RewardTermCfg(
            func=stairs_mdp.flat_airborne_penalty,
            weight=-1.5,
            params={"max_ahead_idx": 15},
        )
        from .contact_lift import configure_contact_lift

        configure_contact_lift(self)


def set_stair_levels(
    cfg: FlamingoLightStairsEnvCfg,
    levels: int,
    max_height: float,
    min_height: float | None = None,
) -> None:
    """Resize the riser curriculum to ``levels`` rows from ``min_height`` (default existing) to ``max_height``."""
    generator = cfg.scene.terrain.terrain_generator
    generator.num_rows = levels
    for sub_terrain in generator.sub_terrains.values():
        lo = sub_terrain.step_height_range[0] if min_height is None else float(min_height)
        sub_terrain.step_height_range = (lo, max_height)
    if "riser_contact_lift" in cfg.rewards:
        cfg.rewards["riser_contact_lift"].params["lift_m"] = max_height


def set_stair_tread_range(cfg: FlamingoLightStairsEnvCfg, tread_min: float, tread_max: float) -> None:
    """Override the tread (step_width) range across all sub-terrains and expand runway/cols if needed."""
    generator = cfg.scene.terrain.terrain_generator
    max_steps = 0
    approach = 3.0
    if tread_min < tread_max:
        generator.num_cols = max(generator.num_cols, 4)
    for sub in generator.sub_terrains.values():
        sub.step_width_range = (tread_min, tread_max)
        max_steps = max(max_steps, sub.num_steps)
        approach = max(approach, sub.approach_length)
    needed_x = max(11.0, approach + max_steps * tread_max + 3.0)
    generator.size = (needed_x, generator.size[1])
    spawn_x = next(iter(generator.sub_terrains.values())).spawn_x
    if "stairs_levels" in cfg.curriculum:
        cfg.curriculum["stairs_levels"].params["promote_dx"] = round(
            (approach - spawn_x) + max_steps * tread_min, 2
        )
    if "stair_climb_progress" in cfg.rewards:
        cfg.rewards["stair_climb_progress"].params["stair_end_dx"] = round(
            (approach - spawn_x) + max_steps * tread_max + 0.6, 2
        )


def set_stair_num_steps(cfg: FlamingoLightStairsEnvCfg, num_steps: int) -> None:
    """Set the number of continuous steps (e.g. 10 for training, 78 for continuous-stair eval)."""
    generator = cfg.scene.terrain.terrain_generator
    max_tread = 0.40
    min_tread = 0.34
    approach = 3.0
    spawn_x = 1.6
    for sub in generator.sub_terrains.values():
        sub.num_steps = num_steps
        max_tread = max(max_tread, sub.step_width_range[1])
        min_tread = min(min_tread, sub.step_width_range[0])
        approach = max(approach, sub.approach_length)
        spawn_x = sub.spawn_x
    needed_x = max(11.0, approach + num_steps * max_tread + 3.0)
    generator.size = (needed_x, generator.size[1])
    if "stairs_levels" in cfg.curriculum:
        cfg.curriculum["stairs_levels"].params["promote_dx"] = round(
            (approach - spawn_x) + num_steps * min_tread, 2
        )
    if "stair_climb_progress" in cfg.rewards:
        cfg.rewards["stair_climb_progress"].params["stair_end_dx"] = round(
            (approach - spawn_x) + num_steps * max_tread + 0.6, 2
        )


def make_stairs_env_cfg(num_envs: int = 1024, play: bool = False) -> FlamingoLightStairsEnvCfg:
    return FlamingoLightStairsEnvCfg(num_envs=num_envs, play=play)


def make_stairs_blind_env_cfg(num_envs: int = 1024, play: bool = False) -> FlamingoLightStairsBlindEnvCfg:
    return FlamingoLightStairsBlindEnvCfg(num_envs=num_envs, play=play)
