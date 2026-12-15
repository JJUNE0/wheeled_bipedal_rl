"""TRAINING_SIM: perceptive TITA ascending stair-climbing task (0.6-0.8 m/s hop + pitch lock).

Key design elements:
- Unidirectional stair runway: 3.0m flat approach -> 9 solid steps (up to 16cm high,
  34-40cm tread) -> top flat landing, with 10-level difficulty curriculum (2cm -> 16cm).
- Initial standing phase (1.2s at zero command) on the flat approach pad, followed by
  smooth velocity ramp (1.0 m/s^2) into [0.6, 0.8] m/s forward climb.
- Yaw-aligned 3x19 raycast terrain scan in actor & critic (wheel tracks + centerline,
  robot collision geoms excluded via group filtering), plus per-wheel clearance sensor.
- Bilateral simultaneous bunny-hop rewards (contact sync, leg symmetry, step-triggered
  two-foot clearance, anti-riser-scrape) paired with torso pitch lock (sharp pitch exp,
  pitch L2, high pitch-rate damping, airborne wheel tangential speed matching, and
  smooth terrain-envelope relative height tracking).
"""

from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    MetricsTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.envs import mdp as native
from mjlab.sensor import (
    ObjRef,
    RayCastSensorCfg,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg

from ..common import mdp
from ..common.robot_cfg import WHEELS
from ..flat_env_cfg import TitaFlatEnvCfg
from . import stairs_mdp


def _zero_collision_margin(original_spec_fn):
    """Set robot collision geom margin=0 on a task-local MjSpec copy for box-box MULTICCD."""

    def build():
        spec = original_spec_fn()
        for geom in spec.geoms:
            if geom.contype or geom.conaffinity:
                geom.margin = 0.0
        return spec

    return build


class TitaStairsEnvCfg(TitaFlatEnvCfg):
    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs=num_envs, play=play)
        self.scene.entities["robot"].spec_fn = _zero_collision_margin(self.scene.entities["robot"].spec_fn)

        # Widen thigh (leg_2) and knee (leg_3) targets so PD has full 60 Nm takeoff
        # authority and ~22 cm vertical retraction stroke to clear 16 cm risers.
        self.action_gain_negative = (2.8, 2.8, 3.2, 6.0, 2.8, 2.8, 3.2, 6.0)
        self.action_gain_positive = (2.8, 2.8, 3.2, 6.0, 2.8, 2.8, 3.2, 6.0)
        self.preview_terrain_level = 5 if play else 2

        # Multi-box stair scenes need modest contact buffers for 5 robot collision geoms
        # while keeping 4096-env VRAM lean enough for a 10M GPU replay buffer on 24 GB.
        self.sim.nconmax = 64
        self.sim.njmax = 192
        self.sim.contact_sensor_maxmatch = 200
        self.episode_length_s = 14.0

        # Ascending stair runway grid: 10 curriculum levels (2 cm -> 16 cm step height),
        # mixing exact 40 cm treads and 34-40 cm treads so timing relies on terrain_scan.
        stair_generator = TerrainGeneratorCfg(
            seed=42,
            curriculum=True,
            size=(10.5, 3.6),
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
                    num_steps=9,
                    approach_length=3.0,
                    spawn_x=1.6,
                ),
                "stairs_34_40cm": stairs_mdp.BoxLinearStairsTerrainCfg(
                    proportion=0.5,
                    step_height_range=(0.02, 0.16),
                    step_width_range=(0.34, 0.40),
                    num_steps=9,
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

        # Perceptive sensors: yaw-aligned terrain profile + per-wheel vertical clearance.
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
            pattern=RingPatternCfg.single_ring(radius=0.03, num_samples=4),
            max_distance=1.5,
            reduction="min",
            exclude_parent_body=True,
            include_geom_groups=(0,),
        )
        for sensor in self.scene.sensors:
            sensor.history_length = self.decimation
        self.scene.sensors = tuple(self.scene.sensors) + (terrain_scan, wheel_height_scan)

        # Pure ascending command [0.6, 0.8] m/s after a 1.2s flat standing settle phase.
        velocity = self.commands["base_velocity"]
        velocity.lin_vel_x = (0.6, 0.8)
        velocity.lin_vel_y = (0.0, 0.0)
        velocity.ang_vel_z = (0.0, 0.0)
        velocity.rel_standing_envs = 0.0
        velocity.rel_straight_envs = 1.0
        velocity.initial_phase_time = 1.2
        velocity.ramp_rate = 1.0
        velocity.resampling_time_range = (1e9, 1e9)
        velocity.wheel_error_velocity_thresholds = (0.1, 0.15)
        velocity.wheel_error_moving_anchor = True

        # Actor & Critic observations: append 57-dim yaw-aligned terrain scan to policy;
        # give critic clean terrain scan plus wheel clearance and contact/air-time states.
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

        # Spawn facing +x up the staircase on the flat approach pad with zero initial velocity.
        self.events["reset_base"].params["pose_range"] = {
            "x": (-0.20, 0.20),
            "y": (-0.25, 0.25),
            "z": (0.0, 0.02),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-0.08, 0.08),
        }
        self.events["reset_base"].params["velocity_range"] = {
            axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.events["reset_joints"].params["position_range"] = (0.95, 1.05)
        self.events["physics_material"].params["ranges"] = (0.6, 1.3)
        del self.events["push_robot"]

        # Replace flat-ground rewards that fight jumping with hop + pitch-lock shaping.
        for drop in (
            "track_lin_vel_xy_exp",
            "track_lin_vel_xy_exp_2",
            "track_lin_vel_xy_exp_3",
            "lin_vel_z_l2",
            "ang_vel_xy_l2",
            "flat_orientation_l2",
            "base_height_l2",
            "joint_deviation_shoulder",
            "joint_mirror",
            "zero_command_wheel_action",
        ):
            self.rewards.pop(drop, None)

        self.rewards["joint_deviation_hip"].weight = -0.8
        self.rewards["dof_acc_l2"].weight = -1.5e-7
        self.rewards["action_rate_l2"].weight = -0.015
        self.rewards.update(
            # 1. Velocity & climb progress (including 1.2s initial standing hold)
            track_horiz_vel_coarse=RewardTermCfg(func=stairs_mdp.track_horiz_vel_exp, weight=2.0, params={"std": 0.40}),
            track_horiz_vel_tight=RewardTermCfg(func=stairs_mdp.track_horiz_vel_exp, weight=1.0, params={"std": 0.18}),
            forward_stair_progress=RewardTermCfg(func=stairs_mdp.forward_stair_progress, weight=1.5),
            lane_and_heading=RewardTermCfg(func=stairs_mdp.lane_and_heading_hold, weight=1.0),
            # 2. Simultaneous two-foot bunny-hop & anti-riser-scrape
            sync_foot_contact=RewardTermCfg(func=stairs_mdp.sync_foot_contact_penalty, weight=-2.0),
            bilateral_leg_symmetry=RewardTermCfg(func=stairs_mdp.bilateral_leg_symmetry, weight=-1.5),
            stair_jump_clearance=RewardTermCfg(func=stairs_mdp.stair_jump_clearance, weight=2.5),
            riser_impact_l2=RewardTermCfg(func=stairs_mdp.riser_horizontal_impact_l2, weight=-0.4),
            # 3. Torso pitch lock & smooth landing
            pitch_flat_exp=RewardTermCfg(func=stairs_mdp.pitch_flat_exp, weight=1.2, params={"sharpness": 25.0}),
            pitch_gravity_l2=RewardTermCfg(func=stairs_mdp.pitch_gravity_l2, weight=-20.0),
            roll_gravity_l2=RewardTermCfg(func=stairs_mdp.roll_gravity_l2, weight=-8.0),
            ang_vel_pitch_l2=RewardTermCfg(func=mdp.reward, weight=-0.6, params={"kind": "ang_vel_axis_l2", "axis": 1}),
            ang_vel_roll_l2=RewardTermCfg(func=mdp.reward, weight=-0.1, params={"kind": "ang_vel_axis_l2", "axis": 0}),
            air_wheel_speed_match=RewardTermCfg(func=stairs_mdp.air_wheel_speed_match_l2, weight=-0.5),
            terrain_envelope_height=RewardTermCfg(
                func=stairs_mdp.terrain_envelope_height_l2, weight=-6.0, params={"target_height": 0.37}
            ),
            excessive_vz_l2=RewardTermCfg(func=stairs_mdp.excessive_vertical_speed_l2, weight=-0.5),
            termination=RewardTermCfg(func=mdp.reward, weight=-20.0, params={"kind": "termination"}),
        )

        # Terminations: base touch, knee/shin strike on step nosing, or severe tip-over.
        self.terminations["knee_contact"] = TerminationTermCfg(
            func=mdp.illegal_contact, params={"sensor": "knees", "threshold": 1.0}
        )
        self.terminations["bad_orientation"] = TerminationTermCfg(
            func=stairs_mdp.bad_orientation, params={"min_cos_tilt": 0.55}
        )

        # Automatic 10-level stair riser curriculum (2 cm -> 16 cm).
        self.curriculum = {
            "stairs_levels": CurriculumTermCfg(
                func=stairs_mdp.stairs_terrain_levels,
                params={"promote_dx": 4.6, "demote_dx": 2.0},
            )
        }

        # Diagnostic metrics logged automatically to W&B / metrics.jsonl.
        self.metrics.update(
            pitch_abs_deg=MetricsTermCfg(func=stairs_mdp.metric_pitch_deg),
            pitch_rate_deg_s=MetricsTermCfg(func=stairs_mdp.metric_pitch_rate_deg_s),
            both_airborne_frac=MetricsTermCfg(func=stairs_mdp.metric_sync_air_fraction),
            climbed_dx_m=MetricsTermCfg(func=stairs_mdp.metric_climbed_dx),
        )

        # Side-3/4 viewer kept inside the 3.3 m stair lane (|dy| = 1.24 m < 1.65 m wall)
        # and elevated above upcoming 16 cm risers so the robot is never occluded.
        self.viewer.distance = 1.90
        self.viewer.elevation = -22.0
        self.viewer.azimuth = 135.0


def set_stair_levels(cfg: TitaStairsEnvCfg, levels: int, max_height: float) -> None:
    """Resize the riser curriculum to ``levels`` rows from the 2 cm floor to ``max_height``.

    Call after ``configure_contact_lift`` so its lift target follows the tallest riser.
    """
    generator = cfg.scene.terrain.terrain_generator
    generator.num_rows = levels
    for sub_terrain in generator.sub_terrains.values():
        sub_terrain.step_height_range = (sub_terrain.step_height_range[0], max_height)
    if "riser_contact_lift" in cfg.rewards:
        cfg.rewards["riser_contact_lift"].params["lift_m"] = max_height


def set_stair_pose_height_range(cfg: TitaStairsEnvCfg, low: float, high: float) -> None:
    """Sample the stair pose height goal per episode in [low, high] m above the stair envelope.

    The envelope height reward follows the same (ramped) command, so the observed goal
    stays equal to the rewarded one. The episode still starts at the nominal height.
    """
    pose = cfg.commands["base_pose"]
    pose.height_range = (low, high)
    pose.rel_nominal_envs = 0.0
    cfg.rewards["terrain_envelope_height"].params["command_name"] = "base_pose"


def make_stairs_env_cfg(num_envs: int = 1024, play: bool = False) -> TitaStairsEnvCfg:
    return TitaStairsEnvCfg(num_envs=num_envs, play=play)


class TitaStairsBlindEnvCfg(TitaStairsEnvCfg):
    """Sim-to-Real ready blind stair climbing: 35-dim native proprioceptive Actor + 83-dim privileged Critic."""

    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs=num_envs, play=play)

        # Remove exteroceptive terrain_scan from Actor so exported ONNX (35-dim) runs directly
        # on the physical TITA C++ controller (tita_controller) without external perception.
        self.observations["policy"].terms.pop("terrain_scan", None)

        # Sim-to-Real joystick command envelope: includes 0.0 m/s standing hold + [-0.6, +0.6] rad/s yaw
        # alignment while sampling [0.55, 0.85] m/s climb commands on moving episodes.
        self.commands["base_velocity"] = stairs_mdp.StairVelocityCommandCfg(
            lin_vel_x=(0.0, 0.85),
            climb_lin_vel_x=(0.55, 0.85),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.6, 0.6),
            rel_standing_envs=0.0 if play else 0.12,
            rel_straight_envs=1.0 if play else 0.70,
            initial_phase_time=1.2,
            ramp_rate=1.0,
            resampling_time_range=(1e9, 1e9),
            sensor_bias=not play,
            wheel_error_velocity_thresholds=(0.1, 0.15),
            wheel_error_moving_anchor=True,
        )

        # Sim-to-Real robustness: wider stair friction (0.5..1.3) and gentle mid-climb disturbance pushes.
        self.events["physics_material"].params["ranges"] = (0.5, 1.3)
        if not play:
            self.events["push_robot"] = EventTermCfg(
                func=native.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(8.0, 12.0),
                params={"velocity_range": {"x": (-0.25, 0.25), "y": (-0.20, 0.20)}},
            )

        # Tactile-reflex hop rewards: allow gentle riser touch to sense the step, reward vertical
        # hop clearance immediately after contact stall, and keep smooth wheel rolling on flat pads.
        self.rewards["stair_jump_clearance"] = RewardTermCfg(
            func=stairs_mdp.stair_jump_clearance,
            weight=3.0,
            params={"require_forward_vel": False},
        )
        self.rewards["riser_impact_l2"] = RewardTermCfg(
            func=stairs_mdp.riser_horizontal_impact_l2,
            weight=-0.25,
            params={"force_threshold_n": 45.0},
        )
        self.rewards["flat_airborne"] = RewardTermCfg(
            func=stairs_mdp.flat_airborne_penalty,
            weight=-1.5,
        )


def make_stairs_blind_env_cfg(num_envs: int = 1024, play: bool = False) -> TitaStairsBlindEnvCfg:
    return TitaStairsBlindEnvCfg(num_envs=num_envs, play=play)


class TitaStairsBlindPoseEnvCfg(TitaStairsBlindEnvCfg):
    """Blind stair climbing with the flat roll/pitch/height observation contract.

    Actor 38 = flat 35 + pose_commands. Critic 86 = roll/pitch/height critic 42
    + stair terrain/contact terms 44. The pose goal stays at zero roll/pitch and
    the stair-envelope target height, so the observed command matches the reward.
    """

    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs=num_envs, play=play)
        from ..roll_pitch_height.flat_env_roll_pitch_height_cfg import RollPitchHeightCommandCfg, pose_observation

        height = self.rewards["terrain_envelope_height"].params["target_height"]
        self.commands["base_pose"] = RollPitchHeightCommandCfg(
            roll_range=(0.0, 0.0), pitch_range=(0.0, 0.0), height_range=(height, height),
            nominal_height=height, rel_nominal_envs=1.0, resampling_time_range=(1e9, 1e9))

        def pose():
            return ObservationTermCfg(func=pose_observation, params={"kind": "pose_commands"}, scale=(1.0, 1.0, 1.0))

        self.observations["policy"].terms["pose_commands"] = pose()
        critic = self.observations["critic"].terms
        names = list(critic)
        split = names.index("terrain_scan")
        self.observations["critic"].terms = {
            **{name: critic[name] for name in names[:split]}, "pose_commands": pose(),
            **{name: critic[name] for name in names[split:]},
        }
