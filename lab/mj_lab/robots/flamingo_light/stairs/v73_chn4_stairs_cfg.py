"""TRAINING_SIM: Flamingo Light v7.3 bilateral bunny-hop stairs + flat mix calibrated to real CHN4 SysID.

Combines:
1. Proven v7.3 bilateral jump stair-climbing rewards & curriculum (FlamingoLightStairsRealV73FlatFixEnvCfg):
   - Riser-contact triggered two-foot lift (require_both=True), ProgressiveJumpClearance,
     StairLanding (weight 8.0), bilateral symmetry, upright pitch/roll lock, and upright
     caster-free flat approach / top-landing.
   - Stair height curriculum calibrated to real CHN4 proven jump envelope (5..19 cm, 8 levels).
2. Exact real CHN4 actuator physics & DR identified from run_20261215_012830 (wheel) & 144731 (19 jumps):
   - Shoulder: kp=81.5 (DR 75..94), kd=1.12 (DR 0.95..1.55), stall=35 Nm,
     4-quadrant BLDC Back-EMF slope=1.65 (DR 0.80..2.20), armature=0.040 (DR 0.018..0.052),
     frictionloss=2.0 (DR 0.3..3.5), damping=0.45 (DR 0.10..0.80).
   - Wheel: kd=0.84 (DR 0.70..1.39), frictionloss=0.15 (DR 0..0.28), damping=0.042 (DR 0..0.08).
   - Pipeline delay: 0..15 ms DR (0..3 substeps, centered on measured ~5 ms = 1 substep).
   - Mass/Inertia: randomize_mass_and_inertia_v9 (+2.5..+4.8 kg -> 7.7..10.0 kg, play 8.73 kg), CoM +-2 cm.
3. flat_s2-grade standstill & braking stability (FlatBrakeVelocityCommand, strong standstill stillness/oscillation).
4. Hardware contract: 69-dim blind Actor, 71-dim Critic, BrakedShoulderAction [-0.77, +0.07],
   flamingo_light_v73.xml (matches sim2sim default.yaml).
"""

from __future__ import annotations

import torch
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg

from ..backups.stairs.real_v73_cfg import (
    FlamingoLightFlatRealV73FlatFixEnvCfg,
    FlamingoLightStairsRealV73FlatFixEnvCfg,
    _is_moving_cmd,
)
from ..backups.stairs.stairs_env_cfg import (
    set_stair_levels,
    set_stair_num_steps,
    set_stair_tread_range,
)
from ..backups.stairs.stairs_mdp import _scan_hit_z, _step_ahead_height
from ..common import mdp
from ..common.robot_cfg import DEFAULT_SHOULDER_Q, NOMINAL_BASE_HEIGHT, SHOULDER_JOINTS
from .stair_cfg import (
    FlatBrakeVelocityCommandCfg,
    WHEEL_EFFORT,
    make_v73_actions,
    make_v73_robot_cfg,
    randomize_mass_and_inertia_v9,
    randomize_motors_v73,
    shoulder_trip,
    zero_command_oscillation_l2,
    zero_command_stillness_exp,
)

__all__ = [
    "FlamingoV73Chn4FlatEnvCfg",
    "FlamingoV73Chn4StairsEnvCfg",
    "make_v73_chn4_stairs_mix_cfgs",
]


def _apply_chn4_sysid_common(
    cfg,
    *,
    play: bool,
    is_stairs: bool,
    shoulder_kp: float = 81.5,
    shoulder_kd: float = 1.12,
    shoulder_effort: float = 35.0,
    shoulder_armature: float = 0.040,
    shoulder_back_emf_slope: float = 1.65,
    wheel_kd: float = 0.84,
    wheel_effort: float = WHEEL_EFFORT,
    delay_min_lag: int = 0,
    delay_max_lag: int = 3,
    with_nose_pins: bool = False,
) -> None:
    """Apply real CHN4 SysID robot physics, DR, and flat_s2 standstill polish."""
    cfg.scene.entities["robot"] = make_v73_robot_cfg(
        shoulder_kp=shoulder_kp,
        shoulder_kd=shoulder_kd,
        shoulder_effort=shoulder_effort,
        wheel_kd=wheel_kd,
        wheel_effort=wheel_effort,
        decimation=cfg.decimation,
        with_nose_pins=with_nose_pins,
        shoulder_armature=shoulder_armature,
        shoulder_back_emf_slope=shoulder_back_emf_slope,
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
    )
    cfg.actions = make_v73_actions()
    cfg.terminations["shoulder_pos_limit"].func = shoulder_trip

    # Real CHN4 mass, CoM, contact friction, motor gains/Back-EMF, 0..15 ms delay, and joint drag/inertia DR.
    cfg.events["physics_material"] = EventTermCfg(
        func=dr.geom_friction,
        mode="startup",
        params={"ranges": ((0.45, 1.30) if is_stairs else (0.40, 1.30)) if not play else (0.90, 0.90)},
    )
    cfg.events["base_mass_and_inertia"] = EventTermCfg(
        func=randomize_mass_and_inertia_v9,
        mode="startup",
        params={
            # Real CHN4 robot is ~8.73 kg (+3.5 kg over 5.23 kg URDF; DR 7.7..10.0 kg).
            "mass_add_range": (2.5, 4.8) if not play else (3.5, 3.5),
            "link_mass_scale_range": (0.88, 1.12) if not play else (1.0, 1.0),
            "inertia_scale_range": (0.88, 1.12) if not play else (1.0, 1.0),
        },
    )
    cfg.events["add_base_com"] = EventTermCfg(
        func=dr.body_ipos,
        mode="startup",
        params={
            "ranges": (-0.02, 0.02) if not play else (0.0, 0.0),
            "operation": "add",
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
        },
    )
    cfg.events["randomize_motors"] = EventTermCfg(
        func=randomize_motors_v73,
        mode="reset",
        params={
            "sh_kp_range": (0.92, 1.15) if not play else (1.0, 1.0),
            "sh_kd_range": (0.85, 1.38) if not play else (1.0, 1.0),
            "wh_kd_range": (0.83, 1.65) if not play else (1.0, 1.0),
            "sh_emf_range": (0.80, 2.20) if not play else (shoulder_back_emf_slope, shoulder_back_emf_slope),
            "min_lag": delay_min_lag if not play else min(1, delay_max_lag),
            "max_lag": delay_max_lag if not play else min(1, delay_max_lag),
        },
    )
    cfg.events["wheel_frictionloss"] = EventTermCfg(
        func=dr.joint_friction,
        mode="startup",
        params={
            "ranges": (0.0, 0.28) if not play else (0.15, 0.15),
            "operation": "abs",
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
        },
    )
    cfg.events["wheel_damping"] = EventTermCfg(
        func=dr.joint_damping,
        mode="startup",
        params={
            "ranges": (0.0, 0.08) if not play else (0.042, 0.042),
            "operation": "abs",
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
        },
    )
    cfg.events["shoulder_armature"] = EventTermCfg(
        func=dr.joint_armature,
        mode="startup",
        params={
            "ranges": (0.018, 0.052) if not play else (shoulder_armature, shoulder_armature),
            "operation": "abs",
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_shoulder_joint"),
        },
    )
    cfg.events["shoulder_frictionloss"] = EventTermCfg(
        func=dr.joint_friction,
        mode="startup",
        params={
            "ranges": (0.3, 3.5) if not play else (2.0, 2.0),
            "operation": "abs",
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_shoulder_joint"),
        },
    )
    cfg.events["shoulder_damping"] = EventTermCfg(
        func=dr.joint_damping,
        mode="startup",
        params={
            "ranges": (0.10, 0.80) if not play else (0.45, 0.45),
            "operation": "abs",
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_shoulder_joint"),
        },
    )

    # Standstill calm hold (active ONLY when cmd == [0, 0, 0] so climbing remains completely free).
    cfg.rewards["zero_command_position_drift"] = RewardTermCfg(
        func=mdp.reward,
        weight=2.0 if not is_stairs else 1.8,
        params={"kind": "zero_command_position_drift"},
    )
    cfg.rewards["zero_command_heading_drift"] = RewardTermCfg(
        func=mdp.reward,
        weight=1.5 if not is_stairs else 1.4,
        params={"kind": "zero_command_heading_drift"},
    )
    cfg.rewards["zero_command_stillness"] = RewardTermCfg(
        func=zero_command_stillness_exp,
        weight=2.5 if not is_stairs else 2.0,
        params={"default_sh": DEFAULT_SHOULDER_Q, "track_shoulder": True},
    )
    cfg.rewards["zero_command_oscillation"] = RewardTermCfg(
        func=zero_command_oscillation_l2,
        weight=-3.0 if not is_stairs else -2.5,
    )
    cfg.rewards["shoulder_limit_penalty"].weight = -4.5


class FlamingoV73Chn4FlatEnvCfg(FlamingoLightFlatRealV73FlatFixEnvCfg):
    """Flat driving + braking + rock-solid standstill on real CHN4 SysID physics (69/71 obs)."""

    def __init__(self, num_envs: int = 1024, play: bool = False, **hw_kwargs):
        super().__init__(num_envs=num_envs, play=play)
        _apply_chn4_sysid_common(self, play=play, is_stairs=False, **hw_kwargs)

        self.commands["base_velocity"] = FlatBrakeVelocityCommandCfg(
            lin_vel_x=(-0.55, 0.60),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-1.20, 1.20),
            rel_standing_envs=0.25,
            rel_straight_envs=0.20,
            low_speed_prob=0.28,
            low_speed_range=(0.06, 0.22),
            initial_phase_time=1.2,
            ramp_rate=1.0,
            resampling_time_range=(4.0, 7.0),
            sensor_bias=not play,
            wheel_error_velocity_thresholds=(0.1, 0.15),
            wheel_error_moving_anchor=True,
        )
        self.rewards["track_ang_vel_z_exp_tight"] = RewardTermCfg(
            func=mdp.reward, weight=0.8, params={"kind": "track_ang_vel_z_exp", "std": 0.12},
        )
        self.rewards["ang_vel_xy_l2"].weight = -0.45
        self.rewards["action_rate_l2"].weight = -0.040
        # Strong flat termination penalty blocks shoulder_pos_limit suicide while keeping stair exploration free.
        self.rewards["termination"].weight = -200.0


def _is_far_flat_zone(env) -> torch.Tensor:
    """True on flat approach (>0.35 m before 1st riser) & flat top landings; False during pre-riser crouch & stairs."""
    _, hit_z = _scan_hit_z(env, "terrain_scan")
    under_z = hit_z.reshape(env.num_envs, 2, 16)[:, :, :4].amin(dim=(1, 2))
    elevated = (under_z - env.scene.env_origins[:, 2]) > 0.02
    # idx=11 is +0.35 m ahead of base_link (~0.6 s before riser contact at 0.45 m/s), giving full crouch room.
    near_first_riser = _step_ahead_height(env, max_ahead_idx=11) > 0.012
    on_treads = _step_ahead_height(env, max_ahead_idx=14) > 0.012
    return ~(near_first_riser | (elevated & on_treads))


def stair_flat_zone_caster_contact(env, force_threshold: float = 1.0) -> torch.Tensor:
    touching = mdp.contacts(env, "casters") > force_threshold
    pen = (0.7 * touching.any(dim=1).float() + 0.3 * touching.float().mean(dim=1)) * mdp.upright(env)
    return torch.where(_is_moving_cmd(env) & _is_far_flat_zone(env), pen, torch.zeros_like(pen))


def stair_flat_zone_standing_posture(env) -> torch.Tensor:
    d, up = mdp.data(env), mdp.upright(env)
    joint_names = env.scene["robot"].joint_names
    sh_ids = [joint_names.index(n) for n in SHOULDER_JOINTS]
    sh_err = (d.joint_pos[:, sh_ids] - DEFAULT_SHOULDER_Q).abs().sum(dim=1)
    _, hit_z = _scan_hit_z(env, "terrain_scan")
    under_z = hit_z.reshape(env.num_envs, 2, 16)[:, :, :4].mean(dim=(1, 2))
    h_err_sq = (((d.root_link_pos_w[:, 2] - under_z) - NOMINAL_BASE_HEIGHT) / 0.10).square()
    pen = (0.6 * sh_err + 0.8 * h_err_sq) * up
    return torch.where(_is_moving_cmd(env) & _is_far_flat_zone(env), pen, torch.zeros_like(pen))


class FlamingoV73Chn4StairsEnvCfg(FlamingoLightStairsRealV73FlatFixEnvCfg):
    """v7.3 bilateral bunny-hop stair climbing on real CHN4 SysID physics (4..18 cm, 69/71 obs)."""

    def __init__(
        self,
        num_envs: int = 3072,
        play: bool = False,
        *,
        num_steps: int = 10,
        stair_levels: int = 8,
        stair_min_height: float = 0.04,
        stair_max_height: float = 0.18,
        stair_tread_min: float = 0.28,
        stair_tread_max: float = 0.38,
        stair_max_init_level: int = 2,
        **hw_kwargs,
    ):
        super().__init__(num_envs=num_envs, play=play)
        _apply_chn4_sysid_common(self, play=play, is_stairs=True, **hw_kwargs)

        # From-scratch discovery weights (v7.2 bootstrap + v7.3 progressive clearance & landing):
        # Stage-4 FlatFix weights (lift=3.0, jclr=1.5, hard tilt=34.4 deg, +10cm posture lock) deadlock
        # from scratch because the untrained policy nose-plants into the 1st riser before discovering hops.
        self.rewards["riser_contact_lift"].weight = 18.0
        self.rewards["stair_jump_clearance"].weight = 5.0
        self.rewards["stair_landing"].weight = 10.0
        self.rewards["moving_caster_contact"] = RewardTermCfg(
            func=stair_flat_zone_caster_contact, weight=-5.0,
        )
        self.rewards["moving_flat_posture"] = RewardTermCfg(
            func=stair_flat_zone_standing_posture, weight=-1.5,
        )
        # Keep excessive_tilt soft barrier at 28.6 deg (weight -4.0), relax hard kill on stairs to ~49.5 deg
        # during from-scratch discovery so bumping the first 4 cm step doesn't terminate before lifting.
        self.terminations["bad_orientation"].params["min_cos_tilt"] = 0.65

        set_stair_num_steps(self, num_steps)
        set_stair_levels(self, stair_levels, stair_max_height, min_height=stair_min_height)
        set_stair_tread_range(self, stair_tread_min, stair_tread_max)
        self.scene.terrain.max_init_terrain_level = stair_max_init_level
        self.curriculum["stairs_levels"].params.update(
            require_landing=True,
            promotion_landings=min(3, num_steps),
            challenge_stride=8,
            challenge_min_height=min(0.14, stair_max_height - 0.02),
        )


def make_v73_chn4_stairs_mix_cfgs(
    num_envs: int = 4096,
    flat_fraction: float = 0.25,
    play: bool = False,
    *,
    num_steps: int = 10,
    stair_levels: int = 8,
    stair_min_height: float = 0.04,
    stair_max_height: float = 0.18,
    stair_tread_min: float = 0.28,
    stair_tread_max: float = 0.38,
    stair_max_init_level: int = 2,
    **hw_kwargs,
) -> dict:
    """Split num_envs into CHN4-SysID v7.3 bunny-hop stairs (75%) and flat driving/standstill (25%)."""
    flat = round(num_envs * flat_fraction)
    if not 0 < flat < num_envs:
        raise ValueError(f"flat_fraction must leave >=1 env in each task, got {flat}/{num_envs}")
    return {
        "stairs": FlamingoV73Chn4StairsEnvCfg(
            num_envs=num_envs - flat,
            play=play,
            num_steps=num_steps,
            stair_levels=stair_levels,
            stair_min_height=stair_min_height,
            stair_max_height=stair_max_height,
            stair_tread_min=stair_tread_min,
            stair_tread_max=stair_tread_max,
            stair_max_init_level=stair_max_init_level,
            **hw_kwargs,
        ),
        "flat": FlamingoV73Chn4FlatEnvCfg(
            num_envs=flat,
            play=play,
            **hw_kwargs,
        ),
    }
