"""TRAINING_SIM: single risers from 5 to 20 cm with caster-supported sequential wheel placement."""

import torch

from mjlab.managers import CurriculumTermCfg, MetricsTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply

from ...common import mdp
from ...common.robot_cfg import CASTERS, WHEEL_RADIUS, WHEELS, robot_cfg
from ..flat_env_cfg import contact_sensor
from . import stairs_mdp
from .stairs_env_cfg import FlamingoLightStairsEnvCfg

MIN_RISER = 0.05
MAX_RISER = 0.20
RISER_LEVELS = 7
HIGH_RISER = 0.125
EDGE_X = 0.23
DEFAULT_SHOULDER = -0.05


def riser_height(env):
    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator
    low, high = next(iter(generator.sub_terrains.values())).step_height_range
    return low + terrain.terrain_levels.float() * ((high - low) / max(generator.num_rows - 1, 1))


def advance_riser(env, env_ids):
    """Promote after a full clear and retain low risers as harder rows become available."""
    terrain = env.scene.terrain
    progress = env.reward_manager.get_term_cfg("caster_step_progress").func
    level = terrain.terrain_levels[env_ids]
    cleared = progress.cleared[env_ids]
    # Failed first-wheel landings occasionally return an environment to an easier row.
    demote = (~progress.first_landed[env_ids] & ~cleared
              & (torch.rand_like(level, dtype=torch.float32) < 0.12))
    level = (level + cleared.long() - demote.long()).clamp(0, RISER_LEVELS - 1)

    # Pair the terrain assignment so each height sees both initial swing sides.
    group = (env_ids // 2) % 8
    phase = env.common_step_counter // 175
    easy = ((env_ids // 16) + phase) % 3
    focus = 3 + ((env_ids // 16) + phase) % 2
    upper = torch.where(env_ids.remainder(4) < 2, 5, 6)
    if env.common_step_counter < 1000:
        upper = focus
    level = torch.where(group < 2, easy, level)
    level = torch.where((group >= 2) & (group < 5), focus, level)
    level = torch.where((group >= 5) & (group < 7), upper, level)
    terrain.terrain_levels[env_ids] = level
    terrain.env_origins[env_ids] = terrain.terrain_origins[level, terrain.terrain_types[env_ids]]
    levels = terrain.terrain_levels
    return {"mean_riser_cm": riser_height(env).mean() * 100,
            "max_riser_cm": riser_height(env).max() * 100,
            "top_level_fraction": (levels == RISER_LEVELS - 1).float().mean()}


def edge_distance(env):
    return EDGE_X - (mdp.data(env).root_link_pos_w[:, 0] - env.scene.env_origins[:, 0])


def step_hint(env):
    return (edge_distance(env) / 0.3).clamp(-1.0, 1.0).unsqueeze(-1)


def step_phase(env):
    ids = torch.arange(env.num_envs, device=env.device) % 2
    manager = getattr(env, "reward_manager", None)
    if manager is None:
        return torch.stack((2 * ids - 1, torch.zeros_like(ids)), dim=1).float()
    term = manager.get_term_cfg("caster_step_progress").func
    swing = torch.where(term.first_landed, 1 - ids, ids)
    return torch.stack((2 * swing - 1, term.first_landed.long()), dim=1).float()


def reset_default_joints(env, env_ids):
    robot = env.scene["robot"]
    robot.write_joint_state_to_sim(
        robot.data.default_joint_pos[env_ids], robot.data.default_joint_vel[env_ids], env_ids=env_ids
    )


def staged_driving(env):
    """Slow the approach at tall risers until the first wheel can reach the tread."""
    distance = edge_distance(env)
    progress = env.reward_manager.get_term_cfg("caster_step_progress").func
    tall_approach = (riser_height(env) >= HIGH_RISER - 1e-5) & (distance <= 0.20) & ~progress.first_landed
    swing_clear = progress.peak.gather(1, progress.order[:, None]).squeeze(1)
    target = torch.where(distance > 0.20, 0.20, 0.10)
    target = torch.where(tall_approach & (swing_clear < 0.65), 0.025, target)
    vx = mdp.data(env).root_link_lin_vel_w[:, 0]
    return -(vx - target).square()


def flat_shoulders(env):
    """Hold the default shoulder pose during the flat approach and exit."""
    distance = edge_distance(env)
    joint_pos = mdp.data(env).joint_pos[:, env.scene["robot"].find_joints(".*_shoulder_joint")[0]]
    return (joint_pos - DEFAULT_SHOULDER).square().sum(dim=1) * ((distance > 0.20) | (distance < -0.22))


def step_posture(env):
    roll, pitch, _ = euler_xyz_from_quat(mdp.data(env).root_link_quat_w)
    return (roll.abs() - 0.30).clamp_min(0.0).square() + (pitch.abs() - 0.42).clamp_min(0.0).square()


class CasterStepProgress:
    """Credit new supported clearance, first sustained tread contact and step completion once."""

    def __init__(self, cfg, env):
        robot = env.scene["robot"]
        self.wheel_ids = [robot.body_names.index(name) for name in WHEELS]
        self.caster_ids = [robot.body_names.index(name) for name in CASTERS]
        self.order = torch.arange(env.num_envs, device=env.device) % 2
        self.peak = torch.zeros((env.num_envs, 2), device=env.device)
        self.reach_peak = torch.zeros_like(self.peak)
        self.unload_peak = torch.zeros_like(self.peak)
        self.high_lift_peak = torch.zeros_like(self.peak)
        self.supported_lift = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.both_unloaded = torch.zeros_like(self.order)
        self.contact_count = torch.zeros_like(self.peak, dtype=torch.long)
        self.support_window = torch.zeros_like(self.contact_count)
        self.qualified_wheels = torch.zeros_like(self.peak, dtype=torch.bool)
        self.first_landed = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.second_landed = torch.zeros_like(self.first_landed)
        self.cleared = torch.zeros_like(self.first_landed)
        self.caster_fz = torch.zeros(env.num_envs, device=env.device)
        self.supported = torch.zeros_like(self.first_landed)
        self.axis = torch.tensor([0.0, 0.0, 1.0], device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.peak[ids] = 0
        self.reach_peak[ids] = 0
        self.unload_peak[ids] = 0
        self.high_lift_peak[ids] = 0
        self.supported_lift[ids] = False
        self.both_unloaded[ids] = 0
        self.contact_count[ids] = 0
        self.support_window[ids] = 0
        self.qualified_wheels[ids] = False
        self.first_landed[ids] = False
        self.second_landed[ids] = False
        self.cleared[ids] = False
        self.caster_fz[ids] = 0
        self.supported[ids] = False

    def __call__(self, env):
        data = mdp.data(env)
        origins = env.scene.env_origins
        wheels = data.body_link_pos_w[:, self.wheel_ids]
        axle = quat_apply(data.body_link_quat_w[:, self.wheel_ids], self.axis.expand_as(wheels))
        centers = wheels + 0.015 * axle - origins[:, None]
        extent = WHEEL_RADIUS * (1 - axle.square()).clamp_min(0.0).sqrt() + 0.023 * axle.abs()
        bottom = centers[..., 2] - extent[..., 2]
        front = centers[..., 0] + extent[..., 0]
        # MuJoCo netforce reports the force exerted by the primary body on
        # its counterpart. Negate it to get the upward reaction on the robot.
        caster_z = (-env.scene["casters"].data.force[..., 2]).clamp_min(0.0).sum(dim=1)
        wheel_z = -env.scene["feet"].data.force[..., 2]
        self.caster_fz.copy_(caster_z)
        up = data.projected_gravity_b[:, 2] < -0.65

        height = riser_height(env)[:, None]
        second_phase = self.first_landed.clone()
        swing = torch.where(second_phase, 1 - self.order, self.order)
        active = (torch.arange(2, device=env.device) == swing[:, None]) & ~self.cleared[:, None]
        near = (front >= EDGE_X - 0.14) & (centers[..., 0] <= EDGE_X + 0.06)
        stance = (wheel_z.flip(dims=(1,)) >= 5.0) & up[:, None]
        # Once the first wheel lands, require it to support the second lift from the tread.
        tread_geometry = (centers[..., 0] >= EDGE_X + 0.012) & ((bottom - height).abs() < 0.012)
        stance &= (~self.first_landed[:, None] | tread_geometry.flip(dims=(1,)))
        swing_ok = active & near & stance & (wheel_z < 2.0)
        assisted = swing_ok & (caster_z[:, None] >= 5.0)
        self.supported.copy_(assisted.any(dim=1))
        self.supported_lift.copy_((assisted & (bottom >= 0.006)).any(dim=1))

        clearance = (bottom / height).clamp(0.0, 1.0)
        gain = torch.where(swing_ok, (clearance - self.peak).clamp_min(0.0), 0.0)
        self.peak.add_(gain)
        reach = ((centers[..., 0] - EDGE_X + 0.09) / 0.105).clamp(0.0, 1.0) * clearance
        reach_gain = torch.where(swing_ok, (reach - self.reach_peak).clamp_min(0.0), 0.0)
        self.reach_peak.add_(reach_gain)

        # At high risers, shape unloading and the first few centimeters of lift.
        # The opposite wheel and caster must both carry load during this shaping.
        supported_high = (
            (height >= HIGH_RISER - 1e-5) & ~second_phase[:, None] & active & near & stance
            & (caster_z[:, None] >= 5.0)
        )
        unloaded_fraction = (1.0 - wheel_z / 24.0).clamp(0.0, 1.0)
        unload_gain = torch.where(
            supported_high, (unloaded_fraction - self.unload_peak).clamp_min(0.0), 0.0
        )
        self.unload_peak.add_(unload_gain)
        early_lift = 0.45 * (bottom / 0.035).clamp(0.0, 1.0) + 0.55 * clearance
        high_lift_gain = torch.where(
            supported_high & (wheel_z < 6.0),
            (early_lift - self.high_lift_peak).clamp_min(0.0),
            0.0,
        )
        self.high_lift_peak.add_(high_lift_gain)

        # A brief sensor dropout is allowed between unloading and verified tread contact.
        any_wheel_loaded = (wheel_z >= 2.0).any(dim=1)
        self.both_unloaded.copy_(torch.where(any_wheel_loaded, 0, self.both_unloaded + 1))
        recent = (self.support_window - 1).clamp_min(0)
        recent = torch.where(swing_ok & (bottom >= 0.004), round(0.65 / env.step_dt), recent)
        self.support_window.copy_(torch.where(self.both_unloaded[:, None] < 3, recent, 0))

        tread = tread_geometry & (wheel_z >= 5.0) & up[:, None]
        self.contact_count.copy_(torch.where(tread, self.contact_count + 1, 0))
        landed = self.contact_count >= 4
        qualified_landing = landed & active & stance & (self.support_window > 0) & ~self.qualified_wheels
        new_landing = qualified_landing.any(dim=1)
        pay_first = new_landing & ~self.first_landed
        pay_second = new_landing & second_phase
        self.first_landed.logical_or_(pay_first)
        self.second_landed.logical_or_(pay_second)

        caster_dx = data.body_link_pos_w[:, self.caster_ids, 0] - origins[:, None, 0]
        self.qualified_wheels.logical_or_(qualified_landing)
        completed = (landed.all(dim=1) & self.qualified_wheels.all(dim=1)
                     & (caster_dx.amin(dim=1) >= EDGE_X + 0.02) & ~self.cleared)
        self.cleared.logical_or_(completed)
        lift_reward = (gain * (0.42 + 0.18 * assisted.float())).sum(dim=1)
        lift_reward += (0.12 * unload_gain + 0.65 * high_lift_gain).sum(dim=1)
        event_reward = 1.4 * pay_first.float() + pay_second.float() + 2.0 * completed.float()
        reach_weight = torch.where(second_phase, 0.70, 0.35)
        return (lift_reward + reach_weight * reach_gain.sum(dim=1) + event_reward) / env.step_dt


def phase_metric(env, name):
    term = env.reward_manager.get_term_cfg("caster_step_progress").func
    return getattr(term, name).float()


def body_hit(env):
    return mdp.illegal_contact(env, "base", 8.0) | mdp.illegal_contact(env, "legs", 12.0)


class FlamingoCasterStepEnvCfg(FlamingoLightStairsEnvCfg):
    def __init__(self, num_envs=1024, play=False, fixed_height=None):
        super().__init__(num_envs=num_envs, play=play)
        self.episode_length_s = 7.0
        generator = self.scene.terrain.terrain_generator
        generator.num_rows = RISER_LEVELS if fixed_height is None else 1
        generator.num_cols = 1
        generator.size = (3.5, 1.6)
        generator.curriculum = fixed_height is None
        generator.difficulty_range = (0.0, 1.0)
        self.scene.terrain.max_init_terrain_level = 3 if fixed_height is None else 0
        generator.sub_terrains = {
            "single_riser": stairs_mdp.BoxLinearStairsTerrainCfg(
                proportion=1.0,
                step_height_range=(MIN_RISER, MAX_RISER) if fixed_height is None else (fixed_height, fixed_height),
                step_width_range=(0.4, 0.4), num_steps=1, approach_length=1.30,
                spawn_x=1.30 - EDGE_X,
            ),
        }
        self.curriculum = {"riser_height": CurriculumTermCfg(func=advance_riser)} if fixed_height is None else {}
        self.scene.entities["robot"] = robot_cfg(default_shoulder_q=DEFAULT_SHOULDER)
        self.scene.entities["robot"].init_state.pos = (0.0, 0.0, 0.15)
        self.scene.sensors = tuple(self.scene.sensors) + (contact_sensor("casters", CASTERS),)
        self.events["reset_base"].params["pose_range"].update(x=(-0.04, 0.07), y=(-0.025, 0.025))
        self.events["reset_joints"].func = reset_default_joints
        self.events["reset_joints"].params = {}
        self.events["base_mass_and_inertia"].params.update(
            mass_add_range=(2.7693243, 2.7693243), inertia_scale_range=(1.0, 1.0)
        )
        self.events.pop("add_base_com")
        command = self.commands["base_velocity"]
        command.lin_vel_x = (0.20, 0.20)
        command.initial_phase_time = 0.20
        command.sensor_bias = False

        for name in ("policy", "critic"):
            self.observations[name].terms["step_hint"] = ObservationTermCfg(func=step_hint)
            self.observations[name].terms["step_phase"] = ObservationTermCfg(func=step_phase)
        keep = {"action_rate_l2", "dof_torques_l2", "ang_vel_roll_l2", "ang_vel_pitch_l2",
                "termination", "base_contact", "undesired_contacts", "lane_deviation_l2"}
        self.rewards = {name: cfg for name, cfg in self.rewards.items() if name in keep}
        self.rewards["ang_vel_pitch_l2"].weight = -0.025
        self.rewards["ang_vel_roll_l2"].weight = -0.025
        self.rewards["termination"].weight = -12.0
        self.rewards.update(
            staged_driving=RewardTermCfg(func=staged_driving, weight=0.7),
            flat_shoulders=RewardTermCfg(func=flat_shoulders, weight=-1.0),
            step_posture=RewardTermCfg(func=step_posture, weight=-1.0),
            caster_step_progress=RewardTermCfg(func=CasterStepProgress, weight=1.0),
        )
        self.terminations["body_hit"] = TerminationTermCfg(func=body_hit)
        self.metrics.update({
            metric: MetricsTermCfg(func=phase_metric, params={"name": metric})
            for metric in ("caster_fz", "supported", "supported_lift", "first_landed", "second_landed", "cleared")
        })
