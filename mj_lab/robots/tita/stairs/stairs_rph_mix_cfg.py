"""TRAINING_SIM: blind stairs and flat roll/pitch/height trained by one FlashSAC learner.

The two tasks run as separate mjlab scenes. Each keeps its own rewards,
terminations, commands, events and curriculum; the learner sees their batches
concatenated (``mj_lab.flash_sac.MixedFlashSACEnv``). Both expose the
``stairs_blind_pose`` contract: Actor 38, Critic 86, stair action gains.
"""

from ..roll_pitch_height.flat_env_roll_pitch_height_cfg import TitaFlatRollPitchHeightEnvCfg
from .stairs_env_cfg import TitaStairsBlindPoseEnvCfg

STAIR_CRITIC_TERMS = ("terrain_scan", "wheel_clearance", "foot_contact", "foot_air_time", "foot_contact_forces")
STAIR_SENSORS = ("terrain_scan", "wheel_height_scan")


class TitaRollPitchHeightStairCriticEnvCfg(TitaFlatRollPitchHeightEnvCfg):
    """Flat roll/pitch/height task with the stairs_blind_pose observation and action contract.

    Rewards, commands, terminations and events are the roll/pitch/height ones.
    The critic appends the stair critic terms, measured on the plane by the
    same sensors. Action gains follow the stair policy, so one actor output
    means the same joint targets in both tasks.
    """

    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs, play)
        stairs = TitaStairsBlindPoseEnvCfg(num_envs=num_envs, play=play)
        self.scene.sensors = tuple(self.scene.sensors) + tuple(
            sensor for sensor in stairs.scene.sensors if sensor.name in STAIR_SENSORS)
        for name in STAIR_CRITIC_TERMS:
            self.observations["critic"].terms[name] = stairs.observations["critic"].terms[name]
        self.action_gain_negative = stairs.action_gain_negative
        self.action_gain_positive = stairs.action_gain_positive


def make_stairs_rph_mix_cfgs(num_envs: int, rph_fraction: float, play: bool = False) -> dict:
    """Split num_envs into the stairs scene (first) and the roll/pitch/height scene."""
    rph = round(num_envs * rph_fraction)
    if not 0 < rph < num_envs:
        raise ValueError("rph_fraction must leave at least one env in each task")
    return {"stairs": TitaStairsBlindPoseEnvCfg(num_envs=num_envs - rph, play=play),
            "rph": TitaRollPitchHeightStairCriticEnvCfg(num_envs=rph, play=play)}
