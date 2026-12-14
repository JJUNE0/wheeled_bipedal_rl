"""TRAINING_SIM: 80% blind stairs + 20% flat driving mixed environment for SAC++.

Both scenes expose the identical observation & action contract (Actor 23,
Critic 71, Action 4) with roll=0, pitch=0, and nominal base height 0.269 m.
Each scene keeps its own terrain, rewards, terminations, commands, and
curriculum; MixedMjLabEnv concatenates them along the env axis so SAC++'s
per-env replay buffer naturally maintains the exact 80/20 sampling ratio.
"""

from ..flat_env_cfg import FlamingoLightFlatEnvCfg
from .stairs_env_cfg import FlamingoLightStairsBlindEnvCfg

STAIR_CRITIC_TERMS = ("terrain_scan", "wheel_clearance", "foot_contact", "foot_air_time", "foot_contact_forces")
STAIR_SENSORS = ("terrain_scan", "wheel_height_scan")


class FlamingoLightFlatStairCriticEnvCfg(FlamingoLightFlatEnvCfg):
    """Flat driving task with the blind-stairs Critic sensor & observation contract."""

    def __init__(self, num_envs: int = 1024, play: bool = False):
        super().__init__(num_envs=num_envs, play=play)
        stairs = FlamingoLightStairsBlindEnvCfg(num_envs=num_envs, play=play)
        self.scene.sensors = tuple(self.scene.sensors) + tuple(
            sensor for sensor in stairs.scene.sensors if sensor.name in STAIR_SENSORS
        )
        for name in STAIR_CRITIC_TERMS:
            self.observations["critic"].terms[name] = stairs.observations["critic"].terms[name]


def make_stairs_flat_mix_cfgs(
    num_envs: int,
    flat_fraction: float = 0.2,
    play: bool = False,
) -> dict:
    """Split num_envs into stairs (default 80%, primary) and flat driving (default 20%)."""
    flat = round(num_envs * flat_fraction)
    if not 0 < flat < num_envs:
        raise ValueError(f"flat_fraction must leave >=1 env in each task, got flat={flat} / num_envs={num_envs}")
    return {
        "stairs": FlamingoLightStairsBlindEnvCfg(num_envs=num_envs - flat, play=play),
        "flat": FlamingoLightFlatStairCriticEnvCfg(num_envs=flat, play=play),
    }
