"""TRAINING_SIM: Flamingo Light v7.3 blind multi-step caster-stair task."""

from .stair_cfg import (
    FlamingoFlatEnvCfg,
    FlamingoStairEnvCfg,
    configure_stair_terrain,
    make_stair_mix_cfgs,
)

__all__ = [
    "FlamingoFlatEnvCfg",
    "FlamingoStairEnvCfg",
    "configure_stair_terrain",
    "make_stair_mix_cfgs",
]
