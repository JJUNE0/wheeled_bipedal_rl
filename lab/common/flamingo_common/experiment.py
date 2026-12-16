"""Shared experiment paths; usable by monitoring tools without importing Torch."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOGS = ROOT / "lab/logs"
PROFILE = ROOT / "lab/configs/mjlab_flat_s2_training.json"
EXPERIMENT_NAME = "flat_s2_matched_critic75_v2"
PYTHONS = {
    "newton": "/home/cocel/IsaacLab3/.venv/bin/python",
    "physx": "/home/cocel/anaconda3/envs/env_isaaclab/bin/python",
}


def load_profile():
    return json.loads(PROFILE.read_text())


def run_directory(backend, seed=42):
    return LOGS / f"train_{backend}_seed{seed}"


def checkpoint_directory(backend, seed=42):
    return LOGS / "sacpp" / f"{backend}_flamingo_chn4_flat__{EXPERIMENT_NAME}__{seed}"


def latest_checkpoint(backend, seed=42):
    return max(
        checkpoint_directory(backend, seed).glob("*.pt"),
        key=lambda p: p.stat().st_mtime,
    )
