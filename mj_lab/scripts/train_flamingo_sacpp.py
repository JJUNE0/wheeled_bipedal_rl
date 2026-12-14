"""TRAINING_SIM: Train Flamingo Light v01_2_2 stair climbing with SAC++ on mjlab.

Default configuration (tuned for GCP NVIDIA L4 24 GB VRAM):
- Task: mjlab:flamingo_stairs_mix (80% blind 10-step stairs + 20% flat driving)
- Robot: Flamingo Light v01_2_2 (5.23 kg, 4-DOF closed-loop 4-bar, base_z=0.269 m,
  shoulder kp=70 kd=2 effort=30 Nm, wheel kd=0.5 effort=17 Nm)
- Obs: Blind 23-dim Actor (no obs history, roll/pitch=0) + 71-dim Privileged Critic
- SAC++: 4096 envs, batch 16384, 4 updates/step, gamma=0.99, n_step=5,
  10M GPU replay (~7.9 GB VRAM on L4, no host RAM replay needed).

Any CLI flag overrides the defaults below. Examples:
    python -m mj_lab.scripts.train_flamingo_sacpp --use_wandb --seed 42
    python -m mj_lab.scripts.train_flamingo_sacpp --flat_fraction 0.2 --stair_tread_min 0.28 --stair_tread_max 0.36
    python -m mj_lab.scripts.train_flamingo_sacpp --no_compile --num_envs 256 --total_timesteps 200
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SACPP_ROOT = REPO_ROOT / "mj_lab" / "sacpp"
for _p in (str(REPO_ROOT), str(SACPP_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _has_flag(argv: list[str], name: str) -> bool:
    variants = {
        f"--{name}",
        f"--{name.replace('_', '-')}",
        f"--no_{name}",
        f"--no-{name.replace('_', '-')}",
    }
    return any(tok.partition("=")[0] in variants for tok in argv)


def _inject_defaults(argv: list[str]) -> list[str]:
    defaults = [
        ("env_name", "mjlab:flamingo_stairs_mix"),
        ("exp_name", "flamingo_stairs_mix"),
        ("flat_fraction", "0.2"),
        ("stair_num_steps", "10"),
        ("stair_levels", "10"),
        ("stair_max_height", "0.16"),
        ("stair_max_init_level", "2"),
        ("wheel_kd", "1.5"),
        ("gamma", "0.99"),
        ("num_steps", "5"),
        ("num_envs", "4096"),
        ("batch_size", "16384"),
        ("num_updates", "4"),
        ("total_timesteps", "100000"),
        ("eval_interval", "2500"),
        ("save_interval", "2500"),
        ("sacppmh_target_entropy_per_dim", "-0.19049937876961914"),  # sigma=0.20
        ("sacppmh_replay_obs_host", "0"),
    ]
    # The v7.3 tasks own their curriculum, init level, and measured gain defaults.
    v73_tasks = {
        "mjlab:flamingo_stairs_real_v73_mix",
        "mjlab:flamingo_stairs_real_v73_stage3_mix",
        "mjlab:flamingo_stairs_real_v73_flatfix_mix",
    }
    if any(token in v73_tasks or token.partition("=")[2] in v73_tasks for token in argv[1:]):
        task_defaults = {
            "exp_name", "flat_fraction", "stair_num_steps", "stair_levels", "stair_max_height",
            "stair_max_init_level", "wheel_kd", "total_timesteps", "eval_interval", "save_interval",
        }
        defaults = [(flag, value) for flag, value in defaults if flag not in task_defaults]
    out = list(argv)
    for flag, val in defaults:
        if not _has_flag(out[1:], flag):
            out.extend([f"--{flag}", val])
    return out


def main():
    sys.argv = _inject_defaults(sys.argv)
    from sacpp.core.trainer import train  # Sets thread/dynamo env before torch loads.
    from sacpp.algorithms import ALGORITHMS

    train(ALGORITHMS["sacpp"])


if __name__ == "__main__":
    main()
