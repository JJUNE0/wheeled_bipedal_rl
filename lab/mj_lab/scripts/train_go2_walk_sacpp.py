"""TRAINING_SIM: Train Unitree Go2 rear-leg bipedal walking (vx, wz) + sit/stand with SAC++ on mjlab."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'assets').is_dir() and (p / 'lab/mj_lab').is_dir())
SACPP_ROOT = REPO_ROOT / "lab/common/sacpp"
for _p in (str(REPO_ROOT / "lab"), str(REPO_ROOT), str(SACPP_ROOT)):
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
        ("env_name", "mjlab:go2_bipedal_walk"),
        ("exp_name", "go2_bipedal_walk"),
        ("project", "go2_bipedal_walk_sacpp"),
        ("gamma", "0.99"),
        ("num_steps", "5"),
        ("num_envs", "2048"),
        ("buffer_size", "1221"),
        ("batch_size", "8192"),
        ("num_updates", "4"),
        ("total_timesteps", "25000"),
        ("eval_interval", "2500"),
        ("save_interval", "2500"),
        ("sacppmh_target_entropy_per_dim", "-0.19049937876961914"),
        ("sacppmh_replay_obs_host", "0"),
    ]
    out = list(argv)
    for flag, val in defaults:
        if not _has_flag(out[1:], flag):
            out.extend([f"--{flag}", val])
    return out


def main():
    sys.argv = _inject_defaults(sys.argv)
    from sacpp.core.trainer import train
    from sacpp.algorithms import ALGORITHMS

    train(ALGORITHMS["sacpp"])


if __name__ == "__main__":
    main()
