"""TRAINING_SIM: Train Unitree Go2 rear-leg bipedal standing with SAC++ on mjlab.

Default configuration (tuned for RTX 3090 / L4 24 GB VRAM):
- Task: mjlab:go2_bipedal_stand (quadruped hold -> physical rise -> stationary rear-leg stand)
- Robot: Unitree Go2 (15.21 kg, 12-DOF, hip/thigh kp=45 kd=1.2 effort=23.7 Nm,
  calf kp=80 kd=2.0 effort=45.43 Nm)
- Obs: 174-dim Actor (3-frame history x 58-dim proprioception + reference error)
  + 89-dim Privileged Critic (heading vel, height, whole-body COM offset, foot contacts/forces, torques)
- SAC++: 4096 envs, batch 16384, 4 updates/step, gamma=0.99, n_step=5,
  5M GPU replay (buffer_size=1221 per env, ~10.5 GB VRAM on 24 GB GPU).

Any CLI flag overrides the defaults below. Examples:
    python -m mj_lab.scripts.train_go2_sacpp --use_wandb --seed 42
    python -m mj_lab.scripts.train_go2_sacpp --total_timesteps 50000 --rise_time 2.5
    python -m mj_lab.scripts.train_go2_sacpp --no_compile --num_envs 256 --total_timesteps 200
"""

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
        ("env_name", "mjlab:go2_bipedal_stand"),
        ("exp_name", "go2_bipedal_stand"),
        ("project", "go2_bipedal_stand_sacpp"),
        ("gamma", "0.99"),
        ("num_steps", "5"),
        ("num_envs", "4096"),
        ("buffer_size", "1221"),
        ("batch_size", "16384"),
        ("num_updates", "4"),
        ("total_timesteps", "50000"),
        ("eval_interval", "2500"),
        ("save_interval", "2500"),
        ("sacppmh_target_entropy_per_dim", "-0.19049937876961914"),  # sigma=0.20
        ("sacppmh_replay_obs_host", "0"),
    ]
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
