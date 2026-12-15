"""Real backend checks for shapes, finite rewards and pre-reset terminal observations."""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "lab/common", ROOT / "lab/common/sacpp"):
    sys.path.insert(0, str(p))
if not (
    ROOT / "assets/flamingo_light_v01_2_2/assets/mesh/left_shoulder_link_visual.STL"
).exists():
    os.environ.setdefault(
        "FLAMINGO_ASSET_DIR",
        "/home/cocel/Desktop/bjy/wheeled_bipedal_rl/assets/flamingo_light_v01_2_2",
    )
import torch


def main(args):
    torch.manual_seed(42)
    cfg = SimpleNamespace(
        env_name=args.backend + ":flamingo_chn4_flat",
        num_envs=64,
        seed=42,
        domain_randomization=args.dr,
        episode_seconds=0.32,
        action_bounds=1.0,
    )
    if args.backend == "mjlab":
        from sacpp.envs.mjlab_env import make_mjlab_env

        env = make_mjlab_env(cfg, "cuda:0")
    else:
        from flamingo_common.vector_env import FlamingoVectorEnv

        env = FlamingoVectorEnv(cfg, "cuda:0")
    try:
        if hasattr(env, "set_eval_mode"):
            env.set_eval_mode(True)
        if hasattr(env, "physics"):
            p = env.physics
            ids = torch.tensor([0], device="cuda:0")
            yaw = torch.tensor([1.2], device="cuda:0")
            p.reset(
                ids,
                p.default_q[ids],
                torch.zeros(1, 6, device="cuda:0"),
                yaw,
                torch.zeros(1, 2, device="cuda:0"),
            )
            expected = torch.tensor([[0.8253356, 0, 0, 0.5646425]], device="cuda:0")
            torch.testing.assert_close(
                p.data("root_link_quat_w")[ids], expected, atol=1e-4, rtol=1e-4
            )
            torch.testing.assert_close(
                env.data.heading_w[ids], yaw, atol=1e-4, rtol=1e-4
            )
        obs, critic = env.reset_with_critic_obs(random_start_init=False)
        initial = obs[0].tolist()
        initial_critic = critic[0].tolist()
        base = getattr(env, "raw", env)
        if hasattr(env, "physics"):
            gravity = env.data.projected_gravity_b
            assert (gravity[:, 2] < -0.999).all(), gravity
            quat = env.physics.data("root_link_quat_w")
            assert (quat[:, 1:3].abs() < 1e-4).all(), quat
        base.episode_length_buf[0] = env.max_episode_steps - 1
        if args.dr and hasattr(env, "push_timer"):
            env.push_timer.fill_(0.0)
        action = torch.zeros(64, 4, device="cuda:0")
        action[:, :2] = -0.45
        action[:, 2] = 0.25
        nxt, reward, done, info = env.step(action)
        assert tuple(nxt.shape) == (64, 69) and tuple(
            info["observations"]["critic"].shape
        ) == (64, 75)
        assert done[0] and info["time_outs"][0]
        raw = info["observations"]["raw"]["obs"]
        raw_c = info["observations"]["raw"]["critic_obs"]
        assert raw.data_ptr() != nxt.data_ptr()
        assert (raw[0] - nxt[0]).abs().max() > 0.01
        assert (raw_c[0] - info["observations"]["critic"][0]).abs().max() > 0.01
        for _ in range(7):
            nxt, reward, done, info = env.step(action)
            assert torch.isfinite(nxt).all() and torch.isfinite(reward).all()
        report = {
            "backend": args.backend,
            "dr": args.dr,
            "envs": 64,
            "actor": 69,
            "critic": 75,
            "timeout_terminal_preserved": True,
            "finite_rewards": True,
            "initial_actor": initial,
            "initial_critic": initial_critic,
        }
        if hasattr(env, "physics"):
            report["physics_stats"] = env.physics.physics_stats
        out = ROOT / "lab/logs/checks"
        out.mkdir(parents=True, exist_ok=True)
        (
            out / (args.backend + ("_dr" if args.dr else "_nominal") + ".json")
        ).write_text(json.dumps(report, indent=2) + "\n")
        print("CONTRACT PASS", args.backend, "DR", args.dr, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["mjlab", "newton", "physx"], required=True)
    p.add_argument("--dr", action="store_true")
    args = p.parse_args()
    try:
        main(args)
    except BaseException:
        if args.backend == "physx":
            import traceback

            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        raise
    if args.backend == "physx":
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
