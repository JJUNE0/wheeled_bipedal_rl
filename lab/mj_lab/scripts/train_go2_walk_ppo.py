"""TRAINING_SIM: Train Unitree Go2 bipedal walk + sit/stand with RSL-RL PPO on mjlab for SAC++ vs FlashSAC vs PPO comparison."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'assets').is_dir() and ((p / 'lab').is_dir() or (p / 'mj_lab').is_dir()))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def export_ppo_onnx(runner, n_obs: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_model = runner.alg.get_policy().as_onnx(verbose=False)
    onnx_model.to("cpu").eval()
    dummy = torch.zeros(1, n_obs, dtype=torch.float32)
    with torch.no_grad():
        out = onnx_model(dummy)
    assert out.shape == (1, 12), f"Unexpected PPO ONNX output shape: {tuple(out.shape)}"
    torch.onnx.export(
        onnx_model,
        (dummy,),
        str(out_path),
        export_params=True,
        input_names=["nn_input0"],
        output_names=["nn_output"],
        dynamic_axes={"nn_input0": {0: "batch"}, "nn_output": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save_dir", type=Path, default=REPO_ROOT / "mj_lab/logs/ppo/go2_bipedal_walk")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--num_steps_per_env", type=int, default=24)
    parser.add_argument(
        "--max_iterations",
        type=int,
        default=5100,
        help="4096 x 24 x 5100 = 501.4M frames (~10x SAC++/FlashSAC frame budget)",
    )
    parser.add_argument("--eval_every_iters", type=int, default=100, help="~9.8M frames per eval (also evals at 50, 200, 500)")
    parser.add_argument("--save_interval", type=int, default=250)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.velocity.config.go1.rl_cfg import unitree_go1_ppo_runner_cfg
    from mj_lab.robots.go2.walk_env_cfg import Go2BipedalWalkEnvCfg
    from mj_lab.robots.go2.walk_eval import append_eval_record, evaluate_go2_walk_policy

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = Go2BipedalWalkEnvCfg(num_envs=args.num_envs, play=False)
    cfg.auto_reset = True  # RSL-RL on-policy rollouts require auto_reset=True
    cfg.seed = args.seed

    raw = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        vec_env = RslRlVecEnvWrapper(raw, clip_actions=1.0)
        # Official unmodified mjlab Unitree Go1/G1 RSL-RL PPO configuration.
        runner_cfg = unitree_go1_ppo_runner_cfg()
        runner_cfg.seed = args.seed
        runner_cfg.num_steps_per_env = args.num_steps_per_env
        runner_cfg.max_iterations = args.max_iterations
        runner_cfg.obs_groups = {"actor": ("policy",), "critic": ("critic",)}
        runner_cfg.save_interval = args.save_interval
        runner_cfg.experiment_name = "go2_bipedal_walk_ppo_v2"
        runner_cfg.run_name = f"l4_dr3kg_30ms_s{args.seed}"
        runner_cfg.logger = "tensorboard"
        runner_cfg.clip_actions = 1.0
        runner_cfg.upload_model = False
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        eval_jsonl = out_dir / "eval_curve.jsonl"

        runner = MjlabOnPolicyRunner(vec_env, asdict(runner_cfg), log_dir=str(out_dir), device=args.device)
        frames_per_iter = args.num_envs * args.num_steps_per_env
        n_obs = int(raw.observation_manager.group_obs_dim["policy"][0])

        # Evaluate at matched frame milestones (~5M..~51M, ~100M, ~150M, ~206M, ..., ~501M)
        milestones = sorted({
            50, 100, 200, 300, 400, 520,
            1000, 1500, 2100,
            *range(2600, args.max_iterations + 1, 500),
            args.max_iterations,
        })
        milestones = [m for m in milestones if m <= args.max_iterations]

        t0 = time.perf_counter()
        done_iters = 0
        for target_iter in milestones:
            chunk = target_iter - done_iters
            if chunk > 0:
                runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=(done_iters == 0))
                done_iters = target_iter

            inf_policy = runner.get_inference_policy(device=args.device)

            def _det_policy(policy_obs: torch.Tensor) -> torch.Tensor:
                from tensordict import TensorDict

                td = TensorDict({"policy": policy_obs}, batch_size=[policy_obs.shape[0]], device=policy_obs.device)
                return inf_policy(td)

            with torch.inference_mode():
                ev = evaluate_go2_walk_policy(raw, _det_policy)
            elapsed = time.perf_counter() - t0
            frames = done_iters * frames_per_iter
            rec = {"algo": "PPO", "iter": done_iters, "frames": frames, "wall_s": round(elapsed, 1), **ev}
            append_eval_record(eval_jsonl, rec)
            print(
                f"[EVAL PPO] iter={done_iters}/{args.max_iterations} frames={frames:,} wall={elapsed/60:.1f}m "
                f"return={ev['eval_return']:.2f} ep_len={ev['eval_ep_len']:.1f}/1000 "
                f"ready={ev['eval_ready_rate']*100:.1f}% vx_err={ev['eval_vx_err']:.3f}m/s "
                f"wz_err={ev['eval_wz_err']:.3f}rad/s single={ev['eval_single_sup']*100:.1f}% "
                f"swing_h={ev['eval_swing_h']*100:.1f}cm sit_land={ev['eval_sit_land_rate']*100:.1f}% "
                f"survive={ev['eval_survive_rate']*100:.1f}%",
                flush=True,
            )
            # Reset env cleanly for next on-policy chunk
            with torch.inference_mode():
                raw.reset()
            if done_iters in (520, 1000, 2100, 3600, args.max_iterations):
                ckpt = out_dir / f"model_{done_iters}.pt"
                runner.save(str(ckpt))
                export_ppo_onnx(runner, n_obs, out_dir / f"policy_{done_iters}.onnx")
                print(f"[PPO] Saved {ckpt} + policy_{done_iters}.onnx", flush=True)

        export_ppo_onnx(runner, n_obs, out_dir / "policy_final.onnx")
        print(f"[PPO COMPLETE] Saved final PPO model + ONNX in {out_dir}", flush=True)
    finally:
        raw.close()


if __name__ == "__main__":
    main()
