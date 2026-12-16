"""TRAINING_SIM: Train Unitree Go2 bipedal walk + sit/stand with FlashSAC on mjlab for SAC++ vs FlashSAC vs PPO comparison."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'assets').is_dir() and (p / 'lab/mj_lab').is_dir())
FLASH_SAC_DIR = REPO_ROOT / "lab/mj_lab/flash_sac"
for _p in (str(REPO_ROOT / "lab"), str(REPO_ROOT), str(FLASH_SAC_DIR), str(FLASH_SAC_DIR / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _PortableFlashSACActor(nn.Module):
    """ONNX-portable deterministic FlashSAC actor (obs -> tanh(mean) in [-1, 1])."""

    def __init__(self, actor: nn.Module):
        super().__init__()
        self.actor = actor

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        x = self.actor.embedder(observations, training=False)
        for block in self.actor.encoder:
            x = block(x, training=False)
        norm = self.actor.post_norm
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + norm.eps) * norm.weight
        mean = torch.nn.functional.linear(x, self.actor.predictor.mean_w.w.weight, self.actor.predictor.mean_bias)
        return mean.tanh()


def export_flashsac_onnx(agent, n_obs: int, out_path: Path) -> None:
    import copy

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_actor = getattr(agent._actor, "network", agent._actor)
    if hasattr(raw_actor, "_orig_mod"):
        raw_actor = raw_actor._orig_mod
    actor_cpu = copy.deepcopy(raw_actor).to("cpu").eval()
    mod = _PortableFlashSACActor(actor_cpu).eval()
    dummy = torch.zeros(1, n_obs, dtype=torch.float32)
    torch.onnx.export(
        mod,
        (dummy,),
        str(out_path),
        input_names=["nn_input0"],
        output_names=["nn_output"],
        dynamic_axes={"nn_input0": {0: "batch"}, "nn_output": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save_dir", type=Path, default=REPO_ROOT / "lab/mj_lab/logs/flashsac/go2_bipedal_walk")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=50000, help="Vector steps (1024 x 50000 = 51.2M frames, matching SAC++)")
    parser.add_argument("--buffer_size", type=int, default=2000000)
    parser.add_argument("--min_buffer", type=int, default=100000)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--updates_per_step", type=float, default=2.0)
    parser.add_argument("--n_step", type=int, default=3)
    parser.add_argument("--eval_interval", type=int, default=5000)
    parser.add_argument("--save_interval", type=int, default=5000)
    parser.add_argument("--log_every", type=int, default=200)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--compile", action="store_true", default=False)
    args = parser.parse_args()

    from mj_lab.flash_sac import TitaFlashSACEnv, runtime
    runtime.setup_imports(use_compile=args.compile)

    from flash_rl.agents.flashSAC.agent import FlashSACConfig
    from mjlab.envs import ManagerBasedRlEnv
    from mj_lab.robots.go2.walk_env_cfg import Go2BipedalWalkEnvCfg
    from mj_lab.robots.go2.walk_eval import append_eval_record, evaluate_go2_walk_policy

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = Go2BipedalWalkEnvCfg(num_envs=args.num_envs, play=False)
    cfg.seed = args.seed
    raw = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        unit_gains = tuple(1.0 for _ in range(12))
        env = TitaFlashSACEnv(raw, action_gain_negative=unit_gains, action_gain_positive=unit_gains)

        # Select GPU/CPU buffer placement cleanly for T4 15GB VRAM.
        args.buffer_device = None
        runtime.select_buffer_device(args, env)

        runner_cfg = runtime.load_default_runner_cfg()
        agent_kwargs = asdict(runner_cfg.agent)
        update_steps = max(1, int(args.steps * args.updates_per_step))
        agent_kwargs.update(
            seed=args.seed,
            device_type=args.device,
            buffer_max_length=args.buffer_size,
            buffer_min_length=args.min_buffer,
            buffer_device_type=args.buffer_device or args.device,
            sample_batch_size=args.batch_size,
            learning_rate_warmup_step=int(runner_cfg.agent.learning_rate_warmup_rate * update_steps),
            learning_rate_decay_step=int(runner_cfg.agent.learning_rate_decay_rate * update_steps),
            n_step=args.n_step,
            use_compile=args.compile,
            use_amp=args.amp and args.device.startswith("cuda"),
            temp_target_sigma=0.20,
        )
        agent_cfg = FlashSACConfig(**agent_kwargs)
        agent = runtime.make_agent(env, agent_cfg)

        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        eval_jsonl = out_dir / "eval_curve.jsonl"

        obs = env.reset()
        budget, updates = 0.0, 0
        t0 = time.perf_counter()

        def _det_policy(policy_obs: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                raw_actor = getattr(agent._actor, "network", agent._actor)
                if hasattr(raw_actor, "_orig_mod"):
                    raw_actor = raw_actor._orig_mod
                x = raw_actor.embedder(policy_obs, training=False)
                for block in raw_actor.encoder:
                    x = block(x, training=False)
                norm = raw_actor.post_norm
                x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + norm.eps) * norm.weight
                mean = torch.nn.functional.linear(x, raw_actor.predictor.mean_w.w.weight, raw_actor.predictor.mean_bias)
                return mean.tanh()

        for step in range(1, args.steps + 1):
            if updates > 0 or agent.can_start_training():
                actions = agent.sample_actions(step, {"next_observation": obs}, training=True)
            else:
                actions = torch.rand(env.num_envs, env.action_dim, device=env.device) * 2.0 - 1.0
            actions = torch.as_tensor(actions, device=env.device).clamp(-1.0, 1.0)
            next_obs, replay_next, reward, terminated, truncated, _ = env.step(actions)
            agent.process_transition({
                "observation": obs,
                "action": actions,
                "next_observation": replay_next,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
            })
            obs = next_obs

            if agent.can_start_training():
                budget += args.updates_per_step
                while budget + 1e-9 >= 1.0:
                    latest = agent.update()
                    if not all(math.isfinite(float(v)) for v in latest.values()):
                        raise RuntimeError(f"Non-finite FlashSAC metrics at step {step}: {latest}")
                    updates += 1
                    budget -= 1.0

            if step % args.log_every == 0 or step == args.steps:
                elapsed = time.perf_counter() - t0
                frames = step * args.num_envs
                sps = step / max(elapsed, 1e-6)
                print(
                    f"[FlashSAC GO2] step={step}/{args.steps} frames={frames:,} "
                    f"sps={sps:.2f} wall={elapsed/60:.1f}m rew={float(reward.mean()):.4f} updates={updates}",
                    flush=True,
                )

            if args.eval_interval > 0 and (step % args.eval_interval == 0 or step == args.steps):
                ev = evaluate_go2_walk_policy(raw, _det_policy)
                elapsed = time.perf_counter() - t0
                frames = step * args.num_envs
                rec = {"algo": "FlashSAC", "step": step, "frames": frames, "wall_s": round(elapsed, 1), **ev}
                append_eval_record(eval_jsonl, rec)
                print(
                    f"[EVAL FLASHSAC] step={step} frames={frames:,} wall={elapsed/60:.1f}m "
                    f"return={ev['eval_return']:.2f} ep_len={ev['eval_ep_len']:.1f}/1000 "
                    f"ready={ev['eval_ready_rate']*100:.1f}% vx_err={ev['eval_vx_err']:.3f}m/s "
                    f"wz_err={ev['eval_wz_err']:.3f}rad/s single={ev['eval_single_sup']*100:.1f}% "
                    f"swing_h={ev['eval_swing_h']*100:.1f}cm sit_land={ev['eval_sit_land_rate']*100:.1f}% "
                    f"survive={ev['eval_survive_rate']*100:.1f}%",
                    flush=True,
                )
                # Reset training rollout cleanly after in-place eval
                obs = env.reset()

            if args.save_interval > 0 and (step % args.save_interval == 0 or step == args.steps):
                ckpt_path = out_dir / f"model_{step}"
                agent.save(str(ckpt_path))
                export_flashsac_onnx(agent, env.actor_obs_dim, ckpt_path / "policy.onnx")
                print(f"[FlashSAC] Saved {ckpt_path} + policy.onnx", flush=True)

        final_dir = out_dir / "model_final"
        agent.save(str(final_dir))
        export_flashsac_onnx(agent, env.actor_obs_dim, final_dir / "policy.onnx")
        print(f"[FLASHSAC COMPLETE] Saved final model + ONNX in {final_dir}", flush=True)
    finally:
        raw.close()


if __name__ == "__main__":
    main()
