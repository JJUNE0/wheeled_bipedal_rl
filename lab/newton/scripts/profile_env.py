"""Short native Newton rollout profile; no learner or physics settings are changed."""

import argparse
import cProfile
import io
import json
import pstats
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "lab"), str(ROOT), str(ROOT / "lab/common"), str(ROOT / "lab/common/sacpp")]

import torch
from flamingo_common.experiment import latest_checkpoint
from flamingo_common.vector_env import FlamingoVectorEnv
from sacpp.utils.deployment import load_policy


def run(args):
    torch.manual_seed(42)
    cfg = SimpleNamespace(
        env_name="newton:flamingo_chn4_flat",
        num_envs=args.num_envs,
        seed=42,
        domain_randomization=True,
        episode_seconds=18.0,
        action_bounds=1.0,
    )
    env = FlamingoVectorEnv(cfg)
    checkpoint = latest_checkpoint("newton")
    policy, _saved = load_policy(
        checkpoint, torch.device("cuda:0"), checkpoint_device="cpu"
    )
    durations = defaultdict(float)
    counts = defaultdict(int)
    active = False

    def wrap(obj, method, label):
        original = getattr(obj, method)

        def measured(*a, **kw):
            if not active:
                return original(*a, **kw)
            torch.cuda.synchronize()
            start = time.perf_counter()
            value = original(*a, **kw)
            torch.cuda.synchronize()
            durations[label] += time.perf_counter() - start
            counts[label] += 1
            return value

        setattr(obj, method, measured)

    p = env.physics
    for obj, method, label in [
        (p, "step", "physics_total"),
        (p.sim, "step", "solver_and_collision"),
        (p.robot, "write_data_to_sim", "write_control"),
        (p.robot, "update", "robot_update"),
        (p.sensor, "update", "sensor_update"),
        (env, "_observations", "observations"),
        (env, "_reset_ids", "reset"),
        (env.command, "advance", "commands"),
    ]:
        wrap(obj, method, label)
    try:
        env.set_eval_mode(True)
        obs = env.reset(random_start_init=False)
        totals = {}
        profiler = cProfile.Profile()
        for phase, steps in [
            ("warmup", args.warmup),
            ("baseline", args.steps),
            ("instrumented", args.steps),
        ]:
            active = phase == "instrumented"
            if active:
                profiler.enable()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(steps):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    action = policy(obs)
                obs, _, _, _ = env.step(action.float())
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if active:
                profiler.disable()
            totals[phase] = {
                "steps": steps,
                "seconds": elapsed,
                "ms_per_step": 1000 * elapsed / steps,
            }
            print(phase, totals[phase], flush=True)
        result = {
            "checkpoint": str(checkpoint),
            "num_envs": args.num_envs,
            "mode": "deterministic rollout only; no replay/gradient updates; synchronized instrumentation adds overhead",
            "totals": totals,
            "phases": {
                k: {"ms_per_policy_step": v * 1000 / args.steps, "calls": counts[k]}
                for k, v in durations.items()
            },
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        output = io.StringIO()
        pstats.Stats(profiler, stream=output).sort_stats("cumulative").print_stats(45)
        args.out.with_suffix(".txt").write_text(output.getvalue())
        print(json.dumps(result, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "lab/logs/checks/newton_rollout_profile.json"
    )
    run(parser.parse_args())
