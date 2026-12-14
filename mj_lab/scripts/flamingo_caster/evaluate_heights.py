"""Evaluate the frozen actor and normalization under fixed 8 kg and fixed riser heights."""
import argparse
import csv
from pathlib import Path
import random

import numpy as np
import torch
import warp

from mj_lab.robots.flamingo_light.backups.stairs.caster_step_cfg import FlamingoCasterStepEnvCfg
from sacpp.envs.mjlab_env import MjLabEnv
from sacpp.networks.actors import ReportActor
from sacpp.utils.normalization import EmpiricalNormalization


def evaluate(riser, seed, actor, normalizer, num_envs):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    cfg = FlamingoCasterStepEnvCfg(num_envs=num_envs, fixed_height=riser)
    cfg.seed = seed
    env = MjLabEnv(cfg, device="cuda:0", action_bounds=1.0)
    try:
        total_mass = env.raw.sim.model.body_mass[:, env.raw.scene["robot"].indexing.body_ids].sum(dim=1)
        print("TOTAL_MASS_KG", total_mass.min().item(), total_mass.max().item(), flush=True)
        assert torch.allclose(total_mass, torch.full_like(total_mass, 8.0), atol=1e-5, rtol=0)
        obs = env.reset(random_start_init=False)
        names = ("supported", "supported_lift", "first_landed", "second_landed", "cleared")
        active = torch.ones(num_envs, dtype=torch.bool, device="cuda")
        reached = {name: torch.zeros_like(active) for name in names}
        episode_returns = torch.zeros(num_envs, device="cuda")
        for _ in range(env.max_episode_steps):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                actions = actor(normalizer(obs, update=False))
            obs, rewards, dones, infos = env.step(actions.float())
            episode_returns += torch.where(active, rewards, 0.)
            for name in names:
                reached[name] |= active & infos["caster_step_metrics"][name]
            active &= ~dones.bool()
            if not active.any():
                break
        result = dict(riser_cm=round(riser * 100, 1), total_mass_kg=round(total_mass[0].item(), 5), seed=seed, episodes=num_envs)
        result.update({name: state.sum().item() for name, state in reached.items()})
        result["eval_return_mean"] = episode_returns.mean().item()
        print("RESULT", result, flush=True)
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print("VERSIONS", torch.__version__, warp.__version__, flush=True)
    torch.set_float32_matmul_precision("high")
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = data["actor_state_dict"]
    widths = tuple(value.shape[0] for key, value in state.items() if key.startswith("net.") and key.endswith(".weight"))
    n_obs = state["net.0.weight"].shape[1]
    n_act = state["fc_mu.weight"].shape[0]
    actor = ReportActor(n_obs, n_act, dims=widths, device="cuda:0")
    actor.load_state_dict(state)
    actor.eval()
    normalizer = EmpiricalNormalization(n_obs, "cuda:0")
    normalizer.load_state_dict(data["obs_normalizer_state"])
    normalizer.eval()
    with args.output.open("w", newline="") as file:
        writer = None
        for riser in (.05, .075, .10, .125, .15, .175, .20):
            row = evaluate(riser, 123, actor, normalizer, 192)
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            file.flush()


if __name__ == "__main__":
    main()
