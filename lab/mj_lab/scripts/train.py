"""TRAINING_SIM: train TITA with mjlab physics and the existing FlashSAC learner."""

from collections import deque
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import pickle
import random
import time

from mj_lab.flash_sac import MixedFlashSACEnv, TitaFlashSACEnv, runtime
from mj_lab.checkpoint import save_checkpoint, save_task_view
from mj_lab.robots.tita.common.robot_cfg import REPO_ROOT
from mj_lab.robots.tita.flat_env_cfg import TitaFlatEnvCfg
from mj_lab.robots.tita.roll_pitch_height.flat_env_roll_pitch_height_cfg import TitaFlatRollPitchHeightEnvCfg
from mj_lab.robots.tita.stairs.stairs_env_cfg import (
    TitaStairsBlindEnvCfg, TitaStairsBlindPoseEnvCfg, TitaStairsEnvCfg, set_stair_levels, set_stair_pose_height_range,
)
from mj_lab.robots.tita.stairs.stairs_rph_mix_cfg import make_stairs_rph_mix_cfgs
from train import build_parser


def _terrain_level_metrics(raw) -> dict[str, float]:
    terrain = getattr(raw.scene, "terrain", None)
    levels = getattr(terrain, "terrain_levels", None)
    if levels is None or levels.numel() == 0:
        return {}
    lv = levels.detach().float()
    max_row = max(int(getattr(terrain, "max_terrain_level", 1)) - 1, 1)
    p90 = float(lv.quantile(0.9))
    out = {
        "terrain/level_mean": float(lv.mean()),
        "terrain/level_p90": p90,
        "terrain/level_max": float(lv.max()),
        "terrain/at_max_level_frac": float((levels >= max_row).float().mean()),
    }
    gen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    subs = list(getattr(gen, "sub_terrains", {}).values()) if gen is not None else []
    if subs and hasattr(subs[0], "step_height_range"):
        lo, hi = subs[0].step_height_range
        out["terrain/step_height_mean_cm"] = (lo + (float(lv.mean()) / max_row) * (hi - lo)) * 100.0
        out["terrain/step_height_p90_cm"] = (lo + (p90 / max_row) * (hi - lo)) * 100.0
    return out


def main():
    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(task="flat_roll_pitch_height")
    parser.add_argument("--stair-contact-lift", action="store_true",
                        help="Train blind stair ascent at 0.55 m/s with contact-triggered wheel lift")
    parser.add_argument("--rph-fraction", type=float, default=0.1,
                        help="stairs_rph_mix: share of num_envs in the flat roll/pitch/height scene")
    parser.add_argument("--stair-max-init-level", type=int,
                        help="Stair tasks: initial terrain levels drawn from 0..N (default: task setting)")
    parser.add_argument("--stair-levels", type=int,
                        help="Stair tasks: curriculum rows (default 10); needs --stair-max-height")
    parser.add_argument("--stair-max-height", type=float, metavar="M",
                        help="Stair tasks: riser height of the last row (default 0.16 m); needs --stair-levels")
    parser.add_argument("--stair-pose-height", type=float, nargs=2, metavar=("LOW_M", "HIGH_M"),
                        help="stairs_blind_pose/stairs_rph_mix: per-episode height goal range above the stair envelope "
                             "(default: fixed 0.37 m)")
    args = parser.parse_args()
    if args.stair_pose_height is not None and (
            args.task not in ("stairs_blind_pose", "stairs_rph_mix") or args.resume
            or not 0.25 <= args.stair_pose_height[0] < args.stair_pose_height[1] <= 0.45):
        parser.error("--stair-pose-height needs stairs_blind_pose/stairs_rph_mix, a fresh run or --warm_start, "
                     "and 0.25 <= LOW < HIGH <= 0.45 m")
    if (args.stair_levels is None) != (args.stair_max_height is None) or args.stair_levels is not None and (
            not args.task.startswith("stairs") or args.resume or args.stair_levels < 2
            or not 0.02 < args.stair_max_height <= 0.30):
        parser.error("--stair-levels (>= 2) and --stair-max-height (0.02, 0.30] m go together on a fresh stair task or --warm_start")
    if args.stair_contact_lift and (args.task not in ("stairs_blind", "stairs_blind_pose", "stairs_rph_mix") or args.resume):
        parser.error("--stair-contact-lift needs --task stairs_blind[_pose]/stairs_rph_mix and a fresh run or --warm_start")
    if args.task == "stairs_rph_mix" and (args.resume or not 0 < args.rph_fraction < 1):
        parser.error("stairs_rph_mix needs 0 < --rph-fraction < 1 and a fresh run or --warm_start")
    if args.stair_max_init_level is not None and (
            not args.task.startswith("stairs") or args.resume
            or not 0 <= args.stair_max_init_level < (args.stair_levels or 10)):
        parser.error("--stair-max-init-level needs a fresh stair task and a level below the row count")
    tasks = {"flat": TitaFlatEnvCfg,
             "flat_roll_pitch_height": TitaFlatRollPitchHeightEnvCfg,
             "stairs": TitaStairsEnvCfg,
             "stairs_blind": TitaStairsBlindEnvCfg,
             "stairs_blind_pose": TitaStairsBlindPoseEnvCfg}
    if args.task not in tasks and args.task != "stairs_rph_mix":
        parser.error("--task must be " + ", ".join((*tasks, "stairs_rph_mix")))
    if not args.headless:
        parser.error("Use headless training and mj_lab.scripts.play --video for preview")
    runtime.validate_training_args(args)
    runtime.setup_imports(args.compile)
    import numpy as np
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from flash_rl.agents.flashSAC.agent import FlashSACConfig
    from video_logging import CheckpointVideoLogger

    source, metadata = runtime.read_checkpoint(args.resume or args.warm_start) if args.resume or args.warm_start else (None, None)
    if args.resume and (metadata.get("backend") != "mjlab" or metadata["task"] != args.task):
        parser.error("--resume requires a mjlab checkpoint of the selected task; use --warm_start for compatible weights")
    start_step = metadata["step"] if args.resume else 0
    if args.steps <= start_step:
        parser.error("--steps must exceed the checkpoint step")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    now = datetime.now()
    run_id = now.strftime("tita_mjlab_%H%M%S_%f")
    evidence = REPO_ROOT / "docs/exp" / now.strftime("%Y-%m-%d")
    evidence.mkdir(parents=True, exist_ok=True)
    output = REPO_ROOT / "lab/mj_lab/logs/flash_sac" / run_id
    output.mkdir(parents=True)
    runtime.write_json(evidence / f"{run_id}_args.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    mix_cfgs = {}
    if args.resume:
        with (source / "env.pkl").open("rb") as stream:
            cfg = pickle.load(stream)
        cfg.scene.num_envs = args.num_envs
    else:
        if args.task == "stairs_rph_mix":
            # Separate scenes, one learner: stairs (primary, saved as env.pkl) + flat roll/pitch/height.
            mix_cfgs = make_stairs_rph_mix_cfgs(args.num_envs, args.rph_fraction)
            cfg = mix_cfgs["stairs"]
            mix_cfgs["rph"].seed = args.seed + 1
        else:
            cfg = tasks[args.task](args.num_envs)
        if args.stair_contact_lift:
            from mj_lab.robots.tita.stairs.contact_lift import configure_contact_lift
            configure_contact_lift(cfg)
        if args.stair_levels is not None:
            set_stair_levels(cfg, args.stair_levels, args.stair_max_height)
        if args.stair_pose_height is not None:
            set_stair_pose_height_range(cfg, *args.stair_pose_height)
        if args.stair_max_init_level is not None:
            cfg.scene.terrain.max_init_terrain_level = args.stair_max_init_level
    cfg.seed = args.seed
    # Old sit_stand checkpoints lack this schedule and retain their saved MDP.
    curriculum = cfg.set_training_step if "curriculum_transition_step" in vars(cfg) else None
    if curriculum:
        curriculum(start_step)
    resources = ExitStack()
    step, updates, last_saved = start_step, 0, -1
    checkpoint, checkpoint_hash = None, "N/A"
    status, detail = "BLOCKED", "Initialization incomplete"
    run = videos = writer = env = None
    try:
        raw = ManagerBasedRlEnv(cfg, device=args.device)
        resources.callback(raw.close)
        action_mapping = runtime.action_mapping_kwargs(metadata) if metadata else {}
        # A new task may deliberately widen targets when loading source weights.
        # Checkpoints record the mapping actually used, including this override.
        for name in ("action_gain_negative", "action_gain_positive"):
            if hasattr(cfg, name):
                action_mapping[name] = getattr(cfg, name)
        env = TitaFlashSACEnv(raw, **action_mapping)
        if mix_cfgs:
            tasks_env = {"stairs": env}
            for name, view_cfg in mix_cfgs.items():
                if view_cfg is cfg:
                    continue
                view_raw = ManagerBasedRlEnv(view_cfg, device=args.device)
                resources.callback(view_raw.close)
                view_mapping = {**action_mapping, **{k: getattr(view_cfg, k) for k in
                                                     ("action_gain_negative", "action_gain_positive")}}
                tasks_env[name] = TitaFlashSACEnv(view_raw, **view_mapping)
            env = MixedFlashSACEnv(tasks_env)
        mixed_meta = ({"mixed_tasks": {name: e.num_envs for name, e in env.tasks.items()}} if mix_cfgs else None)

        def save(step):
            path, meta = save_checkpoint(env, agent, cfg, output, args.task, step, extra_meta=mixed_meta)
            views = {name: save_task_view(path, view_cfg, meta, name, f"{args.task}_{name}")
                     for name, view_cfg in mix_cfgs.items() if view_cfg is not cfg}
            return path, meta, views

        if metadata:
            runtime.check_dimensions(env, metadata)
        runtime.select_buffer_device(args, env)
        learner_cfg = runtime.create_agent_config(args)
        if args.resume:
            learner_cfg = replace(FlashSACConfig(**metadata["agent"]),
                device_type=args.device, buffer_device_type=args.buffer_device,
                buffer_max_length=args.buffer_size, buffer_min_length=args.min_buffer,
                sample_batch_size=args.batch_size, use_compile=args.compile, use_amp=args.amp)
        elif args.warm_start:
            learner_cfg = replace(learner_cfg, load_optimizer=False, load_reward_normalizer=False)
        agent = runtime.make_agent(env, learner_cfg)
        if metadata:
            agent.load(str(source))
        if args.logger == "wandb":
            import wandb
            run = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                name=args.run_name or run_id, mode=args.wandb_mode, id=args.wandb_run_id,
                resume="allow" if args.wandb_run_id else None, dir=str(evidence),
                config={**vars(args), "backend": "mjlab", "actor_obs_dim": env.actor_obs_dim,
                        "critic_obs_dim": env.critic_obs_dim, "algorithm": "FlashSAC"})
            resources.callback(run.finish)
            if args.video_interval:
                videos = CheckpointVideoLogger(run, wandb, evidence / f"{run_id}_videos", args.device,
                                               args.video_length, player_script=Path(__file__).with_name("play.py"))
                resources.callback(videos.close)
        elif args.logger == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(evidence / f"{run_id}_tensorboard"))
            resources.callback(writer.close)
        stream = resources.enter_context((evidence / f"{run_id}_metrics.jsonl").open("w"))
        obs = env.reset()
        returns = torch.zeros(env.num_envs, device=env.device)
        lengths = torch.zeros_like(returns)
        episode_returns, episode_lengths = deque(maxlen=100), deque(maxlen=100)
        budget, latest, started = 0.0, {}, time.perf_counter()
        status = "SUSPICIOUS"
        for step in range(start_step + 1, args.steps + 1):
            if curriculum and curriculum(step, raw):
                # Termination semantics change at the boundary: keep learned
                # weights/optimizers, discard old replay and pending n-step data.
                agent._replay_buffer.reset()
                obs = env.reset()
                returns.zero_()
                lengths.zero_()
                episode_returns.clear()
                episode_lengths.clear()
                if agent.reward_normalizer is not None:
                    agent.reward_normalizer.G_r.zero_()
                latest.clear()
                budget = 0.
                change = {"execution_domain": "TRAINING_SIM", "step": step,
                          "stage": cfg.curriculum_stage, "height_range": list(cfg.commands["base_pose"].height_range),
                          "contact_termination": cfg.curriculum_stage == 1, "replay_reset": True}
                runtime.write_json(evidence / f"{run_id}_curriculum_{step}.json", change)
                print(f"[TRAINING_SIM] Curriculum: {json.dumps(change)}", flush=True)
            actions = (agent.sample_actions(step, {"next_observation": obs}, training=True)
                       if metadata or updates or agent.can_start_training() else torch.rand(env.num_envs, 8, device=env.device) * 2 - 1)
            actions = torch.as_tensor(actions, device=env.device).clamp(-1, 1)
            next_obs, replay_next, reward, terminated, truncated, info = env.step(actions)
            agent.process_transition({"observation": obs, "action": actions, "next_observation": replay_next,
                                      "reward": reward, "terminated": terminated, "truncated": truncated})
            obs = next_obs
            returns += reward
            lengths += 1
            done = terminated | truncated
            if done.any():
                episode_returns.extend(returns[done].tolist())
                episode_lengths.extend(lengths[done].tolist())
                returns[done], lengths[done] = 0, 0
            if agent.can_start_training():
                budget += args.updates_per_step
                while budget + 1e-9 >= 1:
                    latest.update(agent.update())
                    if not all(math.isfinite(v) for v in latest.values()):
                        raise RuntimeError("Non-finite FlashSAC learning metrics")
                    updates += 1
                    budget -= 1
            if step % args.log_every == 0 or step == args.steps:
                metrics = {"execution_domain": "TRAINING_SIM", "step": step, "updates": updates,
                           "reward_mean": reward.mean().item(), "terminated_count": int(terminated.sum()),
                           "truncated_count": int(truncated.sum()),
                           "transitions_per_second": (step - start_step) * env.num_envs / (time.perf_counter() - started), **latest}
                if curriculum:
                    metrics.update(curriculum_stage=cfg.curriculum_stage,
                                   curriculum_contact_termination=int(cfg.curriculum_stage == 1),
                                   curriculum_height_min=cfg.commands["base_pose"].height_range[0])
                if episode_returns:
                    metrics.update(episode_return_mean=float(np.mean(episode_returns)), episode_length_mean=float(np.mean(episode_lengths)))
                metrics.update(_terrain_level_metrics(raw))
                for key, value in info.get("log", {}).items():
                    if isinstance(value, (int, float)) or torch.is_tensor(value) and value.numel() == 1:
                        if math.isfinite(float(value)):
                            metrics["env/" + key] = float(value)
                stream.write(json.dumps(metrics, allow_nan=False) + "\n")
                stream.flush()
                if run:
                    run.log(metrics)
                if writer:
                    for key, value in metrics.items():
                        if isinstance(value, (int, float)):
                            writer.add_scalar(key, value, step)
                if videos:
                    videos.poll()
                print(f"[TRAINING_SIM] mjlab step={step} updates={updates} reward={metrics['reward_mean']:.5f}", flush=True)
            video_due = videos is not None and step % args.video_interval == 0
            if step % args.save_every == 0 or video_due:
                checkpoint, meta, views = save(step)
                checkpoint_hash, last_saved = meta["actor_sha256"], step
                if video_due:
                    videos.submit(checkpoint, meta)
                    for name, (view, view_meta) in views.items():
                        videos.submit(view, view_meta, name=name)
        if last_saved != step:
            checkpoint, meta, _ = save(step)
            checkpoint_hash = meta["actor_sha256"]
        status = "PASS" if updates else "SUSPICIOUS"
        detail = f"Completed {step - start_step} vector steps and {updates} finite learner updates; locomotion quality not evaluated."
    except BaseException as error:
        status, detail = "FAIL", f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            if videos:
                videos.close()
                if videos.failures:
                    status, detail = "SUSPICIOUS", detail + f" Video failures: {videos.failures}."
            result = {"execution_domain": "TRAINING_SIM", "evidence_status": status, "detail": detail,
                      "step": step, "updates": updates, "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
                      "backend": "mjlab", "wandb_url": run.url if run else None}
            runtime.write_json(evidence / f"{run_id}_result.json", result)
            (evidence / f"{run_id}_summary.md").write_text(
                f"# TITA mjlab FlashSAC\n\nExecution Domain: TRAINING_SIM\n\nEvidence Status: {status}\n\n"
                f"Policy Checkpoint SHA256: {checkpoint_hash}\n\n{detail}\n\nCheckpoint: `{checkpoint}`\n")
            if run:
                run.summary.update(result)
            print(f"[TRAINING_SIM] {status}: {detail}\nCheckpoint: {checkpoint}", flush=True)
        finally:
            resources.close()


if __name__ == "__main__":
    main()
