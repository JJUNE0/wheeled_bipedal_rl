"""TRAINING_SIM: Shared CLI argument parser for FlashSAC training."""

import argparse
from pathlib import Path

from runtime import load_default_runner_cfg


def build_parser(defaults=None):
    defaults = defaults or load_default_runner_cfg()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=defaults.task)
    parser.add_argument("--num_envs", type=int, default=defaults.num_envs)
    parser.add_argument("--steps", type=int, default=defaults.steps, help="Total vector steps, including saved steps on resume")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--gui", dest="headless", action="store_false")
    parser.add_argument("--buffer_size", type=int, default=defaults.buffer_size)
    parser.add_argument("--min_buffer", type=int, default=defaults.min_buffer)
    parser.add_argument("--batch_size", type=int, default=defaults.batch_size)
    parser.add_argument("--buffer_device", default=defaults.buffer_device, help="Replay device; automatically falls back to CPU if VRAM is insufficient")
    parser.add_argument("--updates_per_step", type=float, default=defaults.updates_per_step)
    parser.add_argument("--n_step", type=int, default=defaults.n_step)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=defaults.compile)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=defaults.amp, help="Enable CUDA mixed precision")
    parser.add_argument("--save_every", type=int, default=defaults.save_every)
    parser.add_argument("--log_every", type=int, default=defaults.log_every)
    parser.add_argument("--logger", choices=("console", "tensorboard", "wandb"), default=defaults.logger)
    parser.add_argument("--wandb_project", default=defaults.wandb_project)
    parser.add_argument("--wandb_entity", default=defaults.wandb_entity)
    parser.add_argument("--run_name", default=defaults.run_name)
    parser.add_argument("--wandb_mode", choices=("online", "offline", "disabled"), default=defaults.wandb_mode)
    parser.add_argument("--wandb_run_id", default=defaults.wandb_run_id, help="Continue this W&B run ID; use with --resume to continue model training")
    parser.add_argument("--video_interval", type=int, default=defaults.video_interval,
                        help="W&B evaluation video cadence in vector steps; 0 disables")
    parser.add_argument("--video_length", type=int, default=defaults.video_length,
                        help="Control steps per evaluation video (500 = 10 seconds at 50 Hz)")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume", type=Path, help="Restore saved environment and full learner state")
    initialization.add_argument("--warm_start", type=Path,
                                help="Load network weights into the selected task; reset optimizers, replay, normalization and step counters")
    return parser
