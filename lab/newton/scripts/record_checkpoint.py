"""Record the current SAC++ checkpoint in the same native Newton/Kamino flat task."""

import argparse
import csv
import hashlib
import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "lab/common"), str(ROOT / "lab/common/sacpp")]

import imageio.v2 as imageio
import numpy as np
import torch
from flamingo_common.vector_env import FlamingoVectorEnv
from PIL import Image, ImageDraw, ImageFont
from sacpp.networks.actors import ReportActor
from sacpp.utils.normalization import EmpiricalNormalization


def target(t):
    if t < 2:
        return "Stand", 0.0, 0.0
    if t < 7:
        return "Forward", 0.35, 0.0
    if t < 11:
        return "Turn", 0.25, 0.55
    return "Brake / stand", 0.0, 0.0


def run(args):
    if not 0 < args.seconds < 18:
        raise ValueError(
            "Recording duration must be greater than 0 and less than the 18-second episode"
        )
    checkpoint = args.checkpoint
    if checkpoint is None:
        folder = (
            ROOT
            / "lab/logs/sacpp/newton_flamingo_chn4_flat__flat_s2_matched_critic75_v2__42"
        )
        checkpoint = max(folder.glob("*.pt"), key=lambda p: p.stat().st_mtime)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    step = int(state["global_step"])
    out = args.out or ROOT / f"artifacts/benchmark_3sim/newton_step{step}_driving"
    out.parent.mkdir(parents=True, exist_ok=True)
    actor = ReportActor(69, 4, dims=(512, 256, 128), device="cuda:0")
    actor.load_state_dict(state["actor_state_dict"])
    actor.eval()
    normalizer = EmpiricalNormalization(shape=69, device="cuda:0")
    normalizer.load_state_dict(state["obs_normalizer_state"])
    normalizer.eval()
    cfg = SimpleNamespace(
        env_name="newton:flamingo_chn4_flat",
        num_envs=1,
        seed=42,
        domain_randomization=False,
        episode_seconds=18.0,
        action_bounds=1.0,
        record_camera=True,
    )
    torch.manual_seed(42)
    env = FlamingoVectorEnv(cfg)
    rows = []
    video = out.with_suffix(".mp4")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    done = False
    interrupted = False
    try:
        env.set_eval_mode(True)
        obs = env.reset(random_start_init=False)
        env.command.timer.fill_(1e9)
        camera = env.physics.camera
        with imageio.get_writer(
            video,
            fps=25,
            codec="libx264",
            quality=8,
            macro_block_size=None,
            ffmpeg_params=["-movflags", "+faststart"],
        ) as writer:
            for i in range(round(args.seconds / env.step_dt)):
                t = i * env.step_dt
                phase, vx, wz = target(t)
                env.command.target[:] = torch.tensor([vx, 0, wz], device=env.device)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    action = actor(normalizer(obs, update=False))
                before = (
                    env.physics.data("root_link_pos_w")[0].detach().cpu().numpy().copy()
                )
                obs, _reward, dones, _info = env.step(action.float())
                v = env.physics.data("root_link_lin_vel_b")[0].detach().cpu().numpy()
                omega = (
                    env.physics.data("root_link_ang_vel_b")[0].detach().cpu().numpy()
                )
                pos = env.physics.data("root_link_pos_w")[0].detach().cpu().numpy()
                cmd = env.command.command[0].detach().cpu().numpy()
                done = bool(dones[0])
                rows.append(
                    {
                        "time": t + env.step_dt,
                        "phase": phase,
                        "target_vx": vx,
                        "target_wz": wz,
                        "command_vx": float(cmd[0]),
                        "command_wz": float(cmd[2]),
                        "actual_vx": float(v[0]),
                        "actual_wz": float(omega[2]),
                        "x": float(pos[0]),
                        "y": float(pos[1]),
                        "z": float(pos[2]),
                        "done": done,
                    }
                )
                if done:
                    print(
                        "Episode ended",
                        rows[-1],
                        "pre-reset position",
                        before,
                        flush=True,
                    )
                    break
                if i % 2 == 0:
                    focus = env.physics.data("root_link_pos_w").clone()
                    focus[:, 2] = 0.23
                    eye = focus + torch.tensor([[1.25, -1.55, 0.85]], device=env.device)
                    camera.set_world_poses_from_view(eyes=eye, targets=focus)
                    camera.update(0.04, force_recompute=True)
                    pixels = camera.data.output["rgb"].torch[0].detach().cpu().numpy()
                    frame = Image.fromarray(pixels[..., :3].astype(np.uint8))
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0, 0, 960, 92), fill=(15, 23, 36))
                    draw.text(
                        (18, 9),
                        f"Newton / Kamino  |  SAC++ checkpoint {step:,}  |  {phase}",
                        font=font,
                        fill=(237, 242, 250),
                    )
                    draw.text(
                        (18, 39),
                        f"t={t:4.1f}s    command vx={cmd[0]:+.2f} m/s   yaw={cmd[2]:+.2f} rad/s",
                        font=small,
                        fill=(112, 202, 255),
                    )
                    draw.text(
                        (18, 62),
                        f"actual  vx={v[0]:+.2f} m/s   yaw={omega[2]:+.2f} rad/s     nominal physics / no DR / 1x",
                        font=small,
                        fill=(202, 221, 212),
                    )
                    writer.append_data(np.asarray(frame))
                    if i == 0:
                        frame.save(out.with_suffix(".png"))
                if i % 100 == 0:
                    print("RECORD", rows[-1], flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print(
            "Recording interrupted; finalizing captured frames and telemetry",
            flush=True,
        )
    finally:
        env.close()
    with out.with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "checkpoint": str(checkpoint),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_step": step,
        "video": str(video),
        "seconds": len(rows) * 0.02,
        "physics": "same IsaacLab3 native Newton/Kamino adapter as training",
        "renderer": "Newton Warp RGB camera",
        "actor": 69,
        "critic": 75,
        "domain_randomization": False,
        "deterministic_actor": True,
        "normalizer_loaded": True,
        "episode_terminated": done,
        "interrupted": interrupted,
        "command_schedule": "0-2s stand; 2-7s vx .35; 7-11s vx .25 yaw .55; 11-16s stand",
    }
    out.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":

    def interrupt_recording(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt_recording)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seconds", type=float, default=15)
    run(parser.parse_args())
