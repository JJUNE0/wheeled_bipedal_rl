"""Render a selected episode for each fixed riser height."""

import argparse
import copy
from pathlib import Path
import random
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from mj_lab.robots.flamingo_light.backups.stairs.caster_step_cfg import (
    EDGE_X, WHEEL_RADIUS, FlamingoCasterStepEnvCfg, quat_apply,
)
from sacpp.envs.mjlab_env import MjLabEnv
from sacpp.networks.actors import ReportActor
from sacpp.utils.normalization import EmpiricalNormalization

FRAME_SIZE = (960, 540)
FONT_FILE = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def font(size):
    try:
        return ImageFont.truetype(FONT_FILE, size)
    except OSError:
        return ImageFont.load_default(size=size)


def run(riser, actor, normalizer, out):
    seed, count = 123, 192
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    cfg = FlamingoCasterStepEnvCfg(num_envs=count, fixed_height=riser)
    cfg.seed = seed
    env = MjLabEnv(cfg, device="cuda:0", action_bounds=1.0)
    raw = env.raw
    sim = raw.sim
    try:
        obs = env.reset(random_start_init=False)
        robot = raw.scene["robot"]
        assert torch.allclose(sim.model.body_mass[:, robot.indexing.body_ids].sum(dim=1),
                              torch.full((count,), 8., device="cuda"), atol=1e-5, rtol=0)
        term = raw.reward_manager.get_term_cfg("caster_step_progress").func
        rows = torch.arange(count, device="cuda")
        wheel_ids = torch.as_tensor(term.wheel_ids, device="cuda")[term.order]
        origins = raw.scene.env_origins
        names = ("supported", "first_landed", "second_landed", "cleared")
        history = [sim.data.qpos.clone()]
        metrics = [torch.zeros((count, len(names)), device="cuda", dtype=torch.bool)]
        alive = torch.ones(count, device="cuda", dtype=torch.bool)
        ends = torch.full((count,), env.max_episode_steps, device="cuda")
        reached = torch.zeros_like(metrics[0])
        peak = torch.zeros(count, device="cuda")
        wheel_heights = [peak.clone()]
        wheel_sides = robot.data.body_link_pos_w[rows, wheel_ids, 1] - origins[:, 1]
        for step in range(1, env.max_episode_steps + 1):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                actions = actor(normalizer(obs, update=False))
            obs, _, dones, infos = env.step(actions.float())
            ends[alive & dones.bool()] = step
            event = torch.stack([infos["caster_step_metrics"][name] for name in names], dim=1)
            reached |= alive[:, None] & event
            alive &= ~dones.bool()
            history.append(sim.data.qpos.clone())
            metrics.append(event)
            pos = robot.data.body_link_pos_w[rows, wheel_ids]
            quat = robot.data.body_link_quat_w[rows, wheel_ids]
            axle = quat_apply(quat, term.axis.expand_as(pos))
            center = pos + 0.015 * axle - origins
            extent = WHEEL_RADIUS * (1 - axle.square()).clamp_min(0).sqrt() + 0.023 * axle.abs()
            valid = alive & ~reached[:, 1] & (center[:, 0] + extent[:, 0] >= EDGE_X - 0.14)
            valid &= (center[:, 0] <= EDGE_X + 0.06) & term.supported
            height = center[:, 2] - extent[:, 2]
            wheel_heights.append(height.clone())
            peak = torch.where(valid, torch.maximum(peak, height), peak)
            if not alive.any():
                break

        if reached[:, 3].any():
            candidates = (reached[:, 3] & (ends >= env.max_episode_steps - 1)).nonzero().flatten()
            if candidates.numel() == 0:
                candidates = reached[:, 3].nonzero().flatten()
            index = int(candidates[len(candidates) // 2])
            result = "Both drive wheels over the step"
        elif reached[:, 1].any():
            candidates = (reached[:, 1] & (ends >= env.max_episode_steps - 1)).nonzero().flatten()
            if candidates.numel() == 0:
                candidates = reached[:, 1].nonzero().flatten()
            index = int(candidates[len(candidates) // 2])
            result = "First wheel on tread"
            if reached[index, 2]:
                result = "Second wheel on tread"
        else:
            candidates = (peak > 0).nonzero().flatten()
            if candidates.numel():
                ranked = candidates[peak[candidates].argsort()]
                index = int(ranked[len(candidates) * 9 // 10])
                result = "Wheel lifts below the tread"
            else:
                index = int(ends.argmax())
                result = "Step attempt ends"
        stop = int(ends[index])
        poses = torch.stack([frame[index] for frame in history[:stop]]).cpu().numpy()
        events = torch.stack([frame[index] for frame in metrics[:stop]]).cpu().numpy()
        origin = origins[index].cpu().numpy()
        print("CLIP", riser, index, stop, raw.step_dt, reached.sum(dim=0).tolist(),
              float(peak[index]), result, flush=True)
        stage_steps = {name: int(np.flatnonzero(events[:, j])[0])
                       for j, name in enumerate(names) if events[:, j].any()}
        print("EVENTS", riser, {name: step * raw.step_dt for name, step in stage_steps.items()}, flush=True)
        render(out, riser * 100, result, origin, poses, events, raw,
               float(wheel_sides[index]), torch.stack(wheel_heights)[:stop, index].cpu().numpy())
    finally:
        env.close()


def render(out, riser, result, origin, poses, events, raw, wheel_side, wheel_heights):
    regular, small = font(20), font(15)
    size = FRAME_SIZE
    model = copy.copy(raw.sim.mj_model)
    terrain_body_id = model.body("terrain").id
    # Hide the tall side guards in the rendering so the ground contacts are visible.
    for geom_id in np.flatnonzero(model.geom_bodyid == terrain_body_id):
        if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        half_x, half_y, half_z = model.geom_size[geom_id]
        if min(half_x, half_y) < 0.08 and half_z >= 0.44:
            model.geom_group[geom_id] = 5
        elif half_z < 0.35 and half_y > 0.5:
            model.geom_matid[geom_id] = -1
            model.geom_rgba[geom_id] = (0.33, 0.42, 0.53, 1.) if model.geom_pos[geom_id, 2] + half_z > 0.01 else (0.20, 0.26, 0.32, 1.)
    model.vis.global_.offwidth, model.vis.global_.offheight = size
    model.stat.extent = 4.0
    model.vis.global_.fovy = 40
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 72 if riser < 20 or wheel_side < 0 else -68
    cam.elevation = -20
    cam.distance = 1.13 if riser >= 20 else 1.28
    cam.lookat[:] = origin + np.array([0.18, 0., 0.116 + riser * 0.0029])
    options = mujoco.MjvOption()
    options.geomgroup[:] = raw.cfg.viewer.geom_group
    options.sitegroup[:] = 0
    filename = out / f"flamingo-{riser:g}cm.mp4"
    fps = 30
    cumulative = np.logical_or.accumulate(events, axis=0)
    active_steps = np.flatnonzero(cumulative[:, 3])
    last = min(len(poses) - 1, active_steps[0] + round(0.65 / raw.step_dt)) if len(active_steps) else len(poses) - 1
    frame_steps = np.minimum(np.arange(round(last * raw.step_dt * fps) + 1) / fps / raw.step_dt, last)
    encoder = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v",
               "libx264", "-threads", "2", "-preset", "fast", "-crf", "19", "-pix_fmt",
               "yuv420p", "-movflags", "+faststart", str(filename)]
    with mujoco.Renderer(model, height=size[1], width=size[0]) as renderer:
        with subprocess.Popen(encoder, stdin=subprocess.PIPE) as ffmpeg:
            for i, fraction in enumerate(frame_steps):
                step, next_step = int(fraction), min(int(fraction) + 1, last)
                mix = fraction - step
                data.qpos[:] = poses[step] * (1. - mix) + poses[next_step] * mix
                mujoco.mj_forward(model, data)
                cam.lookat[0] = 0.56 * data.qpos[0] + 0.44 * (origin[0] + EDGE_X)
                renderer.update_scene(data, camera=cam, scene_option=options)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, size[0], 57), fill=(17, 24, 34))
                draw.text((17, 9), f"FLAMINGO LIGHT  /  {riser:g} CM", font=regular, fill="white")
                draw.text((17, 34), "8 kg   |   SAC++ final checkpoint", font=small, fill="#c4d2e2")
                draw.text((842, 17), f"{i / fps:04.1f} s", font=regular, fill="white")
                if cumulative[step, 3]:
                    label = "Step cleared"
                elif cumulative[step, 2]:
                    label = "Second wheel on tread"
                elif cumulative[step, 1]:
                    label = "First wheel on tread"
                elif events[step, 0]:
                    label = "Caster support"
                else:
                    label = "Approach"
                if i > len(frame_steps) - 24 and not cumulative[step, 1]:
                    label = result
                draw.rectangle((0, size[1] - 34, size[0], size[1]), fill=(17, 24, 34))
                draw.text((17, size[1] - 28), label, font=small, fill="white")
                if riser >= 20:
                    clearance_cm = 100 * max(0, wheel_heights[step])
                    draw.text((656, size[1] - 28), f"Swing wheel clearance: {clearance_cm:.1f} cm",
                              font=small, fill="#c4d2e2")
                ffmpeg.stdin.write(frame.tobytes())
            ffmpeg.stdin.close()
            if ffmpeg.wait() != 0:
                raise RuntimeError(f"ffmpeg failed for {filename}")


def main():
    parser = argparse.ArgumentParser(description="Render fixed-height Flamingo SAC++ rollouts.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("heights_cm", nargs="*", type=float, default=[5, 7.5, 10, 12.5, 15, 17.5, 20])
    args = parser.parse_args()
    if any(not 5 <= height <= 20 for height in args.heights_cm):
        parser.error("height must be between 5 and 20 cm")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = saved["actor_state_dict"]
    widths = tuple(value.shape[0] for key, value in state.items()
                   if key.startswith("net.") and key.endswith(".weight"))
    n_obs = state["net.0.weight"].shape[1]
    actor = ReportActor(n_obs, state["fc_mu.weight"].shape[0], dims=widths, device="cuda:0")
    actor.load_state_dict(state)
    actor.eval()
    normalizer = EmpiricalNormalization(n_obs, "cuda:0")
    normalizer.load_state_dict(saved["obs_normalizer_state"])
    normalizer.eval()
    for height in args.heights_cm:
        run(height / 100, actor, normalizer, args.output_dir)


if __name__ == "__main__":
    main()
