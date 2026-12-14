"""Replay a Go2 SAC++ standing checkpoint in native CPU MuJoCo."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
from importlib import import_module
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np


def ground_forces(model, data, terrain_id):
    """Sum contact forces on each robot geom in the world frame."""
    forces = np.zeros((model.ngeom, 3))
    wrench = np.empty(6)
    for index in range(data.ncon):
        contact = data.contact[index]
        if contact.geom1 == terrain_id:
            robot_geom, sign = contact.geom2, 1
        elif contact.geom2 == terrain_id:
            robot_geom, sign = contact.geom1, -1
        else:
            continue
        mujoco.mj_contactForce(model, data, index, wrench)
        forces[robot_geom] += sign * (contact.frame.reshape(3, 3).T @ wrench[:3])
    return forces


def replay(cfg, robot, policy, stand_at, seconds, video=None):
    import torch
    from mjlab.scene import Scene

    contact_history_size = cfg.scene.sensors[0].history_length
    cfg.scene.sensors = ()
    model = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(model)
    data = mujoco.MjData(model)
    dt = model.opt.timestep * cfg.decimation

    joints = [model.joint(f"robot/{name}") for name in robot.JOINTS]
    qpos_ids = [joint.qposadr.item() for joint in joints]
    dof_ids = [joint.dofadr.item() for joint in joints]
    actuator_ids = [model.actuator(f"robot/{name}").id for name in robot.JOINTS]
    robot_cfg = cfg.scene.entities["robot"]
    hip, calf = robot_cfg.articulation.actuators
    gains = [calf if name.endswith("_calf_joint") else hip for name in robot.JOINTS]
    kp = np.array([gain.stiffness for gain in gains])
    kd = np.array([gain.damping for gain in gains])
    scale = np.array([cfg.actions["joint_pos"].scale[name] for name in robot.JOINTS])
    limits = np.array([joint.range for joint in joints])
    midpoint = limits.mean(axis=1)
    soft_width = (limits[:, 1] - midpoint) * robot_cfg.articulation.soft_joint_pos_limit_factor
    lower, upper = midpoint - soft_width, midpoint + soft_width

    terrain_id = model.geom("terrain").id
    base = model.body(f"robot/{robot.BASE_BODY}")
    root = model.joint(base.jntadr.item()).qposadr.item()
    foot_ids = [model.geom(f"robot/{name}").id for name in robot.FOOT_GEOMS]
    body_geoms = np.flatnonzero(model.geom_bodyid == base.id)
    other_geoms = np.setdiff1d(np.arange(model.ngeom), [terrain_id, *foot_ids])
    contact_history = deque(maxlen=contact_history_size)
    contact_threshold = cfg.commands["stand"].nonfoot_contact_threshold

    stand = cfg.commands["stand"]
    heights = np.array(stand.reference_heights)
    references = np.array(stand.reference_joints)
    home = np.array([robot.DEFAULT_JOINT_POS[name] for name in robot.JOINTS])
    data.qpos[root + 2] = heights[0] + 0.006
    half_pitch = stand.reference_pitches[0] / 2
    data.qpos[root + 3:root + 7] = [math.cos(half_pitch), 0.0, math.sin(half_pitch), 0.0]
    data.qpos[qpos_ids] = np.clip(references[0], lower, upper)
    mujoco.mj_forward(model, data)

    group = cfg.observations["policy"]
    history = deque(maxlen=group.history_length)
    local_velocity = np.zeros(6)
    gravity_direction = model.opt.gravity / np.linalg.norm(model.opt.gravity)
    action = np.zeros(len(joints))
    progress = 0.0
    mode = stand_at <= 0.0
    upright_steps = support_steps = supported_run = longest_support = 0
    first_upright_at = None
    ready_at = None
    ready_xy = None
    stop_reason = None
    reference, reference_height = references[0], heights[0]
    max_height = float(data.qpos[root + 2])
    gravity = data.xmat[base.id].reshape(3, 3).T @ gravity_direction

    def observation():
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, base.id, local_velocity, 1)
        q = data.qpos[qpos_ids]
        raw = {
            "joint_pos": q - home,
            "joint_vel": data.qvel[dof_ids],
            "base_ang_vel": local_velocity[:3],
            "projected_gravity": gravity,
            "actions": action,
            "commands": np.array([mode, progress, ready_at is not None, reference_height]),
            "reference_error": reference - q,
        }
        frame = [np.clip(raw[name], *term.clip) * term.scale for name, term in group.terms.items()]
        if not history:
            history.extend([frame] * history.maxlen)
        history.append(frame)
        # mjlab flattens each term's oldest-to-newest history before concatenating terms.
        return np.concatenate([np.concatenate(terms) for terms in zip(*history)]).astype(np.float32)

    with ExitStack() as stack:
        writer = None
        if video is not None:
            import imageio.v2 as imageio
            from PIL import Image, ImageDraw

            video.parent.mkdir(parents=True, exist_ok=True)
            renderer = stack.enter_context(mujoco.Renderer(model, height=480, width=640))
            writer = stack.enter_context(imageio.get_writer(str(video), fps=round(1 / dt), codec="libx264"))
            camera = mujoco.MjvCamera()
            camera.lookat[:] = [0.0, 0.0, 0.43]
            camera.distance, camera.azimuth, camera.elevation = 1.85, 115, -16

        for step in range(1, round(seconds / dt) + 1):
            with torch.inference_mode():
                action = policy(torch.from_numpy(observation()[None, :])).numpy()[0].clip(-1, 1)
            if not np.isfinite(action).all():
                raise ValueError("Go2 policy produced a non-finite action")
            target = np.clip(reference + scale * action, lower, upper)
            for _ in range(cfg.decimation):
                # Nominal PD gains and zero actuator transport delay.
                data.ctrl[actuator_ids] = kp * (target - data.qpos[qpos_ids]) - kd * data.qvel[dof_ids]
                mujoco.mj_step(model, data)
                contact_history.append(np.linalg.norm(ground_forces(model, data, terrain_id), axis=1))
            mujoco.mj_forward(model, data)

            t = step * dt
            mode = t >= stand_at
            progress = min(1.0, progress + dt / stand.rise_time) if mode else 0.0
            row = progress * (len(references) - 1)
            low = min(int(row), len(references) - 2)
            mix = row - low
            reference = (1 - mix) * references[low] + mix * references[low + 1]
            reference_height = (1 - mix) * heights[low] + mix * heights[low + 1]

            gravity = data.xmat[base.id].reshape(3, 3).T @ gravity_direction
            height = data.qpos[root + 2]
            max_height = max(max_height, height)
            contacts = np.max(contact_history, axis=0) > contact_threshold
            rear, front = contacts[foot_ids[:2]], contacts[foot_ids[2:]]
            clearance = data.geom_xpos[foot_ids[2:], 2] - robot.FOOT_RADIUS
            upright = (
                gravity[0] < -0.90 and height > 0.40 and (clearance > 0.20).all()
                and rear.any() and not front.any()
            )
            supported = upright and rear.all() and not contacts[other_geoms].any() and progress > 0.98
            if upright and first_upright_at is None:
                first_upright_at = t
            upright_steps += int(upright)
            support_steps += int(supported)
            supported_run = supported_run + 1 if supported else 0
            longest_support = max(longest_support, supported_run)
            if ready_at is None and supported_run * dt >= stand.ready_hold_s:
                ready_at = t
                ready_xy = data.qpos[root:root + 2].copy()

            if contacts[body_geoms].any():
                stop_reason = "base contact"
            elif height < 0.18 or abs(gravity[1]) > 0.80 or gravity[2] > 0.35 or gravity[0] > 0.45:
                stop_reason = "fall"
            elif ready_at is not None and (gravity[0] > -0.50 or height < 0.32):
                stop_reason = "dropped from stand"

            if writer is not None:
                renderer.update_scene(data, camera=camera)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((8, 8, 423, 69), fill=(13, 19, 26))
                draw.text((16, 15), f"Go2 sim2sim   |   {t:05.2f} s   |   base {height:.3f} m", fill="white")
                status = stop_reason or ("rear stand" if supported else "rising" if mode else "quadruped")
                draw.text((16, 35), f"{status}   |   rear RL {int(rear[0])}  RR {int(rear[1])}   |   ready {int(ready_at is not None)}", fill="white")
                writer.append_data(np.asarray(frame))
            if stop_reason is not None:
                break

    xy = data.qpos[root:root + 2]
    return {
        "seconds": round(step * dt, 3),
        "stand_command_s": stand_at,
        "first_upright_s": first_upright_at,
        "ready_s": ready_at,
        "upright_s": round(upright_steps * dt, 3),
        "both_rear_support_s": round(support_steps * dt, 3),
        "longest_continuous_support_s": round(longest_support * dt, 3),
        "peak_base_height_m": round(float(max_height), 4),
        "planar_drift_m": round(float(np.linalg.norm(xy)), 4),
        "planar_drift_after_ready_m": None if ready_xy is None else round(float(np.linalg.norm(xy - ready_xy)), 4),
        "termination": stop_reason,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--training-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Checkout containing the Go2 training config, assets and SAC++ code")
    parser.add_argument("--stand-at", type=float, default=1.5)
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    if not (math.isfinite(args.seconds) and math.isfinite(args.stand_at) and
            args.seconds >= 0.02 and 0 <= args.stand_at < args.seconds):
        parser.error("Use a finite duration of at least 0.02 s and 0 <= --stand-at < --seconds")
    training_root = args.training_root.resolve()
    if not (training_root / "mj_lab/robots/go2/stand_env_cfg.py").is_file():
        parser.error(f"Go2 training config not found under {training_root}. Set --training-root.")
    sys.path[:0] = [str(training_root), str(training_root / "mj_lab/sacpp")]

    import torch
    from mj_lab.robots.go2.stand_env_cfg import Go2BipedalStandEnvCfg
    from mj_lab.scripts.play_sacpp import _infer_actor_shape, load_policy

    robot = import_module("mj_lab.robots.go2.robot_cfg")
    torch.set_num_threads(1)
    policy, checkpoint = load_policy(args.checkpoint, torch.device("cpu"))
    if _infer_actor_shape(checkpoint["actor_state_dict"])[:2] != (174, 12):
        parser.error("Expected a Go2 SAC++ policy with 174 observations and 12 actions")
    cfg = Go2BipedalStandEnvCfg(num_envs=1, play=True)
    result = replay(cfg, robot, policy, args.stand_at, args.seconds, args.video)
    print(json.dumps({"checkpoint": args.checkpoint.name, **result}, indent=2))


if __name__ == "__main__":
    main()
