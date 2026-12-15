"""VALIDATION_SIM: Deterministic SAC++ playback, video rendering, 78-stair eval, and ONNX export."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'assets').is_dir() and ((p / 'lab').is_dir() or (p / 'mj_lab').is_dir()))
SACPP_ROOT = REPO_ROOT / "mj_lab" / "sacpp"
for _p in (str(REPO_ROOT), str(SACPP_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cloudpickle
import numpy as np
import torch
import torch.nn as nn


def _infer_actor_shape(actor_sd: dict[str, torch.Tensor]) -> tuple[int, int, tuple[int, ...]]:
    linear_weights = sorted(
        ((int(k.split(".")[1]), v) for k, v in actor_sd.items() if k.startswith("net.") and k.endswith(".weight")),
        key=lambda item: item[0],
    )
    if not linear_weights:
        raise ValueError("Cannot infer actor MLP dims from actor_state_dict")
    n_obs = int(linear_weights[0][1].shape[1])
    dims = tuple(int(w.shape[0]) for _, w in linear_weights)
    n_act = int(actor_sd["fc_mu.weight"].shape[0])
    return n_obs, n_act, dims


class DeployableSACPPPolicy(nn.Module):
    """Fused (EmpiricalNormalization -> deterministic ReportActor) for playback and ONNX export."""

    def __init__(self, obs_norm: nn.Module, actor: nn.Module):
        super().__init__()
        self.obs_norm = obs_norm
        self.actor = actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if hasattr(self.obs_norm, "_mean"):
            obs = (obs - self.obs_norm._mean) / (self.obs_norm._std + self.obs_norm.eps)
        return self.actor(obs)


def load_policy(checkpoint: Path, device: torch.device) -> tuple[DeployableSACPPPolicy, dict]:
    from sacpp.networks.actors import ReportActor
    from sacpp.utils.normalization import EmpiricalNormalization

    ckpt = torch.load(str(checkpoint), map_location=device, weights_only=False)
    actor_sd = ckpt["actor_state_dict"]
    n_obs, n_act, dims = _infer_actor_shape(actor_sd)
    actor = ReportActor(n_obs=n_obs, n_act=n_act, dims=dims, device=device)
    actor.load_state_dict(actor_sd)
    actor.eval()

    norm_sd = ckpt.get("obs_normalizer_state")
    if norm_sd is not None:
        obs_norm = EmpiricalNormalization(shape=n_obs, device=device)
        obs_norm.load_state_dict(norm_sd)
        obs_norm.eval()
    else:
        obs_norm = nn.Identity()

    policy = DeployableSACPPPolicy(obs_norm, actor).to(device).eval()
    return policy, ckpt


def export_onnx(policy: DeployableSACPPPolicy, n_obs: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_policy = policy.to("cpu").eval()
    dummy = torch.zeros(1, n_obs, dtype=torch.float32)
    torch.onnx.export(
        cpu_policy,
        (dummy,),
        str(out_path),
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    test_x = torch.randn(4, n_obs, dtype=torch.float32)
    with torch.no_grad():
        pt_y = cpu_policy(test_x).numpy()
    ort_y = sess.run(None, {"obs": test_x.numpy()})[0]
    max_diff = float(np.abs(pt_y - ort_y).max())
    print(f"[EXPORT] ONNX written to {out_path} (n_obs={n_obs}, max_abs_diff={max_diff:.2e})")
    if max_diff > 1e-4:
        raise RuntimeError(f"ONNX numerical mismatch: {max_diff}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to SAC++ .pt checkpoint")
    parser.add_argument("--env-pkl", type=Path, help="Optional env.pkl override (default: sibling env.pkl)")
    parser.add_argument(
        "--task",
        choices=("stairs_blind", "stairs", "flat", "go2_bipedal_stand", "go2_bipedal_walk"),
        help="Fallback task if env.pkl is absent",
    )
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1000, help="Control steps (50 Hz: 1000 = 20s, 3000 = 60s)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--terrain-level", type=int, help="Fixed curriculum row (0..num_rows-1)")
    parser.add_argument("--stair-num-steps", type=int, help="Override continuous step count (e.g. 78 for full-course test)")
    parser.add_argument("--stair-tread", type=float, nargs=2, metavar=("MIN_M", "MAX_M"), help="Override tread depth range")
    parser.add_argument("--command", type=float, nargs=3, metavar=("VX", "VY", "WZ"), help="Fixed velocity command")
    parser.add_argument("--stand-at", type=float, default=1.5, help="Seconds before Go2 rear-stand command activates (4-leg canonical start)")
    parser.add_argument("--sit-at", type=float, help="Optional seconds at which Go2 commands 2->4 leg sit-down")
    parser.add_argument("--restand-at", type=float, help="Optional seconds at which Go2 commands 4->2 leg re-stand after sitting")
    parser.add_argument("--video", type=Path, help="Render MP4 video (requires --num-envs 1)")
    parser.add_argument("--export-onnx", type=Path, help="Export fused norm+actor ONNX and exit if --steps 0")
    args = parser.parse_args()

    if args.video and args.num_envs != 1:
        parser.error("--video requires --num-envs 1")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    policy, ckpt = load_policy(args.checkpoint, device)
    n_obs = _infer_actor_shape(ckpt["actor_state_dict"])[0]

    if args.export_onnx is not None:
        export_onnx(policy, n_obs, args.export_onnx)
        policy.to(device)
        if args.steps <= 0:
            return

    env_pkl = args.env_pkl or (args.checkpoint.parent / "env.pkl")
    if env_pkl.is_file():
        with env_pkl.open("rb") as f:
            cfg = cloudpickle.load(f)
        # Rebind spec_fn to local XML path when replaying a checkpoint downloaded from GCP/remote VM.
        if "robot" in cfg.scene.entities and hasattr(cfg.scene.entities["robot"], "articulation"):
            acts = cfg.scene.entities["robot"].articulation.actuators
            if len(acts) == 2 and any("shoulder" in p for p in acts[0].target_names_expr):
                from mj_lab.robots.flamingo_light.common.robot_cfg import make_spec_fn

                is_packet_pd = hasattr(acts[0], "firmware_effort")
                with_nose_pins = getattr(acts[0], "with_nose_pins", False)
                xml_name = (
                    "flamingo_light_v01_2_2.xml"
                    if (not is_packet_pd or with_nose_pins)
                    else "flamingo_light_v73.xml"
                )
                cfg.scene.entities["robot"].spec_fn = make_spec_fn(
                    shoulder_effort=float(acts[0].effort_limit),
                    wheel_effort=float(acts[1].effort_limit),
                    xml_name=xml_name,
                    remove_shoulder_limits=is_packet_pd,
                )
            elif len(acts) == 2 and any("calf_joint" in p for p in acts[1].target_names_expr):
                from mj_lab.robots.go2.robot_cfg import make_spec_fn as make_go2_spec_fn

                cfg.scene.entities["robot"].spec_fn = make_go2_spec_fn(
                    hip_effort=float(acts[0].effort_limit),
                    knee_effort=float(acts[1].effort_limit),
                )
    else:
        task_name = args.task or "stairs_blind"
        if task_name == "go2_bipedal_stand":
            from mj_lab.robots.go2.stand_env_cfg import Go2BipedalStandEnvCfg

            cfg = Go2BipedalStandEnvCfg(num_envs=args.num_envs, play=True)
        elif task_name == "go2_bipedal_walk":
            from mj_lab.robots.go2.walk_env_cfg import Go2BipedalWalkEnvCfg

            cfg = Go2BipedalWalkEnvCfg(num_envs=args.num_envs, play=True)
        else:
            from mj_lab.robots.flamingo_light.backups.flat_env_cfg import FlamingoLightFlatEnvCfg
            from mj_lab.robots.flamingo_light.backups.stairs.stairs_env_cfg import (
                FlamingoLightStairsBlindEnvCfg,
                FlamingoLightStairsEnvCfg,
            )
            from mj_lab.robots.flamingo_light.stairs.stair_cfg import (
                FlamingoFlatEnvCfg,
                FlamingoStairEnvCfg,
            )

            task_map = {
                "stair": FlamingoStairEnvCfg,
                "v73_flat": FlamingoFlatEnvCfg,
                "stairs_blind": FlamingoLightStairsBlindEnvCfg,
                "stairs": FlamingoLightStairsEnvCfg,
                "flat": FlamingoLightFlatEnvCfg,
            }
            cfg = task_map[task_name](num_envs=args.num_envs, play=True)

    cfg.scene.num_envs = args.num_envs
    cfg.observations["policy"].enable_corruption = False
    if "base_velocity" in cfg.commands:
        cfg.commands["base_velocity"].sensor_bias = False
    cfg.episode_length_s = max(cfg.episode_length_s, args.steps * (cfg.sim.mujoco.timestep * cfg.decimation) + 2.0)

    is_go2_stand = type(cfg).__name__ == "Go2BipedalStandEnvCfg" or "stand" in getattr(cfg, "commands", {})
    if is_go2_stand:
        stand_cmd = cfg.commands["stand"]
        stand_cmd.upright_reset_fraction = 0.0
        stand_cmd.transition_reset_fraction = 0.0
        stand_cmd.quadruped_fraction = 0.0
        stand_cmd.mode_delay = (float(args.stand_at), float(args.stand_at))
        if hasattr(stand_cmd, "sit_fraction"):
            if args.sit_at is not None:
                stand_cmd.sit_fraction = 1.0
                hold_s = max(0.0, float(args.sit_at) - float(args.stand_at) - float(stand_cmd.rise_time))
                stand_cmd.stand_hold_before_sit = (hold_s, hold_s)
                if args.restand_at is not None:
                    stand_cmd.restand_fraction = 1.0
                    q_hold = max(0.0, float(args.restand_at) - float(args.sit_at) - float(stand_cmd.rise_time))
                    stand_cmd.quad_hold_before_restand = (q_hold, q_hold)
                else:
                    stand_cmd.restand_fraction = 0.0
            else:
                stand_cmd.sit_fraction = 0.0
                stand_cmd.restand_fraction = 0.0
        if hasattr(stand_cmd, "vx_range") and args.command is not None:
            stand_cmd.vx_range = (float(args.command[0]), float(args.command[0]))
            stand_cmd.vy_range = (float(args.command[1]), float(args.command[1]))
            stand_cmd.yaw_range = (float(args.command[2]), float(args.command[2]))
            stand_cmd.standing_fraction = 0.0
            stand_cmd.velocity_change_interval = (1.0e9, 1.0e9)
        cfg.events.pop("push_robot", None)
        if "reset_robot" in cfg.events:
            cfg.events["reset_robot"].params = {"xy_range": (0.0, 0.0), "yaw_range": (0.0, 0.0), "joint_noise": 0.0}
        if "randomize_motors" in cfg.events:
            cfg.events["randomize_motors"].params = {"kp_range": (1.0, 1.0), "kd_range": (1.0, 1.0), "min_lag": 0, "max_lag": 0}

    is_stairs = False
    if not is_go2_stand:
        from mj_lab.robots.flamingo_light.backups.stairs.stairs_env_cfg import (
            FlamingoLightStairsEnvCfg,
            set_stair_num_steps,
            set_stair_tread_range,
        )
        from mj_lab.robots.flamingo_light.stairs.stair_cfg import (
            FlamingoStairEnvCfg,
            configure_stair_terrain,
        )

        if isinstance(cfg, FlamingoStairEnvCfg):
            is_stairs = True
            configure_stair_terrain(
                cfg,
                num_steps=args.stair_num_steps,
                tread_min=args.stair_tread[0] if args.stair_tread is not None else None,
                tread_max=args.stair_tread[1] if args.stair_tread is not None else None,
            )
            if args.terrain_level is not None:
                cfg.curriculum = {}
        elif isinstance(cfg, FlamingoLightStairsEnvCfg):
            is_stairs = True
            if args.stair_num_steps is not None:
                set_stair_num_steps(cfg, args.stair_num_steps)
            if args.stair_tread is not None:
                set_stair_tread_range(cfg, args.stair_tread[0], args.stair_tread[1])
            if args.terrain_level is not None:
                cfg.curriculum = {}
    if args.command is not None and "base_velocity" in cfg.commands:
        v = cfg.commands["base_velocity"]
        v.lin_vel_x = (args.command[0], args.command[0])
        v.lin_vel_y = (args.command[1], args.command[1])
        v.ang_vel_z = (args.command[2], args.command[2])
        if hasattr(v, "climb_lin_vel_x"):
            v.climb_lin_vel_x = (args.command[0], args.command[0])
        v.rel_standing_envs = 0.0
        v.rel_straight_envs = 0.0

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.lab_api.math import euler_xyz_from_quat

    raw = ManagerBasedRlEnv(cfg, device=str(device), render_mode="rgb_array" if args.video else None)
    writer = None
    try:
        if is_stairs and args.terrain_level is not None and raw.scene.terrain.terrain_origins is not None:
            num_rows = raw.scene.terrain.terrain_origins.shape[0]
            if not 0 <= args.terrain_level < num_rows:
                parser.error(f"--terrain-level must be in [0, {num_rows - 1}]")
            raw.scene.terrain.terrain_levels[:] = args.terrain_level
            raw.scene.terrain.terrain_types[:] = 0
            raw.scene.terrain.env_origins[:] = raw.scene.terrain.terrain_origins[args.terrain_level, 0]

        obs_dict, _ = raw.reset()
        obs = obs_dict["policy"]
        if args.video:
            import imageio.v2 as imageio
            from PIL import Image, ImageDraw

            args.video.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(str(args.video), fps=round(1.0 / raw.step_dt), codec="libx264", pixelformat="yuv420p")

        terminated_ever = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
        max_dx = torch.zeros(args.num_envs, device=device)
        max_dz = torch.zeros(args.num_envs, device=device)
        reward_sum = 0.0

        for step in range(1, args.steps + 1):
            with torch.no_grad():
                actions = policy(obs).clamp(-1.0, 1.0)
            obs_dict, rew, terminated, truncated, _ = raw.step(actions)
            obs = obs_dict["policy"]
            reward_sum += float(rew.mean().item())
            data = raw.scene["robot"].data
            rel = data.root_link_pos_w - raw.scene.env_origins
            max_dx = torch.maximum(max_dx, rel[:, 0])
            max_dz = torch.maximum(max_dz, rel[:, 2])
            terminated_ever |= terminated

            done_ids = (terminated | truncated).nonzero(as_tuple=False).flatten()
            if len(done_ids):
                r_obs, _ = raw.reset(env_ids=done_ids)
                obs = obs.clone()
                obs[done_ids] = r_obs["policy"][done_ids]

            if writer is not None:
                frame = raw.render()
                _, pitch, _ = euler_xyz_from_quat(data.root_link_quat_w)
                canvas = Image.fromarray(frame)
                draw = ImageDraw.Draw(canvas)
                draw.rectangle((8, 8, 460, 74), fill=(0, 0, 0))
                if is_go2_stand:
                    st = raw.command_manager.get_term("stand")
                    ref_h = float(st.reference_height()[0])
                    gb_x = max(-1.0, min(1.0, float(data.projected_gravity_b[0, 0])))
                    pitch_deg = math.degrees(math.asin(gb_x))
                    if hasattr(st, "velocity"):
                        from mj_lab.robots.go2 import mdp as go2_mdp

                        hv = go2_mdp.heading_velocity(raw)[0]
                        draw.text(
                            (14, 14),
                            f"GO2 WALK SAC++ | mode={int(st.mode_active[0])} prog={float(st.progress[0]):.2f} ready={int(st.ever_ready[0])}",
                            fill=(255, 255, 255),
                        )
                        draw.text(
                            (14, 34),
                            f"vx={float(hv[0]):+.2f} (cmd {float(st.velocity[0, 0]):+.2f}) wz={float(hv[2]):+.2f} (cmd {float(st.velocity[0, 2]):+.2f}) z={float(rel[0, 2]):.2f}m",
                            fill=(255, 255, 255),
                        )
                    else:
                        draw.text(
                            (14, 14),
                            f"GO2 BIPEDAL SAC++ | mode={int(st.mode_active[0])} prog={float(st.progress[0]):.2f} ready={int(st.ever_ready[0])}",
                            fill=(255, 255, 255),
                        )
                        draw.text(
                            (14, 34),
                            f"z={float(rel[0, 2]):.3f}m (ref {ref_h:.3f}m) | pitch={pitch_deg:+.1f} deg",
                            fill=(255, 255, 255),
                        )
                else:
                    vx = float(data.root_link_lin_vel_b[0, 0])
                    cmd_vx = float(raw.command_manager.get_command("base_velocity")[0, 0])
                    lvl = int(raw.scene.terrain.terrain_levels[0]) if is_stairs and raw.scene.terrain.terrain_levels is not None else -1
                    draw.text(
                        (14, 14),
                        f"FLAMINGO SAC++ | L{lvl} | x={float(rel[0, 0]):+.2f}m z={float(rel[0, 2]):+.2f}m",
                        fill=(255, 255, 255),
                    )
                    draw.text(
                        (14, 34),
                        f"vx={vx:+.2f} (cmd {cmd_vx:+.2f}) m/s | pitch={math.degrees(float(pitch[0])):+.1f} deg",
                        fill=(255, 255, 255),
                    )
                draw.text((14, 54), f"t={step * raw.step_dt:.2f}s | term={int(terminated[0])}", fill=(255, 255, 255))
                writer.append_data(np.asarray(canvas))

        if is_go2_stand:
            st = raw.command_manager.get_term("stand")
            print(
                f"[PLAY GO2] steps={args.steps} envs={args.num_envs} "
                f"mean_rew={reward_sum / args.steps:.4f} "
                f"survive_rate={float((~terminated_ever).float().mean()) * 100:.1f}% "
                f"ready_rate={float(st.ever_ready.float().mean()) * 100:.1f}% "
                f"max_z_mean={float(max_dz.mean()):.3f}m"
            )
        else:
            print(
                f"[PLAY] steps={args.steps} envs={args.num_envs} "
                f"mean_rew={reward_sum / args.steps:.4f} "
                f"survive_rate={float((~terminated_ever).float().mean()) * 100:.1f}% "
                f"max_dx_mean={float(max_dx.mean()):.2f}m max_dz_mean={float(max_dz.mean()):.2f}m"
            )
    finally:
        if writer is not None:
            writer.close()
        raw.close()


if __name__ == "__main__":
    main()
