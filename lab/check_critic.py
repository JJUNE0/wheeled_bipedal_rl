"""Compare all 75 Critic channels against the original mjlab flat_s2 functions/YAML."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lab/common")]
os.environ.setdefault(
    "FLAMINGO_ASSET_DIR",
    "/home/cocel/Desktop/bjy/wheeled_bipedal_rl/assets/flamingo_light_v01_2_2",
)

import torch
import yaml
from flamingo_common.critic import CRITIC_DIM, CRITIC_TERMS, observation
from flamingo_common.kernels import OBS_JOINTS

from mj_lab.robots.flamingo_light.stairs.stair_cfg import build_critic_obs


def main():
    torch.manual_seed(77)
    n = 8
    data = NS(
        **{
            k: torch.randn(n, 3)
            for k in [
                "root_link_lin_vel_b",
                "root_link_ang_vel_b",
                "projected_gravity_b",
            ]
        }
    )
    data.joint_pos = torch.randn(n, 4)
    data.joint_vel = torch.randn(n, 4)
    data.default_joint_pos = torch.randn(n, 4)
    data.default_joint_vel = torch.randn(n, 4)
    data.heading_w = torch.linspace(-9, 9, n)
    cmd = NS(
        wheel_error=torch.linspace(-1, 1, n),
        heading_integral=torch.randn(n, 2),
        anchor_set=torch.arange(n) % 2 == 0,
        heading_anchor=torch.randn(n),
        cfg=NS(wheel_error_clip_m=0.3),
    )
    distances = torch.rand(n, 32)
    distances[0, :2] = torch.tensor([-1, float("inf")])
    scan = NS(
        distances=distances,
        frame_pos_w=torch.rand(n, 1, 3),
        hit_pos_w=torch.rand(n, 32, 3),
    )
    heights = torch.randn(n, 2)
    heights[0] = torch.tensor([float("nan"), float("inf")])
    feet = NS(force=torch.randn(n, 2, 3) * 100, current_air_time=torch.randn(n, 2) * 3)
    feet.force[0, 0] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    casters = NS(force=torch.randn(n, 4, 3) * 100)
    commands = torch.randn(n, 3)
    env = NS(
        num_envs=n,
        scene={
            "robot": NS(data=data, joint_names=list(OBS_JOINTS)),
            "terrain_scan": NS(data=scan, cfg=NS(max_distance=3.0)),
            "wheel_height_scan": NS(data=NS(heights=heights)),
            "feet": NS(data=feet),
            "casters": NS(data=casters),
        },
        command_manager=NS(get_term=lambda _: cmd, get_command=lambda _: commands),
        action_manager=NS(action=torch.randn(n, 4)),
    )
    reference = build_critic_obs()
    saved = Path(
        "/home/cocel/Desktop/bjy/wheeled_bipedal_rl/mj_lab/logs/sacpp/mjlab_flamingo_v73_flat__flamingo_v73_flat_s2__42/mjlab_env.yaml"
    )
    saved_terms = yaml.safe_load(saved.read_text())["observations"]["critic"]["terms"]
    assert list(saved_terms) == list(reference.terms) == [t[0] for t in CRITIC_TERMS]
    expected, layout, offset = [], [], 0
    for name, width, scale, clip, _ in CRITIC_TERMS:
        cfg = reference.terms[name]
        actual_scale = saved_terms[name]["scale"]
        assert (1.0 if actual_scale is None else actual_scale) == (
            list(scale) if isinstance(scale, tuple) else scale
        )
        assert saved_terms[name]["clip"] == list(clip)
        value = cfg.func(env, **cfg.params).clamp(*cfg.clip)
        if cfg.scale is not None:
            value = value * torch.as_tensor(cfg.scale)
        assert value.shape == (n, width)
        expected.append(value)
        layout.append({"name": name, "start": offset, "end_exclusive": offset + width})
        offset += width
    expected = torch.cat(expected, 1)
    actual = observation(env)
    assert actual.shape == (n, CRITIC_DIM) == (n, 75)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    result = {
        "pass": True,
        "critic_dim": CRITIC_DIM,
        "max_error": float((actual - expected).abs().max()),
        "layout": layout,
    }
    out = ROOT / "lab/logs/checks/critic75_parity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
