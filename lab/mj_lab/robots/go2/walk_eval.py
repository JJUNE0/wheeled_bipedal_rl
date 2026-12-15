"""Shared canonical 20-second walk+turn+sit evaluation harness for SAC++, FlashSAC, and PPO."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import torch


@torch.no_grad()
def evaluate_go2_walk_policy(
    raw_env,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    num_steps: int | None = None,
) -> dict[str, float]:
    """Run the exact 20s canonical 4-leg -> rise -> walk(+0.45) -> turn(+0.25,+0.55) -> decel -> sit benchmark.

    Temporarily switches `raw_env`'s RearWalkCommand into deterministic eval_profile mode,
    restoring training command parameters and resetting cleanly on exit.
    """
    from mj_lab.robots.go2 import mdp as go2_mdp

    device = torch.device(raw_env.device)
    n = int(raw_env.num_envs)
    max_steps = int(num_steps or raw_env.max_episode_length)
    st = raw_env.command_manager.get_term("stand")
    cmd_cfg = st.cfg

    saved_auto_reset = raw_env.cfg.auto_reset
    saved_cfg = (
        cmd_cfg.upright_reset_fraction,
        cmd_cfg.transition_reset_fraction,
        cmd_cfg.quadruped_fraction,
        cmd_cfg.mode_delay,
        cmd_cfg.sit_fraction,
        cmd_cfg.stand_hold_before_sit,
        cmd_cfg.restand_fraction,
        cmd_cfg.quad_hold_before_restand,
        bool(getattr(st, "eval_profile", False)),
    )
    saved_counter = int(raw_env.common_step_counter)

    raw_env.cfg.auto_reset = False
    cmd_cfg.upright_reset_fraction = 0.0
    cmd_cfg.transition_reset_fraction = 0.0
    cmd_cfg.quadruped_fraction = 0.0
    cmd_cfg.mode_delay = (1.5, 1.5)
    cmd_cfg.sit_fraction = 1.0
    cmd_cfg.stand_hold_before_sit = (11.0, 11.0)
    cmd_cfg.restand_fraction = 0.0
    st.eval_profile = True

    try:
        obs_dict, _ = raw_env.reset()
        obs = obs_dict["policy"]
        ep_ret = torch.zeros(n, device=device)
        ep_len = torch.zeros(n, device=device)
        done_mask = torch.zeros(n, dtype=torch.bool, device=device)
        ever_ready = torch.zeros(n, dtype=torch.bool, device=device)
        ever_landed = torch.zeros(n, dtype=torch.bool, device=device)
        vx_err_sum = torch.zeros(n, device=device)
        wz_err_sum = torch.zeros(n, device=device)
        armed_steps = torch.zeros(n, device=device)
        single_sup_sum = torch.zeros(n, device=device)
        swing_h_sum = torch.zeros(n, device=device)
        moving_steps = torch.zeros(n, device=device)

        for _ in range(max_steps):
            actions = policy_fn(obs).detach().to(device=device, dtype=torch.float32).clamp(-1.0, 1.0)

            ever_ready |= (~done_mask) & st.ever_stood
            ever_landed |= (~done_mask) & st.ever_landed_after_stand
            hv = go2_mdp.heading_velocity(raw_env)
            w_mask = ((~done_mask) & st.ever_ready & st.mode_active).float()
            vx_err_sum += w_mask * (hv[:, 0] - st.velocity[:, 0]).abs()
            wz_err_sum += w_mask * (hv[:, 2] - st.velocity[:, 2]).abs()
            armed_steps += w_mask
            m_mask = (
                (~done_mask)
                & st.ever_ready
                & st.mode_active
                & ((st.velocity[:, :2].norm(dim=-1) > 0.06) | (st.velocity[:, 2].abs() > 0.12))
            ).float()
            c_rear = go2_mdp.contacts(raw_env)[:, :2]
            single_sup_sum += m_mask * (c_rear.sum(dim=-1) == 1).float()
            rear_h = (
                go2_mdp.feet_pos_w(raw_env)[:, :2, 2]
                - raw_env.scene.env_origins[:, None, 2]
                - go2_mdp.FOOT_RADIUS
            ).clamp_min(0.0).max(dim=-1).values
            swing_h_sum += m_mask * rear_h
            moving_steps += m_mask

            obs_dict, rew, term, trunc, _ = raw_env.step(actions)
            dones = term | trunc
            ep_ret = torch.where(~done_mask, ep_ret + rew, ep_ret)
            ep_len = torch.where(~done_mask, ep_len + 1.0, ep_len)
            done_mask |= dones
            if done_mask.all():
                break
            obs = obs_dict["policy"]
            reset_ids = dones.nonzero(as_tuple=False).flatten()
            if len(reset_ids):
                r_obs_dict, _ = raw_env.reset(env_ids=reset_ids)
                obs = obs.clone()
                obs[reset_ids] = r_obs_dict["policy"][reset_ids]

        armed_total = float(armed_steps.sum().item())
        moving_total = float(moving_steps.sum().item())
        return {
            "eval_return": float(ep_ret.mean().item()),
            "eval_ep_len": float(ep_len.mean().item()),
            "eval_ready_rate": float(ever_ready.float().mean().item()),
            "eval_sit_land_rate": float(ever_landed.float().mean().item()),
            "eval_survive_rate": float((ep_len >= max_steps).float().mean().item()),
            "eval_vx_err": float((vx_err_sum.sum().item() / armed_total) if armed_total > 0 else float("nan")),
            "eval_wz_err": float((wz_err_sum.sum().item() / armed_total) if armed_total > 0 else float("nan")),
            "eval_single_sup": float((single_sup_sum.sum().item() / moving_total) if moving_total > 0 else float("nan")),
            "eval_swing_h": float((swing_h_sum.sum().item() / moving_total) if moving_total > 0 else float("nan")),
        }
    finally:
        (
            cmd_cfg.upright_reset_fraction,
            cmd_cfg.transition_reset_fraction,
            cmd_cfg.quadruped_fraction,
            cmd_cfg.mode_delay,
            cmd_cfg.sit_fraction,
            cmd_cfg.stand_hold_before_sit,
            cmd_cfg.restand_fraction,
            cmd_cfg.quad_hold_before_restand,
            st.eval_profile,
        ) = saved_cfg
        raw_env.cfg.auto_reset = saved_auto_reset
        raw_env.common_step_counter = saved_counter


def append_eval_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
