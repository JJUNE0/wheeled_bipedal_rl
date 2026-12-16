"""Native mjlab (MuJoCo Warp) environment wrappers for SAC++ / TD3++.

Supports both single-task mjlab environments (MjLabEnv) and multi-scene mixed
environments (MixedMjLabEnv, e.g. 80% blind stairs + 20% flat driving) while
exposing the exact interface expected by sacpp/core/trainer.py:
- auto_reset=False so terminal observations passed in infos["observations"]["raw"]
  are the true pre-reset terminal states (exact n-step / Bellman bootstrap).
- snapshot_curriculum() / restore_curriculum() so periodic in-place evaluation
  never perturbs terrain curriculum progress.
- extra_logs() for terrain curriculum levels and per-subtask mix metrics.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import cloudpickle
import torch
import yaml


def _plain(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (Path, Enum)):
        return str(value)
    if callable(value):
        return value.__module__ + ":" + value.__qualname__
    if isinstance(value, slice):
        return {"slice": [value.start, value.stop, value.step]}
    return value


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


class MjLabEnv:
    """Single-scene mjlab wrapper compatible with sacpp/core/trainer.py."""

    supports_preserve_curriculum = True

    def __init__(self, cfg, device: str, action_bounds: float | None = None):
        from mjlab.envs import ManagerBasedRlEnv

        if cfg.auto_reset:
            raise ValueError("MjLabEnv requires cfg.auto_reset=False for true terminal observations")
        self.cfg = cfg
        self.raw = ManagerBasedRlEnv(cfg, device=device)
        self.envs = None  # Disable IsaacLab-specific EvalTermTracker; use extra_logs() instead.
        self.device = torch.device(self.raw.device)
        self.num_envs = int(self.raw.num_envs)
        self.max_episode_steps = int(self.raw.max_episode_length)
        self.action_bounds = action_bounds

        obs_dict, _ = self.raw.reset()
        self.num_obs = int(obs_dict["policy"].shape[1])
        self.asymmetric_obs = "critic" in obs_dict
        self.num_privileged_obs = int(obs_dict["critic"].shape[1]) if self.asymmetric_obs else 0
        self.num_actions = int(self.raw.action_manager.total_action_dim)
        self._last_info_log: dict[str, float] = {}
        self._nan_reset_count: int = 0

    def _extract_obs(self, obs_dict, *, check_finite: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        obs = obs_dict["policy"].detach().clone()
        critic_obs = obs_dict["critic"].detach().clone() if self.asymmetric_obs else None
        if check_finite:
            if not torch.isfinite(obs).all():
                raise ValueError("Non-finite policy observations from mjlab")
            if critic_obs is not None and not torch.isfinite(critic_obs).all():
                raise ValueError("Non-finite critic observations from mjlab")
        return obs, critic_obs

    def reset(self, random_start_init: bool = True, preserve_curriculum: bool = False) -> torch.Tensor:
        obs, _ = self.reset_with_critic_obs(
            random_start_init=random_start_init,
            preserve_curriculum=preserve_curriculum,
        )
        return obs

    def reset_with_critic_obs(
        self,
        random_start_init: bool = True,
        preserve_curriculum: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if preserve_curriculum:
            snap = self.snapshot_curriculum()
            saved_counter = int(self.raw.common_step_counter)
            self.raw.common_step_counter = 0
            try:
                obs_dict, _ = self.raw.reset()
            finally:
                self.restore_curriculum(snap)
                self.raw.common_step_counter = saved_counter
        else:
            obs_dict, _ = self.raw.reset()
        if random_start_init:
            # Keep curriculum tasks (e.g. stairs) near episode start so stagger never forces early
            # timeouts that falsely trigger distance-based demotions.
            has_curriculum = bool(getattr(self.raw.cfg, "curriculum", None))
            max_stagger = (
                max(1, int(self.max_episode_steps * 0.15))
                if has_curriculum
                else max(1, int(self.max_episode_steps))
            )
            self.raw.episode_length_buf = torch.randint_like(
                self.raw.episode_length_buf, high=max_stagger
            )
        return self._extract_obs(obs_dict)

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        if actions.shape != (self.num_envs, self.num_actions) or not torch.isfinite(actions).all():
            raise ValueError(f"Invalid actions shape/values: {tuple(actions.shape)}")
        applied = actions.detach().to(self.device).clamp(-1.0, 1.0)
        if self.action_bounds is not None and self.action_bounds != 1.0:
            applied = applied * self.action_bounds

        obs_dict, rew, terminated, truncated, extras = self.raw.step(applied)
        rew = rew.detach().clone()
        terminated = terminated.detach().clone()
        truncated = truncated.detach().clone()

        terminal_obs, terminal_critic = self._extract_obs(obs_dict, check_finite=False)
        bad = (~torch.isfinite(terminal_obs).all(dim=1)) | (~torch.isfinite(rew))
        if terminal_critic is not None:
            bad |= ~torch.isfinite(terminal_critic).all(dim=1)
        if bad.any():
            bad_frac = float(bad.float().mean().item())
            if bad_frac > 0.05:
                raise ValueError(f"Widespread non-finite mjlab step ({bad_frac * 100:.1f}% of envs)")
            self._nan_reset_count += int(bad.sum().item())
            terminal_obs = torch.nan_to_num(terminal_obs, nan=0.0, posinf=10.0, neginf=-10.0)
            if terminal_critic is not None:
                terminal_critic = torch.nan_to_num(terminal_critic, nan=0.0, posinf=10.0, neginf=-10.0)
            rew = torch.where(bad, torch.zeros_like(rew), torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0))
            terminated = terminated | bad

        dones_bool = terminated | truncated
        dones = dones_bool.to(dtype=torch.long)

        log_dict = dict(extras.get("log", {})) if isinstance(extras, dict) else {}
        caster_metrics = {}
        if "caster_step_progress" in self.raw.cfg.rewards:
            term = self.raw.reward_manager.get_term_cfg("caster_step_progress").func
            caster_metrics = {
                name: getattr(term, name).clone() for name in ("supported", "supported_lift", "first_landed", "second_landed", "cleared")
            }
        ids = dones_bool.nonzero(as_tuple=False).flatten()
        if len(ids):
            reset_obs_dict, reset_extras = self.raw.reset(env_ids=ids)
            if isinstance(reset_extras, dict):
                log_dict.update(reset_extras.get("log", {}))
            r_obs, r_critic = self._extract_obs(reset_obs_dict, check_finite=False)
            r_obs_ids = r_obs[ids]
            if not torch.isfinite(r_obs_ids).all():
                self._nan_reset_count += int((~torch.isfinite(r_obs_ids).all(dim=1)).sum().item())
                r_obs_ids = torch.nan_to_num(r_obs_ids, nan=0.0, posinf=10.0, neginf=-10.0)
            next_obs = terminal_obs.clone()
            next_obs[ids] = r_obs_ids
            if self.asymmetric_obs:
                r_critic_ids = r_critic[ids]
                if not torch.isfinite(r_critic_ids).all():
                    self._nan_reset_count += int((~torch.isfinite(r_critic_ids).all(dim=1)).sum().item())
                    r_critic_ids = torch.nan_to_num(r_critic_ids, nan=0.0, posinf=10.0, neginf=-10.0)
                next_critic = terminal_critic.clone()
                next_critic[ids] = r_critic_ids
            else:
                next_critic = None
        else:
            next_obs = terminal_obs.clone()
            next_critic = terminal_critic.clone() if self.asymmetric_obs else None

        for k, v in log_dict.items():
            if isinstance(v, (int, float)):
                fv = float(v)
            elif torch.is_tensor(v) and v.numel() == 1:
                fv = float(v.detach().item())
            else:
                continue
            if fv == fv and abs(fv) < 1e30:
                self._last_info_log[f"env/{k}"] = fv

        info_ret = {
            "time_outs": truncated,
            "observations": {
                "critic": next_critic,
                "raw": {
                    "obs": terminal_obs,
                    "critic_obs": terminal_critic,
                },
            },
            "terminated": terminated,
            "caster_step_metrics": caster_metrics,
        }
        return next_obs, rew, dones, info_ret

    def snapshot_curriculum(self) -> dict[str, Any]:
        terrain = getattr(self.raw.scene, "terrain", None)
        snap: dict[str, Any] = {"common_step_counter": int(self.raw.common_step_counter)}
        if terrain is not None and getattr(terrain, "terrain_levels", None) is not None:
            snap["terrain_levels"] = terrain.terrain_levels.detach().clone()
            snap["terrain_types"] = terrain.terrain_types.detach().clone()
            snap["env_origins"] = terrain.env_origins.detach().clone()
        return snap

    def restore_curriculum(self, snap: dict[str, Any]) -> None:
        self.raw.common_step_counter = int(snap["common_step_counter"])
        terrain = getattr(self.raw.scene, "terrain", None)
        if terrain is not None and "terrain_levels" in snap:
            terrain.terrain_levels.copy_(snap["terrain_levels"])
            terrain.terrain_types.copy_(snap["terrain_types"])
            terrain.env_origins.copy_(snap["env_origins"])

    def set_eval_mode(self, enabled: bool) -> None:
        if "stand" not in getattr(self.raw.cfg, "commands", {}):
            return
        stand_term = self.raw.command_manager.get_term("stand")
        stand_cmd = stand_term.cfg
        is_walk = hasattr(stand_term, "eval_profile")
        if enabled:
            self._saved_stand_eval_cfg = (
                stand_cmd.upright_reset_fraction,
                stand_cmd.transition_reset_fraction,
                stand_cmd.quadruped_fraction,
                stand_cmd.mode_delay,
                stand_cmd.sit_fraction,
                stand_cmd.stand_hold_before_sit,
                stand_cmd.restand_fraction,
                stand_cmd.quad_hold_before_restand,
            )
            stand_cmd.upright_reset_fraction = 0.0
            stand_cmd.transition_reset_fraction = 0.0
            stand_cmd.quadruped_fraction = 0.0
            stand_cmd.mode_delay = (1.5, 1.5)
            stand_cmd.sit_fraction = 1.0
            if is_walk:
                # 20s walk eval: rise 1.5..4.0s -> walk +0.45 m/s -> turn -> decel -> sit @15.0s -> 4-leg hold
                stand_cmd.stand_hold_before_sit = (11.0, 11.0)
                stand_cmd.restand_fraction = 0.0
                stand_term.eval_profile = True
            else:
                # 16s stand/sit eval: rise 1.5..4.0s -> hold 3s -> sit 7.0..9.5s -> hold 2s -> re-stand 11.5..14.0s
                stand_cmd.stand_hold_before_sit = (3.0, 3.0)
                stand_cmd.restand_fraction = 1.0
                stand_cmd.quad_hold_before_restand = (2.0, 2.0)
        elif hasattr(self, "_saved_stand_eval_cfg"):
            (
                stand_cmd.upright_reset_fraction,
                stand_cmd.transition_reset_fraction,
                stand_cmd.quadruped_fraction,
                stand_cmd.mode_delay,
                stand_cmd.sit_fraction,
                stand_cmd.stand_hold_before_sit,
                stand_cmd.restand_fraction,
                stand_cmd.quad_hold_before_restand,
            ) = self._saved_stand_eval_cfg
            if is_walk:
                stand_term.eval_profile = False
            del self._saved_stand_eval_cfg

    def extra_logs(self) -> dict[str, float]:
        out = dict(self._last_info_log)
        out["env/nan_reset_count"] = float(self._nan_reset_count)
        out.update(_terrain_level_metrics(self.raw))
        if "stand" in getattr(self.raw.cfg, "commands", {}):
            from mj_lab.robots.go2 import mdp as go2_mdp

            st = self.raw.command_manager.get_term("stand")
            out["stand/live_upright_frac"] = float(go2_mdp.is_upright(self.raw).float().mean())
            out["stand/live_both_rear_frac"] = float(go2_mdp.both_rear_support(self.raw).mean())
            out["stand/live_ready_frac"] = float(st.ever_ready.float().mean())
            out["stand/live_height_m"] = float(go2_mdp.height(self.raw).mean())
            if hasattr(st, "velocity"):
                hv = go2_mdp.heading_velocity(self.raw)
                armed = st.ever_ready & st.mode_active
                if armed.any():
                    out["walk/live_vx_err"] = float((hv[armed, 0] - st.velocity[armed, 0]).abs().mean())
                    out["walk/live_wz_err"] = float((hv[armed, 2] - st.velocity[armed, 2]).abs().mean())
                else:
                    out["walk/live_vx_err"] = 0.0
                    out["walk/live_wz_err"] = 0.0
        return out

    def save_env_files(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "env.pkl").open("wb") as stream:
            cloudpickle.dump(self.cfg, stream)
        (out_dir / "mjlab_env.yaml").write_text(yaml.safe_dump(_plain(self.cfg), sort_keys=False))

    def close(self) -> None:
        self.raw.close()


class MixedMjLabEnv:
    """Concatenate multiple MjLabEnv scenes (e.g. 80% stairs + 20% flat) along the env axis."""

    supports_preserve_curriculum = True

    def __init__(self, tasks: dict[str, MjLabEnv]):
        self.tasks = dict(tasks)
        envs = list(self.tasks.values())
        primary = envs[0]
        for name, env in self.tasks.items():
            for attr in ("num_obs", "num_privileged_obs", "asymmetric_obs", "num_actions", "device"):
                if getattr(env, attr) != getattr(primary, attr):
                    raise ValueError(f"Mixed task {name!r} differs in {attr}: {getattr(env, attr)} != {getattr(primary, attr)}")
        self.primary_name = next(iter(self.tasks))
        self.primary = primary
        self.cfg = primary.cfg
        self.envs = None
        self.device = primary.device
        self.num_obs = primary.num_obs
        self.asymmetric_obs = primary.asymmetric_obs
        self.num_privileged_obs = primary.num_privileged_obs
        self.num_actions = primary.num_actions
        self.max_episode_steps = max(e.max_episode_steps for e in envs)

        self.slices: dict[str, slice] = {}
        start = 0
        for name, env in self.tasks.items():
            self.slices[name] = slice(start, start + env.num_envs)
            start += env.num_envs
        self.num_envs = start
        self._last_mix_logs: dict[str, float] = {}

    def reset(self, random_start_init: bool = True, preserve_curriculum: bool = False) -> torch.Tensor:
        obs, _ = self.reset_with_critic_obs(
            random_start_init=random_start_init,
            preserve_curriculum=preserve_curriculum,
        )
        return obs

    def reset_with_critic_obs(
        self,
        random_start_init: bool = True,
        preserve_curriculum: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        obs_list, critic_list = [], []
        for env in self.tasks.values():
            o, co = env.reset_with_critic_obs(
                random_start_init=random_start_init,
                preserve_curriculum=preserve_curriculum,
            )
            obs_list.append(o)
            if self.asymmetric_obs:
                critic_list.append(co)
        obs = torch.cat(obs_list, dim=0)
        critic_obs = torch.cat(critic_list, dim=0) if self.asymmetric_obs else None
        return obs, critic_obs

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        if actions.shape != (self.num_envs, self.num_actions):
            raise ValueError(f"Invalid mixed actions shape: {tuple(actions.shape)}")
        obs_list, rew_list, done_list, trunc_list = [], [], [], []
        critic_list, raw_obs_list, raw_critic_list = [], [], []
        mix_logs: dict[str, float] = {}

        for name, env in self.tasks.items():
            o, r, d, info = env.step(actions[self.slices[name]])
            obs_list.append(o)
            rew_list.append(r)
            done_list.append(d)
            trunc_list.append(info["time_outs"])
            raw_obs_list.append(info["observations"]["raw"]["obs"])
            if self.asymmetric_obs:
                critic_list.append(info["observations"]["critic"])
                raw_critic_list.append(info["observations"]["raw"]["critic_obs"])
            mix_logs[f"Mix/{name}_reward_mean"] = float(r.mean().item())
            mix_logs[f"Mix/{name}_terminated_frac"] = float(info["terminated"].float().mean().item())

        self._last_mix_logs = mix_logs
        info_ret = {
            "time_outs": torch.cat(trunc_list, dim=0),
            "observations": {
                "critic": torch.cat(critic_list, dim=0) if self.asymmetric_obs else None,
                "raw": {
                    "obs": torch.cat(raw_obs_list, dim=0),
                    "critic_obs": torch.cat(raw_critic_list, dim=0) if self.asymmetric_obs else None,
                },
            },
        }
        return (
            torch.cat(obs_list, dim=0),
            torch.cat(rew_list, dim=0),
            torch.cat(done_list, dim=0),
            info_ret,
        )

    def snapshot_curriculum(self) -> dict[str, Any]:
        return {name: env.snapshot_curriculum() for name, env in self.tasks.items()}

    def restore_curriculum(self, snap: dict[str, Any]) -> None:
        for name, env in self.tasks.items():
            if name in snap:
                env.restore_curriculum(snap[name])

    def extra_logs(self) -> dict[str, float]:
        out = dict(self._last_mix_logs)
        for name, env in self.tasks.items():
            prefix = "" if name == self.primary_name else f"{name}/"
            for k, v in env.extra_logs().items():
                out[prefix + k] = v
        return out

    def save_env_files(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        self.primary.save_env_files(out_dir)
        for name, env in self.tasks.items():
            if name != self.primary_name:
                env.save_env_files(out_dir / name)

    def close(self) -> None:
        for env in self.tasks.values():
            env.close()


def _apply_flamingo_overrides(cfg, args) -> None:
    from mj_lab.robots.flamingo_light.backups.stairs.contact_lift import configure_contact_lift
    from mj_lab.robots.flamingo_light.backups.stairs.real_hw_cfg import (
        V71_DEFAULT_SHOULDER_Q,
        V71_DELAY_MAX_LAG,
        V71_DELAY_MIN_LAG,
        V71_NOMINAL_BASE_HEIGHT,
        FlamingoLightFlatRealEnvCfg,
        FlamingoLightFlatRealV71EnvCfg,
        FlamingoLightFlatRealV72EnvCfg,
        FlamingoLightStairsRealEnvCfg,
        FlamingoLightStairsRealV71EnvCfg,
        FlamingoLightStairsRealV72EnvCfg,
        real_hw_robot_cfg,
    )
    from mj_lab.robots.flamingo_light.backups.stairs.real_v73_cfg import (
        FlamingoLightFlatRealV73EnvCfg,
        FlamingoLightStairsRealV73EnvCfg,
        configure_v73_robot,
    )
    from mj_lab.robots.flamingo_light.backups.stairs.stairs_env_cfg import (
        FlamingoLightStairsEnvCfg,
        set_stair_levels,
        set_stair_num_steps,
        set_stair_tread_range,
    )
    from mj_lab.robots.flamingo_light.common.robot_cfg import robot_cfg

    if isinstance(cfg, (FlamingoLightStairsRealV73EnvCfg, FlamingoLightFlatRealV73EnvCfg)):
        configure_v73_robot(
            cfg,
            shoulder_kp=args.shoulder_kp,
            shoulder_kd=args.shoulder_kd,
            shoulder_effort=args.shoulder_effort,
            wheel_kd=args.wheel_kd,
            wheel_effort=args.wheel_effort,
        )
    elif isinstance(cfg, (FlamingoLightStairsRealV72EnvCfg, FlamingoLightFlatRealV72EnvCfg)):
        cfg.scene.entities["robot"] = real_hw_robot_cfg(
            shoulder_kp=getattr(args, "shoulder_kp", 90.0),
            shoulder_kd=getattr(args, "shoulder_kd", 1.5),
            shoulder_effort=getattr(args, "shoulder_effort", 30.0),
            wheel_kd=getattr(args, "wheel_kd", 1.0),
            wheel_effort=getattr(args, "wheel_effort", 17.0),
            default_shoulder_q=V71_DEFAULT_SHOULDER_Q,
            nominal_base_height=V71_NOMINAL_BASE_HEIGHT,
            delay_min_lag=V71_DELAY_MIN_LAG,
            delay_max_lag=V71_DELAY_MAX_LAG,
        )
    elif isinstance(cfg, (FlamingoLightStairsRealV71EnvCfg, FlamingoLightFlatRealV71EnvCfg)):
        cfg.scene.entities["robot"] = real_hw_robot_cfg(
            shoulder_kp=getattr(args, "shoulder_kp", 90.0),
            shoulder_kd=getattr(args, "shoulder_kd", 2.0),
            shoulder_effort=getattr(args, "shoulder_effort", 30.0),
            wheel_kd=getattr(args, "wheel_kd", 1.0),
            wheel_effort=getattr(args, "wheel_effort", 17.0),
            default_shoulder_q=V71_DEFAULT_SHOULDER_Q,
            nominal_base_height=V71_NOMINAL_BASE_HEIGHT,
            delay_min_lag=V71_DELAY_MIN_LAG,
            delay_max_lag=V71_DELAY_MAX_LAG,
        )
    elif isinstance(cfg, (FlamingoLightStairsRealEnvCfg, FlamingoLightFlatRealEnvCfg)):
        cfg.scene.entities["robot"] = real_hw_robot_cfg(
            shoulder_kp=getattr(args, "shoulder_kp", 80.0),
            shoulder_kd=getattr(args, "shoulder_kd", 1.8),
            shoulder_effort=getattr(args, "shoulder_effort", 30.0),
            wheel_kd=getattr(args, "wheel_kd", 0.75),
            wheel_effort=getattr(args, "wheel_effort", 17.0),
        )
    else:
        cfg.scene.entities["robot"] = robot_cfg(
            shoulder_kp=getattr(args, "shoulder_kp", 70.0),
            shoulder_kd=getattr(args, "shoulder_kd", 2.0),
            shoulder_effort=getattr(args, "shoulder_effort", 30.0),
            wheel_kd=getattr(args, "wheel_kd", 1.5),
            wheel_effort=getattr(args, "wheel_effort", 17.0),
        )
    if isinstance(cfg, FlamingoLightStairsEnvCfg):
        if not getattr(args, "stair_contact_lift", True):
            cfg.rewards.pop("riser_contact_lift", None)
        elif not isinstance(cfg, FlamingoLightStairsRealV73EnvCfg):
            if isinstance(cfg, FlamingoLightStairsRealV72EnvCfg):
                configure_contact_lift(cfg, force_n=8.0, window_s=0.60, lift_m=0.22, weight=18.0, require_both=True)
            else:
                configure_contact_lift(cfg)
        stair_count = getattr(args, "stair_num_steps", 10)
        set_stair_num_steps(cfg, stair_count)
        if isinstance(cfg, FlamingoLightStairsRealV73EnvCfg):
            cfg.curriculum["stairs_levels"].params["promotion_landings"] = min(3, stair_count)
        set_stair_levels(
            cfg,
            getattr(args, "stair_levels", 10),
            getattr(args, "stair_max_height", 0.16),
            min_height=getattr(args, "stair_min_height", None),
        )
        set_stair_tread_range(
            cfg,
            getattr(args, "stair_tread_min", 0.34),
            getattr(args, "stair_tread_max", 0.40),
        )
        cfg.scene.terrain.max_init_terrain_level = getattr(args, "stair_max_init_level", 2)


def _apply_go2_overrides(cfg, args) -> None:
    from mj_lab.robots.go2.robot_cfg import robot_cfg as go2_robot_cfg

    delay_min = int(getattr(args, "delay_min_lag", 0))
    delay_max = int(getattr(args, "delay_max_lag", 6))
    cfg.scene.entities["robot"] = go2_robot_cfg(
        hip_kp=getattr(args, "hip_kp", 45.0),
        hip_kd=getattr(args, "hip_kd", 1.2),
        hip_effort=getattr(args, "hip_effort", 23.7),
        knee_kp=getattr(args, "knee_kp", 80.0),
        knee_kd=getattr(args, "knee_kd", 2.0),
        knee_effort=getattr(args, "knee_effort", 45.43),
        delay_min_lag=delay_min,
        delay_max_lag=delay_max,
    )
    if "randomize_motors" in cfg.events:
        cfg.events["randomize_motors"].params["min_lag"] = delay_min
        cfg.events["randomize_motors"].params["max_lag"] = delay_max
    if "base_mass" in cfg.events:
        m_lo = float(getattr(args, "mass_add_min", -3.0))
        m_hi = float(getattr(args, "mass_add_max", 3.0))
        cfg.events["base_mass"].params["mass_add_range"] = (m_lo, m_hi)
    if "stand" in cfg.commands:
        stand_cmd = cfg.commands["stand"]
        if hasattr(args, "rise_time"):
            stand_cmd.rise_time = float(args.rise_time)
        if hasattr(args, "quadruped_fraction"):
            stand_cmd.quadruped_fraction = float(args.quadruped_fraction)
        if hasattr(args, "upright_reset_fraction"):
            stand_cmd.upright_reset_fraction = float(args.upright_reset_fraction)
        if hasattr(args, "transition_reset_fraction"):
            stand_cmd.transition_reset_fraction = float(args.transition_reset_fraction)


def make_mjlab_env(args, device: str):
    """Build a single or mixed mjlab environment from args.env_name ('mjlab:<task>')."""
    task = args.env_name.removeprefix("mjlab:")
    action_bounds = getattr(args, "action_bounds", 1.0)

    if task == "flamingo_chn4_flat":
        from mj_lab.robots.flamingo_light.flat_chn4_cfg import make_cfg
        cfg = make_cfg(
            args.num_envs,
            getattr(args, "domain_randomization", True),
            delay_min_lag=int(getattr(args, "delay_min_lag", 0)),
            delay_max_lag=int(getattr(args, "delay_max_lag", 3)),
            zero_command_oscillation_weight=getattr(args, "zero_command_oscillation_weight", None),
            zero_command_position_drift_weight=getattr(args, "zero_command_position_drift_weight", None),
            action_rate_l2_weight=getattr(args, "action_rate_l2_weight", None),
            termination_weight=getattr(args, "termination_weight", None),
            resampling_min_s=float(getattr(args, "resampling_min_s", 3.0)),
            resampling_max_s=float(getattr(args, "resampling_max_s", 5.0)),
            com_range=float(getattr(args, "com_range", 0.02)),
            lock_position_anchor=bool(getattr(args, "lock_position_anchor", False)),
        )
        cfg.episode_length_s=getattr(args,'episode_seconds',18.)
        cfg.seed=args.seed
        return MjLabEnv(cfg,device,action_bounds)

    if task == "flamingo_v73_chn4_stairs_mix":
        from mj_lab.robots.flamingo_light.stairs.v73_chn4_stairs_cfg import make_v73_chn4_stairs_mix_cfgs

        cfgs = make_v73_chn4_stairs_mix_cfgs(
            num_envs=args.num_envs,
            flat_fraction=getattr(args, "flat_fraction", 0.25),
            play=False,
            num_steps=getattr(args, "stair_num_steps", 10),
            stair_levels=getattr(args, "stair_levels", 8),
            stair_min_height=0.04 if getattr(args, "stair_min_height", None) is None else float(args.stair_min_height),
            stair_max_height=getattr(args, "stair_max_height", 0.18),
            stair_tread_min=getattr(args, "stair_tread_min", 0.28),
            stair_tread_max=getattr(args, "stair_tread_max", 0.38),
            stair_max_init_level=getattr(args, "stair_max_init_level", 2),
            shoulder_kp=getattr(args, "shoulder_kp", 81.5),
            shoulder_kd=getattr(args, "shoulder_kd", 1.12),
            shoulder_effort=getattr(args, "shoulder_effort", 35.0),
            shoulder_armature=getattr(args, "shoulder_armature", 0.040),
            shoulder_back_emf_slope=getattr(args, "shoulder_back_emf_slope", 1.65),
            wheel_kd=getattr(args, "wheel_kd", 0.84),
            wheel_effort=getattr(args, "wheel_effort", 17.0),
            delay_min_lag=getattr(args, "delay_min_lag", 0),
            delay_max_lag=getattr(args, "delay_max_lag", 3),
        )
        for i, cfg in enumerate(cfgs.values()):
            cfg.seed = args.seed + i
        return MixedMjLabEnv({name: MjLabEnv(cfg, device=device, action_bounds=action_bounds) for name, cfg in cfgs.items()})

    if task in ("flamingo_stair", "flamingo_stair_mix", "flamingo_v73_flat", "flamingo_v73_jump"):
        from mj_lab.robots.flamingo_light.stairs.stair_cfg import (
            FlamingoFlatEnvCfg,
            FlamingoStairEnvCfg,
            make_stair_mix_cfgs,
        )

        hw_kwargs = dict(
            shoulder_kp=getattr(args, "shoulder_kp", 86.3),
            shoulder_kd=getattr(args, "shoulder_kd", 1.2),
            shoulder_effort=getattr(args, "shoulder_effort", 30.0),
            wheel_kd=getattr(args, "wheel_kd", 0.92),
            wheel_effort=getattr(args, "wheel_effort", 17.0),
        )
        if task == "flamingo_v73_jump":
            from mj_lab.robots.flamingo_light.stairs.jump_cfg import FlamingoJumpEnvCfg

            cfg = FlamingoJumpEnvCfg(
                num_envs=args.num_envs,
                shoulder_armature=getattr(args, "shoulder_armature", 0.040),
                shoulder_back_emf_slope=getattr(args, "shoulder_back_emf_slope", 1.65),
                **hw_kwargs,
            )
            cfg.seed = args.seed
            return MjLabEnv(cfg, device=device, action_bounds=action_bounds)
        stair_kwargs = dict(
            num_steps=getattr(args, "stair_num_steps", 10),
            stair_levels=getattr(args, "stair_levels", 8),
            stair_min_height=0.06 if getattr(args, "stair_min_height", None) is None else float(args.stair_min_height),
            stair_max_height=getattr(args, "stair_max_height", 0.20),
            stair_tread_min=getattr(args, "stair_tread_min", 0.28),
            stair_tread_max=getattr(args, "stair_tread_max", 0.38),
            stair_max_init_level=getattr(args, "stair_max_init_level", 3),
            **hw_kwargs,
        )
        if task == "flamingo_stair":
            cfg = FlamingoStairEnvCfg(num_envs=args.num_envs, **stair_kwargs)
            cfg.seed = args.seed
            return MjLabEnv(cfg, device=device, action_bounds=action_bounds)
        if task == "flamingo_v73_flat":
            cfg = FlamingoFlatEnvCfg(num_envs=args.num_envs, **hw_kwargs)
            cfg.seed = args.seed
            return MjLabEnv(cfg, device=device, action_bounds=action_bounds)
        flat_fraction = getattr(args, "flat_fraction", 0.2)
        cfgs = make_stair_mix_cfgs(num_envs=args.num_envs, flat_fraction=flat_fraction, **stair_kwargs)
        for i, cfg in enumerate(cfgs.values()):
            cfg.seed = args.seed + i
        return MixedMjLabEnv({name: MjLabEnv(cfg, device=device, action_bounds=action_bounds) for name, cfg in cfgs.items()})

    if task == "flamingo_caster_step":
        from mj_lab.robots.flamingo_light.backups.stairs.caster_step_cfg import FlamingoCasterStepEnvCfg

        cfg = FlamingoCasterStepEnvCfg(num_envs=args.num_envs)
        cfg.seed = args.seed
        return MjLabEnv(cfg, device=device, action_bounds=action_bounds)

    if task in ("go2_bipedal_stand", "go2_bipedal_walk"):
        if task == "go2_bipedal_walk":
            from mj_lab.robots.go2.walk_env_cfg import Go2BipedalWalkEnvCfg

            cfg = Go2BipedalWalkEnvCfg(num_envs=args.num_envs, play=False, clap=getattr(args, "go2_clap", False))
        else:
            from mj_lab.robots.go2.stand_env_cfg import Go2BipedalStandEnvCfg

            cfg = Go2BipedalStandEnvCfg(num_envs=args.num_envs, play=False)
        cfg.seed = args.seed
        _apply_go2_overrides(cfg, args)
        return MjLabEnv(cfg, device=device, action_bounds=action_bounds)

    from mj_lab.robots.flamingo_light.backups.flat_env_cfg import FlamingoLightFlatEnvCfg
    from mj_lab.robots.flamingo_light.backups.stairs.real_hw_cfg import (
        make_stairs_real_mix_cfgs,
        make_stairs_real_v71_mix_cfgs,
        make_stairs_real_v72_mix_cfgs,
    )
    from mj_lab.robots.flamingo_light.backups.stairs.real_v73_cfg import (
        make_stairs_real_v73_flatfix_mix_cfgs,
        make_stairs_real_v73_mix_cfgs,
    )
    from mj_lab.robots.flamingo_light.backups.stairs.stairs_env_cfg import (
        FlamingoLightStairsBlindEnvCfg,
        FlamingoLightStairsEnvCfg,
    )
    from mj_lab.robots.flamingo_light.backups.stairs.stairs_flat_mix_cfg import make_stairs_flat_mix_cfgs

    mix_builders = {
        "flamingo_stairs_mix": make_stairs_flat_mix_cfgs,
        "flamingo_stairs_real_mix": make_stairs_real_mix_cfgs,
        "flamingo_stairs_real_v71_mix": make_stairs_real_v71_mix_cfgs,
        "flamingo_stairs_real_v72_mix": make_stairs_real_v72_mix_cfgs,
        "flamingo_stairs_real_v73_mix": make_stairs_real_v73_mix_cfgs,
        "flamingo_stairs_real_v73_stage3_mix": make_stairs_real_v73_mix_cfgs,
        "flamingo_stairs_real_v73_flatfix_mix": make_stairs_real_v73_flatfix_mix_cfgs,
    }
    if task in mix_builders:
        flat_fraction = getattr(args, "flat_fraction", 0.2)
        cfgs = mix_builders[task](num_envs=args.num_envs, flat_fraction=flat_fraction, play=False)
        for i, (name, cfg) in enumerate(cfgs.items()):
            cfg.seed = args.seed + i
            _apply_flamingo_overrides(cfg, args)
        return MixedMjLabEnv({name: MjLabEnv(cfg, device=device, action_bounds=action_bounds) for name, cfg in cfgs.items()})

    single_tasks = {
        "flamingo_stairs_blind": FlamingoLightStairsBlindEnvCfg,
        "flamingo_stairs": FlamingoLightStairsEnvCfg,
        "flamingo_flat": FlamingoLightFlatEnvCfg,
    }
    if task not in single_tasks:
        raise ValueError(
            f"Unknown mjlab task {task!r}; expected one of "
            f"{sorted(('go2_bipedal_stand', *single_tasks, *mix_builders))}"
        )
    cfg = single_tasks[task](num_envs=args.num_envs, play=False)
    cfg.seed = args.seed
    _apply_flamingo_overrides(cfg, args)
    return MjLabEnv(cfg, device=device, action_bounds=action_bounds)
