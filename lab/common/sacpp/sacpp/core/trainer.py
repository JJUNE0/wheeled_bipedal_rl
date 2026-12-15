# The shared training loop of SAC++ and TD3++ (co_gym core/: runner + learner).
#
# FastTD3's massively parallel training loop (fast_td3/train.py @229ed59, https://github.com/younggyoseo/FastTD3; MIT
# License, Copyright (c) 2025 Younggyo Seo; Seo et al., "FastTD3: Simple, Fast, and Capable Reinforcement Learning for
# Humanoid Control", 2025), with the algorithm-specific parts moved into an algorithm class (algorithms/sacpp.py,
# algorithms/td3pp.py). The trainer owns everything that is the same for both: settings, environments, observation and
# reward normalisation, replay, evaluation, torch.compile, the update schedule, logging (benchlog) and checkpoints.
#
# Settings, later wins: FastTD3's task defaults (config/hyperparams.py) -> the value support / atoms / reward normalisation
# set here -> the algorithm's preset (SAC++: --sacppmh_preset sacpp|report) -> flags given on the command line. Exception:
# FastTD3's --v_min / --v_max / --num_atoms / --reward_normalization are always overwritten here; change the support
# with --sacppmh_v_max / --sacppmh_num_atoms.
#
# Update schedule per vector step (after learning_starts): num_updates times {sample, normalise -> update_critic ->
# [SALE, every repr_delay critic updates] update_representation -> [policy_frequency] update_actor -> critic target ->
# representation target / refresh on the update clock}; then the representation target / refresh on the vector-step
# clock when the algorithm uses one (SAC++ report preset). The order is part of the reproducibility contract.
#
# IsaacLab only (FastTD3's HumanoidBench / MuJoCo Playground / MTBench branches and rendering are removed).
import math
import os
import sys

os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import random
import time

import tqdm
import numpy as np

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler

from tensordict import TensorDict

from sacpp.algorithms.sacpp import split_sacpp_argv
from sacpp.buffers.one_step import sample_one_step
from sacpp.buffers.host_obs import make_host_obs_buffer_class
from sacpp.buffers.replay import SimpleReplayBuffer
from sacpp.buffers.rmr import make_rmr_buffer_class
from sacpp.config.hyperparams import get_args
from sacpp.log import benchlog   # no-op unless $BENCH_OUT is set
from sacpp.networks.representation import split_representation_argv
from sacpp.utils import compile_cache
from sacpp.utils.checkpoint import mark_step, save_params
from sacpp.utils.distributional import beta_k
from sacpp.utils.eval_terms import EvalTermTracker
from sacpp.utils.normalization import EmpiricalNormalization, RewardNormalizer
from sacpp.utils.profile import PhaseTimer

torch.set_float32_matmul_precision("high")

__all__ = ["train"]


def train(algo_cls):
    """Run one training job of `algo_cls` (algorithms.SACPP or algorithms.TD3PP) with the command line in sys.argv."""
    # ------------------------------------------------------------------------------------------------ settings
    # the --td3r_* and --sacppmh_* flags are split off before FastTD3's own parser reads the rest
    argv0 = list(sys.argv)   # kept for presets: flags given explicitly win over them
    td3r_args, sys.argv = split_representation_argv(sys.argv)
    mh_args, sys.argv = split_sacpp_argv(sys.argv)
    args = get_args()
    # the multi-head critic's value support (and with it the reward normaliser's g_max unless --sacppmh_g_max) lives
    # in FastTD3's args; reward normalisation is always on
    args.v_min, args.v_max, args.num_atoms = -mh_args.v_max, mh_args.v_max, mh_args.num_atoms
    args.reward_normalization = True
    algo_cls.resolve_settings(args, mh_args, td3r_args, argv0)
    # UBOC's beta_K, computed once after the preset (as co_gym's constructors), times --sacppmh_uboc_scale (1 = the
    # report); K = 1 is allowed only with uboc_scale 0, so beta is 0 there (beta_K is undefined at K = 1)
    beta = beta_k(mh_args.num_critics) * mh_args.uboc_scale if mh_args.num_critics >= 2 else 0.0
    print(args)
    print(td3r_args)
    print(mh_args, f"beta_K={beta:.6f}")
    safe_env = args.env_name.replace(":", "_")
    run_name = f"{safe_env}__{args.exp_name}__{args.seed}"

    amp_enabled = args.amp and args.cuda and torch.cuda.is_available()
    amp_device_type = (
        "cuda"
        if args.cuda and torch.cuda.is_available()
        else "mps" if args.cuda and torch.backends.mps.is_available() else "cpu"
    )
    if (
        amp_enabled
        and amp_device_type == "cuda"
        and args.amp_dtype == "bf16"
        and torch.cuda.get_device_capability(args.device_rank)[0] < 8
    ):
        print(
            "[SAC++] CUDA device does not support bf16 (e.g. Colab T4); "
            "falling back to fp16 AMP + compile_mode='default'.",
            flush=True,
        )
        args.amp_dtype = "fp16"
        if args.compile and args.compile_mode == "reduce-overhead":
            args.compile_mode = "default"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16

    scaler = GradScaler(enabled=amp_enabled and amp_dtype == torch.float16)

    if args.use_wandb:
        import wandb

        wandb.init(
            project=args.project,
            name=run_name,
            config=vars(args),
            save_code=True,
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    if not args.cuda:
        device = torch.device("cpu")
    else:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{args.device_rank}")
        elif torch.backends.mps.is_available():
            device = torch.device(f"mps:{args.device_rank}")
        else:
            raise ValueError("No GPU available")
    print(f"Using device: {device}")

    # ------------------------------------------------------------------------------------------------ environments
    if args.env_name.startswith("mjlab:"):
        from sacpp.envs.mjlab_env import make_mjlab_env

        env_type = "mjlab"
        envs = make_mjlab_env(args, device=str(device))
        eval_envs = envs
    elif args.env_name.startswith(('newton:', 'physx:')):
        from flamingo_common.vector_env import FlamingoVectorEnv
        env_type = args.env_name.split(':')[0]
        envs = FlamingoVectorEnv(args,device=str(device))
        eval_envs = envs
    else:
        from sacpp.envs.isaaclab import IsaacLabEnv

        env_type = "isaaclab"
        envs = IsaacLabEnv(
            args.env_name,
            device.type,
            args.num_envs,
            args.seed,
            action_bounds=args.action_bounds,
        )
        eval_envs = envs

    ckpt_dir = os.path.join(args.save_dir, run_name) if env_type in ('mjlab','newton','physx') else "models"
    if hasattr(envs, "save_env_files"):
        envs.save_env_files(ckpt_dir)
    if args.env_name.endswith(':flamingo_chn4_flat'):
        # Backend construction consumes different RNG streams. Give all three
        # newly initialized learners the same network initialization seed.
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    n_act = envs.num_actions
    n_obs = envs.num_obs if type(envs.num_obs) == int else envs.num_obs[0]
    if envs.asymmetric_obs:
        n_critic_obs = (
            envs.num_privileged_obs
            if type(envs.num_privileged_obs) == int
            else envs.num_privileged_obs[0]
        )
    else:
        n_critic_obs = n_obs

    # ------------------------------------------------------------------------------------------------ normalisers
    if args.obs_normalization:
        obs_normalizer = EmpiricalNormalization(shape=n_obs, device=device)
        critic_obs_normalizer = EmpiricalNormalization(
            shape=n_critic_obs, device=device
        )
    else:
        obs_normalizer = nn.Identity()
        critic_obs_normalizer = nn.Identity()

    # FastTD3's RewardNormalizer (WarpSAC's g-trace) with g_max = v_max: rewards in the units of the support
    # (--sacppmh_g_max: a g_max apart from the support)
    reward_normalizer = RewardNormalizer(
        gamma=args.gamma,
        device=device,
        g_max=mh_args.reward_g_max(),
    )

    # ------------------------------------------------------------------------------------------------ algorithm
    algo = algo_cls(
        args, mh_args, td3r_args, beta,
        device=device, amp_enabled=amp_enabled, amp_device_type=amp_device_type, amp_dtype=amp_dtype, scaler=scaler,
        n_obs=n_obs, n_act=n_act, n_critic_obs=n_critic_obs, env_type=env_type, asymmetric_obs=envs.asymmetric_obs,
        reward_normalizer=reward_normalizer,
    )
    algo.build()

    # ------------------------------------------------------------------------------------------------ replay
    # recent-mixture replay (buffers/rmr.py) unless --sacppmh_rmr 0
    buffer_cls = (
        make_rmr_buffer_class(SimpleReplayBuffer, mh_args.rmr_rho, mh_args.rmr_lambda)
        if mh_args.rmr
        else SimpleReplayBuffer
    )
    if mh_args.replay_obs_host:
        # host replay (--sacppmh_replay_obs_host 1): observation arrays in host-mapped pinned RAM (buffers/host_obs.py)
        buffer_cls = make_host_obs_buffer_class(buffer_cls)
    rb = buffer_cls(
        n_env=args.num_envs,
        buffer_size=args.buffer_size,
        n_obs=n_obs,
        n_act=n_act,
        n_critic_obs=n_critic_obs,
        asymmetric_obs=envs.asymmetric_obs,
        n_steps=args.num_steps,
        gamma=args.gamma,
        device=device,
    )
    if mh_args.replay_obs_host:
        print(f"[replay] host-mapped observation arrays: {rb.host_obs_bytes / 2**30:.2f} GiB pinned host RAM", flush=True)

    # ------------------------------------------------------------------------------------------------ evaluation
    def evaluate():
        """(mean return, mean length, per-term summary): the summary holds each reward term's mean return and the share
        of envs ending with each termination term (utils/eval_terms.py; empty without IsaacLab's managers)."""
        curr_snap = (
            eval_envs.snapshot_curriculum()
            if eval_envs is envs and hasattr(eval_envs, "snapshot_curriculum")
            else None
        )
        if hasattr(eval_envs, "set_eval_mode"):
            eval_envs.set_eval_mode(True)
        try:
            num_eval_envs = eval_envs.num_envs
            episode_returns = torch.zeros(num_eval_envs, device=device)
            episode_lengths = torch.zeros(num_eval_envs, device=device)
            done_masks = torch.zeros(num_eval_envs, dtype=torch.bool, device=device)
            terms = EvalTermTracker(eval_envs, num_eval_envs, device)
            has_go2_stand = hasattr(eval_envs, "raw") and "stand" in getattr(eval_envs.raw.cfg, "commands", {})
            caster_metrics = {}
            if args.env_name == "mjlab:flamingo_caster_step":
                caster_metrics = {
                    name: torch.zeros_like(done_masks) for name in ("supported", "supported_lift", "first_landed", "second_landed", "cleared")
                }
            clap_metrics = {}
            if has_go2_stand and getattr(eval_envs.raw.cfg.commands["stand"], "clap_reference", ()):
                clap_metrics = {
                    name: torch.zeros_like(done_masks) for name in ("clap_sent", "clap_held", "clap_released")
                }
            ever_ready_eval = torch.zeros(num_eval_envs, dtype=torch.bool, device=device)
            ever_landed_eval = torch.zeros(num_eval_envs, dtype=torch.bool, device=device)
            ever_restood_eval = torch.zeros(num_eval_envs, dtype=torch.bool, device=device)
            both_rear_steps = torch.zeros(num_eval_envs, device=device)
            walk_vx_err_sum = torch.zeros(num_eval_envs, device=device)
            walk_wz_err_sum = torch.zeros(num_eval_envs, device=device)
            walk_armed_steps = torch.zeros(num_eval_envs, device=device)
            walk_single_sup_sum = torch.zeros(num_eval_envs, device=device)
            walk_swing_h_sum = torch.zeros(num_eval_envs, device=device)
            walk_moving_steps = torch.zeros(num_eval_envs, device=device)

            if curr_snap is not None and getattr(eval_envs, "supports_preserve_curriculum", False):
                obs = eval_envs.reset(random_start_init=False, preserve_curriculum=True)
            else:
                obs = eval_envs.reset(random_start_init=False)

            # Run for a fixed number of steps
            for i in range(eval_envs.max_episode_steps):
                with torch.no_grad(), autocast(
                    device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
                ):
                    obs = normalize_obs(obs, update=False)
                    actions = algo.actor(obs)

                if has_go2_stand:
                    from mj_lab.robots.go2 import mdp as _go2_mdp

                    st = eval_envs.raw.command_manager.get_term("stand")
                    ever_ready_eval |= (~done_masks) & st.ever_stood
                    ever_landed_eval |= (~done_masks) & st.ever_landed_after_stand
                    ever_restood_eval |= (~done_masks) & st.ever_restood
                    for name, metric in clap_metrics.items():
                        metric |= (~done_masks) & getattr(st, name)
                    both_rear_steps += (~done_masks).float() * _go2_mdp.both_rear_support(eval_envs.raw)
                    if hasattr(st, "velocity"):
                        hv = _go2_mdp.heading_velocity(eval_envs.raw)
                        w_mask = ((~done_masks) & st.ever_ready & st.mode_active).float()
                        walk_vx_err_sum += w_mask * (hv[:, 0] - st.velocity[:, 0]).abs()
                        walk_wz_err_sum += w_mask * (hv[:, 2] - st.velocity[:, 2]).abs()
                        walk_armed_steps += w_mask
                        m_mask = (
                            (~done_masks)
                            & st.ever_ready
                            & st.mode_active
                            & ((st.velocity[:, :2].norm(dim=-1) > 0.06) | (st.velocity[:, 2].abs() > 0.12))
                        ).float()
                        c_rear = _go2_mdp.contacts(eval_envs.raw)[:, :2]
                        single_now = (c_rear.sum(dim=-1) == 1).float()
                        rear_h = (
                            _go2_mdp.feet_pos_w(eval_envs.raw)[:, :2, 2]
                            - eval_envs.raw.scene.env_origins[:, None, 2]
                            - _go2_mdp.FOOT_RADIUS
                        ).clamp_min(0.0).max(dim=-1).values
                        walk_single_sup_sum += m_mask * single_now
                        walk_swing_h_sum += m_mask * rear_h
                        walk_moving_steps += m_mask

                next_obs, rewards, dones, infos = eval_envs.step(actions.float())
                if caster_metrics:
                    for name, ever_reached in caster_metrics.items():
                        ever_reached |= (~done_masks) & infos["caster_step_metrics"][name]

                episode_returns = torch.where(
                    ~done_masks, episode_returns + rewards, episode_returns
                )
                episode_lengths = torch.where(
                    ~done_masks, episode_lengths + 1, episode_lengths
                )
                terms.update(~done_masks, dones.bool())
                done_masks = torch.logical_or(done_masks, dones)
                if done_masks.all():
                    break
                obs = next_obs

            summary = terms.summary()
            for name, ever_reached in caster_metrics.items():
                summary[f"eval_caster_{name}_rate"] = float(ever_reached.float().mean().item())

            for name, metric in clap_metrics.items():
                summary[f"eval_{name}_rate"] = float(metric.float().mean().item())
            if has_go2_stand:
                summary["eval_stand_ready_rate"] = float(ever_ready_eval.float().mean().item())
                summary["eval_sit_land_rate"] = float(ever_landed_eval.float().mean().item())
                summary["eval_restand_rate"] = float(ever_restood_eval.float().mean().item())
                summary["eval_stand_both_rear_frac"] = float(
                    (both_rear_steps / episode_lengths.clamp_min(1.0)).mean().item()
                )
                summary["eval_survive_full_rate"] = float(
                    (episode_lengths >= eval_envs.max_episode_steps).float().mean().item()
                )
                if float(walk_armed_steps.sum().item()) > 0.0:
                    summary["eval_walk_vx_err"] = float((walk_vx_err_sum.sum() / walk_armed_steps.sum()).item())
                    summary["eval_walk_wz_err"] = float((walk_wz_err_sum.sum() / walk_armed_steps.sum()).item())
                if float(walk_moving_steps.sum().item()) > 0.0:
                    summary["eval_walk_single_sup"] = float((walk_single_sup_sum.sum() / walk_moving_steps.sum()).item())
                    summary["eval_walk_swing_h"] = float((walk_swing_h_sum.sum() / walk_moving_steps.sum()).item())
            return episode_returns.mean().item(), episode_lengths.mean().item(), summary
        finally:
            if hasattr(eval_envs, "set_eval_mode"):
                eval_envs.set_eval_mode(False)
            if curr_snap is not None:
                eval_envs.restore_curriculum(curr_snap)

    # [diagnostic: Q bias] --sacppmh_qbias_evals: after the listed periodic evaluations, one rollout of the stochastic
    # policy pi from a fresh reset (no randomised episode start, so no time-out inside it) measures the online critic
    # against the realised return in the critic's own units: rewards divided by the RewardNormalizer's current divisor,
    # and the soft term -alpha log pi as the n-step backup has it (at every n-th step after the start; the every-step SAC
    # form is logged too). Starts t0 in 0, 50, ..., 250; the rollout runs until gamma^H <= 0.01 past the last start, so
    # the truncated tail weighs at most 1%. Terminations end the return (alive mask). Rows: qb_* in agent_stats.
    qbias_at = {int(x) for x in mh_args.qbias_evals.split("x") if x}
    ckpt_at = {int(x) for x in mh_args.save_ckpt_evals.split("x") if x}

    def q_bias():
        if envs.asymmetric_obs or not hasattr(algo, "q_heads"):
            return {}
        gamma, n = float(args.gamma), int(args.num_steps)
        H = int(math.ceil(math.log(0.01) / math.log(gamma)))
        starts = list(range(0, 251, 50))
        T = min(starts[-1] + H, eval_envs.max_episode_steps - 1)
        starts = [t0 for t0 in starts if T - t0 >= H]
        N = eval_envs.num_envs
        r = torch.zeros(T, N, device=device)
        lp = torch.zeros(T, N, device=device)
        alive = torch.zeros(T, N, dtype=torch.bool, device=device)
        done = torch.zeros(N, dtype=torch.bool, device=device)
        alpha = float(algo.log_alpha.exp().item())
        div = float(algo.reward_normalizer_denominator().item())
        qs = {}
        t_start = time.time()
        obs = eval_envs.reset(random_start_init=False)
        for t in range(T):
            with torch.no_grad(), autocast(device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled):
                o = normalize_obs(obs, update=False)
                a, logp = algo.actor.sample(o)
            if t in starts:
                qs[t] = algo.q_heads(o, a)                      # [K, N]
            lp[t] = logp.float().reshape(-1)
            alive[t] = ~done
            obs, rew, dones, _ = eval_envs.step(a.float())
            r[t] = rew.float() / div
            done = done | dones.bool()
        k = torch.arange(T, device=device, dtype=torch.float32)
        rows = {"qm": [], "qmin": [], "qstd": [], "gh": [], "gn": [], "g1": []}
        for t0 in starts:
            m = alive[t0]
            if not m.any():
                continue
            w = gamma ** k[: T - t0]
            al = alive[t0:].float()
            gh = (w[:, None] * r[t0:] * al).sum(0)
            ent = -alpha * lp[t0:] * al                         # soft term per step (positive while log pi < 0)
            every = (w[1:, None] * ent[1:]).sum(0)
            nth = (w[n::n, None] * ent[n::n]).sum(0)
            q = qs[t0]
            rows["qm"].append(q.mean(0)[m]); rows["qmin"].append(q.min(0).values[m])
            rows["qstd"].append((q.std(0, correction=1) if q.shape[0] > 1 else torch.zeros_like(q[0]))[m])
            rows["gh"].append(gh[m]); rows["gn"].append((gh + nth)[m]); rows["g1"].append((gh + every)[m])
        if not rows["qm"]:
            return {}
        c = {key: torch.cat(v) for key, v in rows.items()}
        bias = c["qm"] - c["gn"]
        return {"qb_q_mean": float(c["qm"].mean()), "qb_q_min_head": float(c["qmin"].mean()),
                "qb_head_std": float(c["qstd"].mean()), "qb_g_hard": float(c["gh"].mean()),
                "qb_g_soft_n": float(c["gn"].mean()), "qb_g_soft_1": float(c["g1"].mean()),
                "qb_bias": float(bias.mean()), "qb_bias_sd": float(bias.std()),
                "qb_bias_min_head": float((c["qmin"] - c["gn"]).mean()),
                "qb_bias_soft1": float((c["qm"] - c["g1"]).mean()),
                "qb_bias_rel": float(bias.mean() / c["gn"].abs().mean().clamp(min=1e-6)),
                "qb_pairs": float(bias.numel()), "qb_alpha": alpha, "qb_reward_div": div, "qb_horizon": float(H),
                "qb_fall_frac": float(done.float().mean()), "qb_time_s": time.time() - t_start}

    def save_full(path):
        """Everything needed to re-evaluate the critic offline: actor, online / target critic, observation normalisers,
        temperature, reward normaliser and (with SALE) the representation."""
        sd = lambda m: {k_: v.detach().cpu() for k_, v in m.state_dict().items()}  # noqa: E731
        torch.save({"global_step": global_step, "args": vars(args), "sacppmh": vars(mh_args),
                    "actor_state_dict": sd(algo.actor), "qnet_state_dict": sd(algo.qnet),
                    "qnet_target_state_dict": sd(algo.qnet_target),
                    "obs_normalizer_state": sd(obs_normalizer) if hasattr(obs_normalizer, "state_dict") else None,
                    "critic_obs_normalizer_state": (sd(critic_obs_normalizer)
                                                    if hasattr(critic_obs_normalizer, "state_dict") else None),
                    "reward_normalizer_state": sd(reward_normalizer) if hasattr(reward_normalizer, "state_dict") else None,
                    "log_alpha": algo.log_alpha.detach().cpu() if hasattr(algo, "log_alpha") else None,
                    "rep_state": sd(algo.rep) if getattr(algo, "rep", None) is not None and hasattr(algo.rep, "state_dict")
                    else None}, path)

    def save_checkpoint(path):
        """Save actor, critic, target critic, normalisers, temperature, and args."""
        save_params(
            global_step, algo.actor, algo.qnet, algo.qnet_target,
            obs_normalizer, critic_obs_normalizer, args, path,
            reward_normalizer=reward_normalizer,
            log_alpha=getattr(algo, "log_alpha", None),
        )

    # ------------------------------------------------------------------------------------------------ compile
    update_critic, update_actor, update_repr = algo.update_critic, algo.update_actor, algo.update_representation
    policy = algo.policy
    # --sacppmh_compile_cache: graphs (and max-autotune's choices) compiled by an earlier run, loaded before the first
    # compile; written after training if absent (utils/compile_cache.py)
    cache_path = compile_cache.resolve(mh_args.compile_cache) if args.compile else ""
    compile_cache.load(cache_path)
    if args.compile:
        compile_mode = args.compile_mode
        update_critic = torch.compile(update_critic, mode=compile_mode)
        update_actor = torch.compile(update_actor, mode=compile_mode)
        update_repr = torch.compile(update_repr, mode=compile_mode)
        policy = torch.compile(policy, mode=None)
        # --sacppmh_obsnorm_persistent_reductions 0: the Rough workaround (see SACPPConfig); scoped to these two compiles
        norm_kw = ({"options": {"triton.persistent_reductions": False}} if mh_args.obsnorm_persistent_reductions == 0
                   else {"mode": None})
        normalize_obs = torch.compile(obs_normalizer.forward, **norm_kw)
        normalize_critic_obs = torch.compile(critic_obs_normalizer.forward, **norm_kw)
        update_stats = torch.compile(reward_normalizer.update_stats, mode=None)
        normalize_reward = torch.compile(reward_normalizer.forward, mode=None)
    else:
        normalize_obs = obs_normalizer.forward
        normalize_critic_obs = critic_obs_normalizer.forward
        update_stats = reward_normalizer.update_stats
        normalize_reward = reward_normalizer.forward
    policy = algo.rollout_policy(policy)

    # ------------------------------------------------------------------------------------------------ training loop
    def _reset_train_env(preserve_curriculum: bool = False):
        kw = {"preserve_curriculum": True} if (preserve_curriculum and getattr(envs, "supports_preserve_curriculum", False)) else {}
        if envs.asymmetric_obs:
            o, co = envs.reset_with_critic_obs(**kw)
            return o, torch.as_tensor(co, device=device, dtype=torch.float)
        return envs.reset(**kw), None

    obs, critic_obs = _reset_train_env()
    warm_start = getattr(args, "warm_start", "")
    if args.checkpoint_path and warm_start:
        raise ValueError("Use either --checkpoint-path to continue the step count or --warm-start to reset it")
    load_path = args.checkpoint_path or warm_start
    if load_path:
        from tensordict import from_module

        torch_checkpoint = torch.load(load_path, map_location=device, weights_only=bool(warm_start))
        algo.actor.load_state_dict(torch_checkpoint["actor_state_dict"])
        if hasattr(algo, "actor_detach"):
            from_module(algo.actor).data.to_module(algo.actor_detach)
        obs_normalizer.load_state_dict(torch_checkpoint["obs_normalizer_state"])
        critic_obs_normalizer.load_state_dict(
            torch_checkpoint["critic_obs_normalizer_state"]
        )
        if torch_checkpoint.get("reward_normalizer_state") is not None and hasattr(reward_normalizer, "load_state_dict"):
            rn_state = dict(torch_checkpoint["reward_normalizer_state"])
            rn_state["G"] = torch.zeros_like(reward_normalizer.G)
            rn_state["G_r_max"] = rn_state["G_r_max"].reshape_as(reward_normalizer.G_r_max)
            reward_normalizer.load_state_dict(rn_state)
        if torch_checkpoint.get("log_alpha") is not None and hasattr(algo, "log_alpha"):
            with torch.no_grad():
                algo.log_alpha.copy_(torch_checkpoint["log_alpha"].to(device).reshape_as(algo.log_alpha))
        algo.qnet.load_state_dict(torch_checkpoint["qnet_state_dict"])
        algo.qnet_target.load_state_dict(torch_checkpoint["qnet_target_state_dict"])
        global_step = 0 if warm_start else torch_checkpoint["global_step"]
        if warm_start:
            print(f"[WARMSTART] Loaded SAC++ model and normalizers from {load_path} "
                  f"(src_step={torch_checkpoint['global_step']}) with a fresh replay buffer", flush=True)
            del torch_checkpoint
    elif getattr(args, "warmstart_actor", None):
        from tensordict import from_module

        ws_ckpt = torch.load(f"{args.warmstart_actor}", map_location=device, weights_only=False)
        algo.actor.load_state_dict(ws_ckpt["actor_state_dict"])
        if hasattr(algo, "actor_detach"):
            from_module(algo.actor).data.to_module(algo.actor_detach)
        if ws_ckpt.get("obs_normalizer_state") is not None and hasattr(obs_normalizer, "load_state_dict"):
            obs_normalizer.load_state_dict(ws_ckpt["obs_normalizer_state"])
        if ws_ckpt.get("critic_obs_normalizer_state") is not None and hasattr(critic_obs_normalizer, "load_state_dict"):
            critic_obs_normalizer.load_state_dict(ws_ckpt["critic_obs_normalizer_state"])
        global_step = 0
        print(
            f"[WARMSTART] Loaded actor + obs normalizers from {args.warmstart_actor} "
            f"(src_step={ws_ckpt.get('global_step')}); actor frozen for first "
            f"{getattr(args, 'actor_warmup_steps', 0)} steps.",
            flush=True,
        )
    else:
        global_step = 0

    # representation clocks: gradient updates (repr_delay / refresh) and the number of refreshes
    rep = algo.rep
    critic_updates = 0
    repr_refreshes = 0
    repr_normalize = normalize_critic_obs if envs.asymmetric_obs else normalize_obs
    if not args.obs_normalization:   # nn.Identity takes no update= keyword
        repr_normalize = lambda x, update=False: x
    last_repr_loss = None   # kept across steps: the 100-step log tick need not coincide with a repr update
    # the target-fixed pair's Polyak rate: the critic's --tau unless --td3r_target_tau sets its own
    rep_tau = args.tau if td3r_args.target_tau < 0 else td3r_args.target_tau

    dones = None
    # --sacppmh_profile_steps: phase wall times over a window after learning starts (utils/profile.py; no-op if 0)
    prof = PhaseTimer(mh_args.profile_steps, args.learning_starts, cuda=device.type == "cuda")
    pbar = tqdm.tqdm(total=args.total_timesteps, initial=global_step)
    start_time = None
    wall_t0 = time.perf_counter()
    desc = ""
    _bench_trk = benchlog.EpisodeTracker() if benchlog else None   # training-episode returns -> kind=train rows
    try:
        if benchlog:
            benchlog.start()
            if getattr(args,'initial_eval',True):
                _bench_ret, _bench_len, _bench_terms = evaluate()
                benchlog.log_eval(global_step * args.num_envs, _bench_ret, episode_len=_bench_len)
                if _bench_terms:
                    benchlog.log_stats(global_step * args.num_envs, **_bench_terms)
            obs, critic_obs = _reset_train_env(preserve_curriculum=True)
            dones = None

        while global_step < args.total_timesteps:
            mark_step()
            prof.step(global_step)
            logs_dict = TensorDict()
            if (
                start_time is None
                and global_step >= args.measure_burnin + args.learning_starts
            ):
                start_time = time.time()
                measure_burnin = global_step

            with prof.phase("rollout"), torch.no_grad(), autocast(
                device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
            ):
                norm_obs = normalize_obs(obs)
                actions = policy(obs=norm_obs, dones=dones)

            with prof.phase("env_step"):
                next_obs, rewards, dones, infos = envs.step(actions.float())
            if _bench_trk is not None:
                _bench_trk.step(rewards, dones)
            truncations = infos["time_outs"]

            update_stats(rewards, dones.float())

            if envs.asymmetric_obs:
                next_critic_obs = infos["observations"]["critic"]
            # Compute 'true' next_obs and next_critic_obs for saving
            true_next_obs = torch.where(
                dones[:, None] > 0, infos["observations"]["raw"]["obs"], next_obs
            )
            if envs.asymmetric_obs:
                true_next_critic_obs = torch.where(
                    dones[:, None] > 0,
                    infos["observations"]["raw"]["critic_obs"],
                    next_critic_obs,
                )

            transition = TensorDict(
                {
                    "observations": obs,
                    "actions": torch.as_tensor(actions, device=device, dtype=torch.float),
                    "next": {
                        "observations": true_next_obs,
                        "rewards": torch.as_tensor(
                            rewards, device=device, dtype=torch.float
                        ),
                        "truncations": truncations.long(),
                        "dones": dones.long(),
                    },
                },
                batch_size=(envs.num_envs,),
                device=device,
            )
            if envs.asymmetric_obs:
                transition["critic_observations"] = critic_obs
                transition["next"]["critic_observations"] = true_next_critic_obs
            with prof.phase("replay_add"):
                rb.extend(transition)

            obs = next_obs
            if envs.asymmetric_obs:
                critic_obs = next_critic_obs

            if global_step > args.learning_starts:
                num_updates = args.num_updates
                for i in range(num_updates):
                    with prof.phase("sample"):
                        data = rb.sample(max(1, args.batch_size // args.num_envs))
                        data["observations"] = normalize_obs(data["observations"])
                        data["next"]["observations"] = normalize_obs(
                            data["next"]["observations"]
                        )
                        if envs.asymmetric_obs:
                            data["critic_observations"] = normalize_critic_obs(
                                data["critic_observations"]
                            )
                            data["next"]["critic_observations"] = normalize_critic_obs(
                                data["next"]["critic_observations"]
                            )
                        raw_rewards = data["next"]["rewards"]
                        data["next"]["rewards"] = normalize_reward(raw_rewards)

                    # actor clock inherited from FastTD3: with several updates per vector step, update i where
                    # i % policy_frequency == 1 (never when policy_frequency is 1); with one, every policy_frequency steps
                    if num_updates > 1:
                        actor_due = i % args.policy_frequency == 1
                    else:
                        actor_due = global_step % args.policy_frequency == 0
                    if global_step < getattr(args, "actor_warmup_steps", 0):
                        actor_due = False
                    if actor_due and algo.actor_first:
                        # --sacppmh_actor_first 1 (the report's order): actor and temperature BEFORE the critic, so the
                        # critic's target reads the just-updated actor and alpha (co_gym, FlashSAC and WarpSAC order)
                        with prof.phase("actor"):
                            logs_dict = update_actor(data, logs_dict)
                    with prof.phase("critic"):
                        logs_dict = update_critic(data, logs_dict)
                    critic_updates += 1
                    # without SALE (--sacppmh_sale 0) the representation is neither trained nor refreshed
                    if algo.uses_representation and critic_updates % td3r_args.repr_delay == 0:
                        # one-step (s, a, s') minibatch of the same size (the n-step sample's next obs is s_{t+n})
                        with prof.phase("repr"):
                            r_obs, r_act, r_next = sample_one_step(
                                rb, max(1, args.batch_size // args.num_envs), critic=envs.asymmetric_obs
                            )
                            logs_dict = update_repr(
                                repr_normalize(r_obs, update=False),
                                r_act,
                                repr_normalize(r_next, update=False),
                                logs_dict,
                            )
                        last_repr_loss = logs_dict["repr_loss"].clone()   # CUDA-graph outputs are overwritten on replay
                    if actor_due and not algo.actor_first:   # FastTD3's order: the actor after the critic
                        with prof.phase("actor"):
                            logs_dict = update_actor(data, logs_dict)

                    with prof.phase("targets"):
                        algo.update_critic_target()
                        # update clock: fixed -> target-fixed with the critic's Polyak step, THEN the refresh (a
                        # coincident target update uses the previous fixed snapshot)
                        if not algo.rep_target_period and algo.uses_representation:
                            rep.update_target(rep_tau)
                            if critic_updates % td3r_args.fixed_encoder_update_freq == 0:
                                rep.refresh()
                                repr_refreshes += 1
                if global_step > args.learning_starts and algo.rep_target_period and algo.uses_representation:
                    # vector-step clock (SAC++ report preset): target-fixed <- Polyak(fixed) every rep_target_period vector
                    # steps, THEN the refresh (fixed_encoder_update_freq counts critic updates: base * repr_delay)
                    if global_step % algo.rep_target_period == 0:
                        rep.update_target(rep_tau)
                    if critic_updates % td3r_args.fixed_encoder_update_freq == 0:
                        rep.refresh()
                        repr_refreshes += 1

                if global_step % 100 == 0 and start_time is not None:
                    speed = (global_step - measure_burnin) / (time.time() - start_time)
                    pbar.set_description(f"{speed: 4.4f} sps, " + desc)
                    _bench_r = _bench_trk.pop() if _bench_trk is not None else None
                    if _bench_r is not None:
                        benchlog.log_train(global_step * args.num_envs, _bench_r[0], episode_len=_bench_r[1])
                    with torch.no_grad():
                        zero_t = torch.tensor(0.0, device=device)
                        logs = {
                            "actor_loss": logs_dict["actor_loss"].mean() if "actor_loss" in logs_dict.keys() else zero_t,
                            "qf_loss": logs_dict["qf_loss"].mean(),
                            "qf_max": logs_dict["qf_max"].mean(),
                            "qf_min": logs_dict["qf_min"].mean(),
                            "actor_grad_norm": logs_dict["actor_grad_norm"].mean() if "actor_grad_norm" in logs_dict.keys() else zero_t,
                            "critic_grad_norm": logs_dict["critic_grad_norm"].mean(),
                            "env_rewards": rewards.mean(),
                            "buffer_rewards": raw_rewards.mean(),
                        }
                        if last_repr_loss is not None:
                            logs["repr_loss"] = last_repr_loss.mean()
                        logs["fixed_refreshes"] = float(repr_refreshes)
                        logs.update(algo.diagnostics(logs_dict))
                        for loss_name in ('qf_loss','actor_loss'):
                            if not torch.isfinite(logs[loss_name]).all():
                                raise RuntimeError(f'Nonfinite {loss_name} at vector step {global_step}')
                        if hasattr(envs, "extra_logs"):
                            extra = envs.extra_logs()
                            logs.update(extra)
                            if "terrain/step_height_mean_cm" in extra:
                                desc = (
                                    f"rew={float(rewards.mean()):.4f} "
                                    f"lvl={extra['terrain/level_mean']:.2f} "
                                    f"step={extra['terrain/step_height_mean_cm']:.1f}cm"
                                )
                                pbar.set_description(f"{speed: 4.4f} sps, " + desc)
                                stairs_r = extra.get("Mix/stairs_reward_mean", float("nan"))
                                flat_r = extra.get("Mix/flat_reward_mean", float("nan"))
                                alpha_v = float(logs.get("alpha", 0.0))
                                print(
                                    f"[SAC++] step={global_step} frames={global_step * args.num_envs:,} "
                                    f"sps={speed:.2f} rew={float(rewards.mean()):.4f} "
                                    f"stairs_r={stairs_r:.4f} flat_r={flat_r:.4f} "
                                    f"lvl={extra['terrain/level_mean']:.2f} (p90={extra['terrain/level_p90']:.1f}, max={extra['terrain/level_max']:.0f}) "
                                    f"step={extra['terrain/step_height_mean_cm']:.1f}cm alpha={alpha_v:.4f}",
                                    flush=True,
                                )
                            elif "stand/live_ready_frac" in extra:
                                ready_f = extra["stand/live_ready_frac"]
                                rear_f = extra["stand/live_both_rear_frac"]
                                up_f = extra["stand/live_upright_frac"]
                                z_m = extra["stand/live_height_m"]
                                alpha_v = float(logs.get("alpha", 0.0))
                                desc = (
                                    f"rew={float(rewards.mean()):.3f} "
                                    f"up={up_f * 100:.0f}% rear2={rear_f * 100:.0f}% ready={ready_f * 100:.0f}%"
                                )
                                pbar.set_description(f"{speed: 4.2f} sps, " + desc)
                                walk_extra = ""
                                if "walk/live_vx_err" in extra:
                                    walk_extra = (
                                        f" vx_err={extra['walk/live_vx_err']:.3f}"
                                        f" wz_err={extra['walk/live_wz_err']:.3f}"
                                    )
                                print(
                                    f"[SAC++ GO2] step={global_step} frames={global_step * args.num_envs:,} "
                                    f"sps={speed:.2f} rew={float(rewards.mean()):.4f} "
                                    f"upright={up_f * 100:.1f}% both_rear={rear_f * 100:.1f}% "
                                    f"ready={ready_f * 100:.1f}% z={z_m:.3f}m{walk_extra} alpha={alpha_v:.4f}",
                                    flush=True,
                                )

                        if args.eval_interval > 0 and global_step % args.eval_interval == 0:
                            print(f"Evaluating at global step {global_step}")
                            with prof.phase("eval"):
                                eval_avg_return, eval_avg_length, eval_terms = evaluate()
                            obs, critic_obs = _reset_train_env(preserve_curriculum=True)
                            dones = None
                            logs["eval_avg_return"] = eval_avg_return
                            logs["eval_avg_length"] = eval_avg_length
                            if eval_terms:
                                logs.update(eval_terms)
                            extra_eval_msg = ""
                            if "eval_stand_ready_rate" in eval_terms:
                                walk_eval = ""
                                if "eval_walk_vx_err" in eval_terms:
                                    gait_msg = ""
                                    if "eval_walk_single_sup" in eval_terms:
                                        gait_msg = (
                                            f" single={eval_terms['eval_walk_single_sup'] * 100:.1f}%"
                                            f" swing_h={eval_terms['eval_walk_swing_h'] * 100:.1f}cm"
                                        )
                                    walk_eval = (
                                        f" vx_err={eval_terms['eval_walk_vx_err']:.3f}m/s"
                                        f" wz_err={eval_terms['eval_walk_wz_err']:.3f}rad/s"
                                        f"{gait_msg}"
                                    )
                                extra_eval_msg = (
                                    f" ready={eval_terms['eval_stand_ready_rate'] * 100:.1f}%"
                                    f"{walk_eval}"
                                    f" sit_land={eval_terms.get('eval_sit_land_rate', 0.0) * 100:.1f}%"
                                    f" restand={eval_terms.get('eval_restand_rate', 0.0) * 100:.1f}%"
                                    f" survive={eval_terms['eval_survive_full_rate'] * 100:.1f}%"
                                )
                            print(
                                f"[EVAL] step={global_step} return={eval_avg_return:.2f} "
                                f"ep_len={eval_avg_length:.1f}/{eval_envs.max_episode_steps}{extra_eval_msg}",
                                flush=True,
                            )
                            if "eval_clap_held_rate" in eval_terms:
                                print(f"[CLAP] sent={eval_terms['eval_clap_sent_rate']:.1%} "
                                      f"held={eval_terms['eval_clap_held_rate']:.1%} "
                                      f"released={eval_terms['eval_clap_released_rate']:.1%}", flush=True)
                            if "eval_stand_ready_rate" in eval_terms:
                                import json as _json

                                _eval_rec = {
                                    "algo": "SAC++",
                                    "step": int(global_step),
                                    "frames": int(global_step * args.num_envs),
                                    "wall_s": round(time.perf_counter() - wall_t0, 1),
                                    "eval_return": float(eval_avg_return),
                                    "eval_ep_len": float(eval_avg_length),
                                    "eval_ready_rate": float(eval_terms["eval_stand_ready_rate"]),
                                    "eval_sit_land_rate": float(eval_terms.get("eval_sit_land_rate", 0.0)),
                                    "eval_restand_rate": float(eval_terms.get("eval_restand_rate", 0.0)),
                                    "eval_survive_rate": float(eval_terms["eval_survive_full_rate"]),
                                    "eval_vx_err": float(eval_terms.get("eval_walk_vx_err", float("nan"))),
                                    "eval_wz_err": float(eval_terms.get("eval_walk_wz_err", float("nan"))),
                                    "eval_single_sup": float(eval_terms.get("eval_walk_single_sup", float("nan"))),
                                    "eval_swing_h": float(eval_terms.get("eval_walk_swing_h", float("nan"))),
                                    **{k: v for k, v in eval_terms.items() if k.startswith("eval_clap_")},
                                }
                                os.makedirs(ckpt_dir, exist_ok=True)
                                with open(os.path.join(ckpt_dir, "eval_curve.jsonl"), "a", encoding="utf-8") as _ef:
                                    _ef.write(_json.dumps(_eval_rec) + "\n")
                            if benchlog:
                                benchlog.log_eval(global_step * args.num_envs, eval_avg_return,
                                                  episode_len=eval_avg_length)
                                if eval_terms:
                                    benchlog.log_stats(global_step * args.num_envs, **eval_terms)
                            eval_k = global_step // args.eval_interval
                            if eval_k in qbias_at:
                                with prof.phase("eval"):
                                    qb = q_bias()
                                obs, critic_obs = _reset_train_env(preserve_curriculum=True)
                                dones = None
                                if benchlog and qb:
                                    benchlog.log_stats(global_step * args.num_envs, **qb)
                            if eval_k in ckpt_at and os.environ.get("BENCH_OUT"):
                                save_full(os.path.join(os.environ["BENCH_OUT"], f"checkpoint_eval{eval_k}.pt"))
                            if _bench_trk is not None and eval_envs is envs:
                                _bench_trk.discard_running()   # the evaluation reset the shared env

                    if benchlog and global_step % 1000 == 0:
                        benchlog.log_stats(global_step * args.num_envs, speed=speed,
                                           **{k: float(v) for k, v in logs.items()})
                    if args.use_wandb:
                        wandb.log(
                            {
                                "speed": speed,
                                "frame": global_step * args.num_envs,
                                "critic_lr": algo.q_scheduler.get_last_lr()[0],
                                "actor_lr": algo.actor_scheduler.get_last_lr()[0],
                                **logs,
                            },
                            step=global_step,
                        )

                if (
                    args.save_interval > 0
                    and global_step > 0
                    and global_step % args.save_interval == 0
                ):
                    print(f"Saving model at global step {global_step}")
                    save_checkpoint(os.path.join(ckpt_dir, f"{run_name}_{global_step}.pt"))

            global_step += 1
            if global_step >= getattr(args, "actor_warmup_steps", 0):
                algo.actor_scheduler.step()
            algo.q_scheduler.step()
            pbar.update(1)

        final_eval = None
        if benchlog:
            # the last update's diagnostics (a short run never reaches a 1000-step tick; read before the evaluation runs any
            # other compiled graph), then a final evaluation at the budget (FastTD3 evaluates only on its periodic ticks)
            benchlog.log_stats(global_step * args.num_envs,
                               **{k: float(v.float().mean()) for k, v in logs_dict.items()})
            final_eval = evaluate()
            _bench_ret, _bench_len, _bench_terms = final_eval
            benchlog.log_eval(global_step * args.num_envs, _bench_ret, episode_len=_bench_len)
            if _bench_terms:
                benchlog.log_stats(global_step * args.num_envs, **_bench_terms)
            if os.environ.get("BENCH_OUT"):
                # the final policy for offline evaluation, small enough to publish; the full checkpoint
                # below stays in the job's work directory
                torch.save({"global_step": global_step, "args": vars(args),
                            "actor_state_dict": {k: v.detach().cpu() for k, v in algo.actor.state_dict().items()},
                            "obs_normalizer_state": ({k: v.detach().cpu() for k, v in obs_normalizer.state_dict().items()}
                                                     if hasattr(obs_normalizer, "state_dict") else None)},
                           os.path.join(os.environ["BENCH_OUT"], "policy_final.pt"))
                save_full(os.path.join(os.environ["BENCH_OUT"], "checkpoint_final.pt"))
            benchlog.finalize()

        if args.eval_interval > 0 and global_step > 0:
            _fin_ret, _fin_len, _fin_terms = final_eval if final_eval is not None else evaluate()
            if "eval_stand_ready_rate" in _fin_terms:
                import json as _json

                _walk_msg = ""
                if "eval_walk_vx_err" in _fin_terms:
                    _walk_msg = (
                        f" vx_err={_fin_terms['eval_walk_vx_err']:.3f}m/s"
                        f" wz_err={_fin_terms['eval_walk_wz_err']:.3f}rad/s"
                    )
                print(
                    f"[EVAL] step={global_step} return={_fin_ret:.2f} "
                    f"ep_len={_fin_len:.1f}/{eval_envs.max_episode_steps} "
                    f"ready={_fin_terms['eval_stand_ready_rate'] * 100:.1f}%{_walk_msg} "
                    f"sit_land={_fin_terms.get('eval_sit_land_rate', 0.0) * 100:.1f}% "
                    f"restand={_fin_terms.get('eval_restand_rate', 0.0) * 100:.1f}% "
                    f"survive={_fin_terms['eval_survive_full_rate'] * 100:.1f}%",
                    flush=True,
                )
                if "eval_clap_held_rate" in _fin_terms:
                    print(f"[CLAP] sent={_fin_terms['eval_clap_sent_rate']:.1%} "
                          f"held={_fin_terms['eval_clap_held_rate']:.1%} "
                          f"released={_fin_terms['eval_clap_released_rate']:.1%}", flush=True)
                _eval_rec = {
                    "algo": "SAC++",
                    "step": int(global_step),
                    "frames": int(global_step * args.num_envs),
                    "wall_s": round(time.perf_counter() - wall_t0, 1),
                    "eval_return": float(_fin_ret),
                    "eval_ep_len": float(_fin_len),
                    "eval_ready_rate": float(_fin_terms["eval_stand_ready_rate"]),
                    "eval_sit_land_rate": float(_fin_terms.get("eval_sit_land_rate", 0.0)),
                    "eval_restand_rate": float(_fin_terms.get("eval_restand_rate", 0.0)),
                    "eval_survive_rate": float(_fin_terms["eval_survive_full_rate"]),
                    "eval_vx_err": float(_fin_terms.get("eval_walk_vx_err", float("nan"))),
                    "eval_wz_err": float(_fin_terms.get("eval_walk_wz_err", float("nan"))),
                    **{k: v for k, v in _fin_terms.items() if k.startswith("eval_clap_")},
                }
                os.makedirs(ckpt_dir, exist_ok=True)
                with open(os.path.join(ckpt_dir, "eval_curve.jsonl"), "a", encoding="utf-8") as _ef:
                    _ef.write(_json.dumps(_eval_rec) + "\n")

        compile_cache.save(cache_path)
        save_checkpoint(os.path.join(ckpt_dir, f"{run_name}_final.pt"))
    finally:
        if hasattr(envs, "close"):
            envs.close()
