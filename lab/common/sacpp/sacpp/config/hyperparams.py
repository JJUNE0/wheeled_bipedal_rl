"""FastTD3's command-line settings (tyro dataclasses) and task defaults.

Vendored from FastTD3 (fast_td3/hyperparams.py @229ed59, https://github.com/younggyoseo/FastTD3; MIT License,
Copyright (c) 2025 Younggyo Seo). Changes: only BaseArgs and the IsaacLab task classes are kept; fields used only by
HumanoidBench / MuJoCo Playground / MTBench / SimbaV2 / SimNorm / rendering are removed; use_wandb defaults to False
and env_name to Isaac-Velocity-Flat-G1-v0. Every kept default is FastTD3's. See THIRD_PARTY.md."""
import os
import sys
from dataclasses import dataclass

import tyro


@dataclass
class BaseArgs:
    # FastTD3's defaults; IsaacLabArgs and the task classes below override them per task
    env_name: str = "Isaac-Velocity-Flat-G1-v0"  # changed: FastTD3 defaults to h1hand-stand-v0
    """the id of the environment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    device_rank: int = 0
    """the rank of the device"""
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    project: str = "FastTD3"
    """the project name"""
    use_wandb: bool = False  # changed: FastTD3 defaults to True
    """whether to use wandb"""
    checkpoint_path: str = None
    """the path to the checkpoint file"""
    warm_start: str = ""
    """Load model and normalizer weights from a SAC++ checkpoint before filling a new replay buffer."""
    warmstart_actor: str = None
    """path to a checkpoint to warm-start actor + obs normalizers only (fresh critic/rep/replay)"""
    actor_warmup_steps: int = 0
    """initial vector steps to freeze actor updates while critic, SALE rep, and reward norm warm up"""
    num_envs: int = 128
    """the number of environments to run in parallel"""
    total_timesteps: int = 150000
    """total timesteps of the experiments"""
    critic_learning_rate: float = 3e-4
    """the learning rate of the critic"""
    actor_learning_rate: float = 3e-4
    """the learning rate for the actor"""
    critic_learning_rate_end: float = 3e-4
    """the learning rate of the critic at the end of training"""
    actor_learning_rate_end: float = 3e-4
    """the learning rate for the actor at the end of training"""
    buffer_size: int = 1024 * 50
    """the replay memory buffer size"""
    num_steps: int = 1
    """the number of steps to use for the multi-step return"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.1
    """target smoothing coefficient (default: 0.005)"""
    batch_size: int = 32768
    """the batch size of sample from the replay memory"""
    policy_noise: float = 0.001
    """the scale of policy noise"""
    std_min: float = 0.001
    """the minimum scale of noise"""
    std_max: float = 0.4
    """the maximum scale of noise"""
    learning_starts: int = 10
    """timestep to start learning"""
    policy_frequency: int = 2
    """the frequency of training policy (delayed)"""
    noise_clip: float = 0.5
    """noise clip parameter of the Target Policy Smoothing Regularization"""
    num_updates: int = 2
    """the number of updates to perform per step"""
    init_scale: float = 0.01
    """the scale of the initial parameters"""
    num_atoms: int = 101
    """the number of atoms"""
    v_min: float = -250.0
    """the minimum value of the support"""
    v_max: float = 250.0
    """the maximum value of the support"""
    critic_hidden_dim: int = 1024
    """the hidden dimension of the critic network"""
    actor_hidden_dim: int = 512
    """the hidden dimension of the actor network"""
    measure_burnin: int = 3
    """Number of burn-in iterations for speed measure."""
    eval_interval: int = 5000
    """the interval to evaluate the model"""
    compile: bool = True
    """whether to use torch.compile."""
    compile_mode: str = "reduce-overhead"
    """the mode of torch.compile."""
    obs_normalization: bool = True
    """whether to enable observation normalization"""
    reward_normalization: bool = False
    """whether to enable reward normalization"""
    use_grad_norm_clipping: bool = False
    """whether to use gradient norm clipping."""
    max_grad_norm: float = 0.0
    """the maximum gradient norm"""
    amp: bool = True
    """whether to use amp"""
    amp_dtype: str = "bf16"
    """the dtype of the amp"""
    disable_bootstrap: bool = False
    """Whether to disable bootstrap in the critic learning"""

    action_bounds: float = 1.0
    """(IsaacLab only) the bounds of the action space (-action_bounds, action_bounds)"""

    weight_decay: float = 0.1
    """the weight decay of the optimizer"""
    save_interval: int = 5000
    """the interval to save the model"""


def _peek_env_name(argv) -> str:
    for i, tok in enumerate(argv):
        if tok in ("--env_name", "--env-name") and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--env_name=") or tok.startswith("--env-name="):
            return tok.partition("=")[2]
    return BaseArgs.env_name


def get_args():
    """Parse the command line into the task's Args class (IsaacLab or mjlab tasks)."""
    peeked = _peek_env_name(sys.argv[1:])
    if peeked in ('mjlab:flamingo_chn4_flat','newton:flamingo_chn4_flat','physx:flamingo_chn4_flat'):
        return tyro.cli(FlamingoBenchmarkArgs)
    if peeked.startswith("mjlab:"):
        mjlab_to_args = {
            "mjlab:flamingo_stair": FlamingoStairArgs,
            "mjlab:flamingo_stair_mix": FlamingoStairMixArgs,
            "mjlab:flamingo_v73_flat": FlamingoStairArgs,
            "mjlab:flamingo_v73_jump": FlamingoJumpArgs,
            "mjlab:flamingo_v73_chn4_stairs_mix": FlamingoV73Chn4StairsMixArgs,
            "mjlab:flamingo_caster_step": MjLabArgs,
            "mjlab:flamingo_stairs_mix": FlamingoStairsMixArgs,
            "mjlab:flamingo_stairs_real_mix": FlamingoStairsRealMixArgs,
            "mjlab:flamingo_stairs_real_v71_mix": FlamingoStairsRealV71MixArgs,
            "mjlab:flamingo_stairs_real_v72_mix": FlamingoStairsRealV72MixArgs,
            "mjlab:flamingo_stairs_real_v73_mix": FlamingoStairsRealV73MixArgs,
            "mjlab:flamingo_stairs_real_v73_stage3_mix": FlamingoStairsRealV73Stage3MixArgs,
            "mjlab:flamingo_stairs_real_v73_flatfix_mix": FlamingoStairsRealV73FlatFixMixArgs,
            "mjlab:flamingo_stairs_blind": FlamingoStairsMixArgs,
            "mjlab:flamingo_stairs": FlamingoStairsMixArgs,
            "mjlab:flamingo_flat": FlamingoStairsMixArgs,
            "mjlab:go2_bipedal_stand": Go2BipedalStandArgs,
            "mjlab:go2_bipedal_walk": Go2BipedalWalkArgs,
        }
        return tyro.cli(mjlab_to_args.get(peeked, MjLabArgs))
    base_args = tyro.cli(BaseArgs)
    env_to_args_class = {
        "Isaac-Lift-Cube-Franka-v0": IsaacLiftCubeFrankaArgs,
        "Isaac-Open-Drawer-Franka-v0": IsaacOpenDrawerFrankaArgs,
        "Isaac-Velocity-Flat-H1-v0": IsaacVelocityFlatH1Args,
        "Isaac-Velocity-Flat-G1-v0": IsaacVelocityFlatG1Args,
        "Isaac-Velocity-Rough-H1-v0": IsaacVelocityRoughH1Args,
        "Isaac-Velocity-Rough-G1-v0": IsaacVelocityRoughG1Args,
        "Isaac-Repose-Cube-Allegro-Direct-v0": IsaacReposeCubeAllegroDirectArgs,
        "Isaac-Repose-Cube-Shadow-Direct-v0": IsaacReposeCubeShadowDirectArgs,
    }
    if base_args.env_name in env_to_args_class:
        # re-parse with the task's class, keeping every flag given on the command line
        return tyro.cli(env_to_args_class[base_args.env_name])
    if base_args.env_name.startswith("Isaac-"):
        return tyro.cli(IsaacLabArgs)
    raise SystemExit(f"only IsaacLab (Isaac-*) or mjlab (mjlab:*) tasks are supported, got {base_args.env_name!r}")


@dataclass
class IsaacLabArgs(BaseArgs):
    v_min: float = -10.0
    v_max: float = 10.0
    buffer_size: int = 1024 * 10
    num_envs: int = 4096
    action_bounds: float = 1.0
    std_max: float = 0.4
    num_atoms: int = 251
    total_timesteps: int = 100000


@dataclass
class FlamingoBenchmarkArgs(BaseArgs):
    env_name: str = 'mjlab:flamingo_chn4_flat'
    num_envs: int = 4096
    total_timesteps: int = 30000
    batch_size: int = 16384
    num_updates: int = 4
    num_steps: int = 5
    gamma: float = .99
    seed: int = 42
    buffer_size: int = 2442
    learning_starts: int = 25
    save_dir: str = 'lab/logs/sacpp'
    eval_interval: int = 2500
    save_interval: int = 2500
    domain_randomization: bool = True
    episode_seconds: float = 18.
    initial_eval: bool = True
    delay_min_lag: int = 0
    delay_max_lag: int = 3
    zero_command_oscillation_weight: float | None = None
    zero_command_position_drift_weight: float | None = None
    action_rate_l2_weight: float | None = None
    termination_weight: float | None = None
    resampling_min_s: float = 3.0
    resampling_max_s: float = 5.0
    com_range: float = 0.02
    lock_position_anchor: bool = False


@dataclass
class IsaacLiftCubeFrankaArgs(IsaacLabArgs):
    # Value learning is unstable for Lift Cube task Due to brittle reward shaping
    # Therefore, we need to disable bootstrap from 'reset_obs' in IsaacLab
    # Higher UTD works better for manipulation tasks
    env_name: str = "Isaac-Lift-Cube-Franka-v0"
    num_updates: int = 8
    v_min: float = -50.0
    v_max: float = 50.0
    std_max: float = 0.8
    num_envs: int = 1024
    action_bounds: float = 3.0
    disable_bootstrap: bool = True
    total_timesteps: int = 20000


@dataclass
class IsaacOpenDrawerFrankaArgs(IsaacLabArgs):
    # Higher UTD works better for manipulation tasks
    env_name: str = "Isaac-Open-Drawer-Franka-v0"
    v_min: float = -50.0
    v_max: float = 50.0
    num_updates: int = 8
    action_bounds: float = 3.0
    total_timesteps: int = 20000


@dataclass
class IsaacVelocityFlatH1Args(IsaacLabArgs):
    env_name: str = "Isaac-Velocity-Flat-H1-v0"
    num_steps: int = 8
    num_updates: int = 4
    total_timesteps: int = 75000


@dataclass
class IsaacVelocityFlatG1Args(IsaacLabArgs):
    env_name: str = "Isaac-Velocity-Flat-G1-v0"
    num_steps: int = 8
    num_updates: int = 4
    total_timesteps: int = 50000


@dataclass
class IsaacVelocityRoughH1Args(IsaacLabArgs):
    env_name: str = "Isaac-Velocity-Rough-H1-v0"
    num_steps: int = 8
    num_updates: int = 4
    buffer_size: int = 1024 * 5  # To reduce memory usage
    total_timesteps: int = 50000


@dataclass
class IsaacVelocityRoughG1Args(IsaacLabArgs):
    env_name: str = "Isaac-Velocity-Rough-G1-v0"
    num_steps: int = 8
    num_updates: int = 4
    buffer_size: int = 1024 * 5  # To reduce memory usage
    total_timesteps: int = 50000


@dataclass
class IsaacReposeCubeAllegroDirectArgs(IsaacLabArgs):
    env_name: str = "Isaac-Repose-Cube-Allegro-Direct-v0"
    total_timesteps: int = 100000
    v_min: float = -500.0
    v_max: float = 500.0


@dataclass
class IsaacReposeCubeShadowDirectArgs(IsaacLabArgs):
    env_name: str = "Isaac-Repose-Cube-Shadow-Direct-v0"
    total_timesteps: int = 100000
    v_min: float = -500.0
    v_max: float = 500.0


@dataclass
class MjLabArgs(IsaacLabArgs):
    """mjlab (MuJoCo Warp) training flags."""

    env_name: str = "mjlab:flamingo_stairs_mix"
    num_envs: int = 4096
    num_updates: int = 4
    batch_size: int = 16384
    gamma: float = 0.99
    num_steps: int = 5
    total_timesteps: int = 100000
    eval_interval: int = 5000
    save_interval: int = 5000
    flat_fraction: float = 0.2
    """share of num_envs assigned to flat driving in mixed stair tasks (0.2 = 80% stairs / 20% flat)"""
    stair_num_steps: int = 10
    """number of continuous stairs per training lane"""
    stair_levels: int = 10
    """number of stair riser curriculum rows (stair_min_height -> stair_max_height)"""
    stair_min_height: float | None = None
    """optional minimum riser height (m) on curriculum row 0 (None keeps env default 0.02 m)"""
    stair_max_height: float = 0.16
    """maximum riser height (m) on the hardest curriculum row"""
    stair_max_init_level: int = 2
    """maximum initial curriculum level on reset"""
    stair_tread_min: float = 0.34
    """minimum stair tread depth (m)"""
    stair_tread_max: float = 0.40
    """maximum stair tread depth (m)"""
    stair_contact_lift: bool = True
    """enable contact-triggered wheel lift reward shaping"""
    shoulder_kp: float = 70.0
    """nominal shoulder PD proportional gain"""
    shoulder_kd: float = 2.0
    """nominal shoulder PD derivative gain"""
    shoulder_effort: float = 30.0
    """shoulder joint torque limit (Nm)"""
    wheel_kd: float = 1.5
    """nominal wheel velocity-control damping gain"""
    wheel_effort: float = 17.0
    """wheel joint torque limit (Nm)"""
    save_dir: str = "lab/mj_lab/logs/sacpp"
    """directory where mjlab SAC++ checkpoints and env configs are written"""


@dataclass
class FlamingoStairArgs(MjLabArgs):
    """Unwrapped v7.3 blind multi-step caster-assisted stair climbing (front nose pins restored)."""

    env_name: str = "mjlab:flamingo_stair"
    exp_name: str = "flamingo_v73_caster_stair"
    project: str = "flamingo_light_stairs_sacpp"
    shoulder_kp: float = 86.3
    shoulder_kd: float = 1.2
    shoulder_effort: float = 30.0
    wheel_kd: float = 0.92
    wheel_effort: float = 17.0
    stair_num_steps: int = 10
    stair_levels: int = 8
    stair_min_height: float | None = 0.06
    stair_max_height: float = 0.20
    stair_tread_min: float = 0.28
    stair_tread_max: float = 0.38
    stair_max_init_level: int = 3
    flat_fraction: float = 0.25
    total_timesteps: int = 100000
    eval_interval: int = 2500
    save_interval: int = 2500


@dataclass
class FlamingoStairMixArgs(FlamingoStairArgs):
    """Unwrapped v7.3 blind multi-step caster stairs + flat driving mix."""

    env_name: str = "mjlab:flamingo_stair_mix"
    exp_name: str = "flamingo_v73_stair_mix"
    flat_fraction: float = 0.25


@dataclass
class FlamingoJumpArgs(FlamingoStairArgs):
    """v7.3 button-triggered jump calibrated to real CHN4 hardware SysID (armature, friction, 4-Q Back-EMF)."""

    env_name: str = "mjlab:flamingo_v73_jump"
    exp_name: str = "flamingo_v73_jump"
    shoulder_kp: float = 81.5
    shoulder_kd: float = 1.12
    shoulder_effort: float = 35.0
    shoulder_armature: float = 0.040
    shoulder_back_emf_slope: float = 1.65
    wheel_kd: float = 0.84
    wheel_effort: float = 17.0
    total_timesteps: int = 30000


@dataclass
class FlamingoV73Chn4StairsMixArgs(FlamingoJumpArgs):
    """v7.3 bilateral bunny-hop stairs (4..18 cm) + flat mix calibrated to real CHN4 SysID (0..15 ms delay)."""

    env_name: str = "mjlab:flamingo_v73_chn4_stairs_mix"
    exp_name: str = "flamingo_v73_chn4_stairs"
    flat_fraction: float = 0.25
    stair_num_steps: int = 10
    stair_levels: int = 8  # 4, 6, 8, 10, 12, 14, 16, 18 cm
    stair_min_height: float | None = 0.04
    stair_max_height: float = 0.18
    stair_tread_min: float = 0.28
    stair_tread_max: float = 0.38
    stair_max_init_level: int = 2
    delay_min_lag: int = 0  # 0 ms
    delay_max_lag: int = 3  # 15 ms (centered on measured ~5 ms = 1 substep)
    total_timesteps: int = 60000
    eval_interval: int = 2500
    save_interval: int = 2500


@dataclass
class FlamingoStairsMixArgs(MjLabArgs):
    env_name: str = "mjlab:flamingo_stairs_mix"
    project: str = "flamingo_light_stairs_sacpp"


@dataclass
class FlamingoStairsRealMixArgs(MjLabArgs):
    env_name: str = "mjlab:flamingo_stairs_real_mix"
    project: str = "flamingo_light_stairs_sacpp"
    shoulder_kp: float = 80.0
    shoulder_kd: float = 1.8
    shoulder_effort: float = 30.0
    wheel_kd: float = 0.75
    wheel_effort: float = 17.0
    stair_max_height: float = 0.20
    stair_tread_min: float = 0.26
    stair_tread_max: float = 0.38
    stair_max_init_level: int = 2
    total_timesteps: int = 80000


@dataclass
class FlamingoStairsRealV71MixArgs(MjLabArgs):
    env_name: str = "mjlab:flamingo_stairs_real_v71_mix"
    project: str = "flamingo_light_stairs_sacpp"
    shoulder_kp: float = 90.0
    shoulder_kd: float = 2.0
    shoulder_effort: float = 30.0
    wheel_kd: float = 1.0
    wheel_effort: float = 17.0
    stair_max_height: float = 0.20
    stair_tread_min: float = 0.26
    stair_tread_max: float = 0.38
    stair_max_init_level: int = 2
    total_timesteps: int = 80000


@dataclass
class FlamingoStairsRealV72MixArgs(MjLabArgs):
    env_name: str = "mjlab:flamingo_stairs_real_v72_mix"
    project: str = "flamingo_light_stairs_sacpp"
    shoulder_kp: float = 90.0
    shoulder_kd: float = 1.5
    shoulder_effort: float = 30.0
    wheel_kd: float = 1.0
    wheel_effort: float = 17.0
    stair_min_height: float | None = 0.04
    stair_max_height: float = 0.22
    stair_tread_min: float = 0.26
    stair_tread_max: float = 0.38
    stair_max_init_level: int = 2
    total_timesteps: int = 200000
    eval_interval: int = 5000
    save_interval: int = 5000


@dataclass
class FlamingoStairsRealV73MixArgs(FlamingoStairsRealV72MixArgs):
    env_name: str = "mjlab:flamingo_stairs_real_v73_mix"
    shoulder_kp: float = 86.3
    shoulder_kd: float = 1.2
    wheel_kd: float = 0.92
    stair_num_steps: int = 10
    stair_levels: int = 8
    stair_min_height: float | None = 0.08
    stair_max_height: float = 0.22
    total_timesteps: int = 60000
    eval_interval: int = 2500
    save_interval: int = 2500


@dataclass
class FlamingoStairsRealV73Stage3MixArgs(FlamingoStairsRealV73MixArgs):
    """Stage 3 smooth tall-stair progression (12..22 cm in 1 cm steps, starting on 12..16 cm)."""

    env_name: str = "mjlab:flamingo_stairs_real_v73_stage3_mix"
    exp_name: str = "flamingo_v73_stage3_12_22cm"
    warmstart_actor: str | None = "v73_s2_55k.pt"
    actor_warmup_steps: int = 1000
    stair_num_steps: int = 10
    stair_levels: int = 11  # 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 cm
    stair_min_height: float | None = 0.12
    stair_max_height: float = 0.22
    stair_max_init_level: int = 4  # start on 12..16 cm (already mastered by Stage 2)
    total_timesteps: int = 100000
    eval_interval: int = 2500
    save_interval: int = 2500


@dataclass
class FlamingoStairsRealV73FlatFixMixArgs(FlamingoStairsRealV73MixArgs):
    """Fine-tune v7.3 Stage 3 (100k) for caster-free standing flat driving & steering while holding 18 cm stairs."""

    env_name: str = "mjlab:flamingo_stairs_real_v73_flatfix_mix"
    exp_name: str = "flamingo_v73_flatfix_12_19cm"
    warmstart_actor: str | None = "v73_s3_100k.pt"
    actor_warmup_steps: int = 1000
    flat_fraction: float = 0.35
    stair_num_steps: int = 10
    stair_levels: int = 8  # 12, 13, 14, 15, 16, 17, 18, 19 cm
    stair_min_height: float | None = 0.12
    stair_max_height: float = 0.19
    stair_max_init_level: int = 6  # spawn across 12..18 cm right away
    total_timesteps: int = 40000
    eval_interval: int = 2500
    save_interval: int = 2500


@dataclass
class Go2BipedalStandArgs(MjLabArgs):
    """Unitree Go2 quadruped -> rear-leg bipedal stand on mjlab + SAC++."""

    env_name: str = "mjlab:go2_bipedal_stand"
    exp_name: str = "go2_bipedal_stand"
    project: str = "go2_bipedal_stand_sacpp"
    hip_kp: float = 45.0
    hip_kd: float = 1.2
    hip_effort: float = 23.7
    knee_kp: float = 80.0
    knee_kd: float = 2.0
    knee_effort: float = 45.43
    delay_min_lag: int = 0
    delay_max_lag: int = 6
    mass_add_min: float = -3.0
    mass_add_max: float = 3.0
    rise_time: float = 2.5
    quadruped_fraction: float = 0.15
    upright_reset_fraction: float = 0.40
    transition_reset_fraction: float = 0.20
    total_timesteps: int = 50000
    eval_interval: int = 2500
    save_interval: int = 2500


@dataclass
class Go2BipedalWalkArgs(Go2BipedalStandArgs):
    """Unitree Go2 quadruped <-> rear-leg stand + velocity-tracked bipedal walking on mjlab + SAC++."""

    env_name: str = "mjlab:go2_bipedal_walk"
    exp_name: str = "go2_bipedal_walk"
    project: str = "go2_bipedal_walk_sacpp"
    go2_clap: bool = False
    quadruped_fraction: float = 0.08
    upright_reset_fraction: float = 0.40
    transition_reset_fraction: float = 0.15
    total_timesteps: int = 25000
    eval_interval: int = 2500
    save_interval: int = 2500
