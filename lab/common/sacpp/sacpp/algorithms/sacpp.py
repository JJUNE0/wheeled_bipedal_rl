"""SAC++ (the main method; co_gym algorithms/sacpp.py `SACPP`).

Source: Kim, Cho, Park, Han, "SAC++: Multi-Head Critics for Super-Fast Soft Actor-Critic" (technical report,
19 October 2026). Here it runs in FastTD3's massively parallel loop (core/trainer.py).

  critic        K C51 heads (101 atoms on [-5, 5]) on a shared raw projection (networks/multihead.py); with SALE on,
                the heads also read the fixed latents (networks/representation.py)
  target        UBOC shifted mixture of the K target heads with SAC's entropy term (utils/distributional.py)
  actor         tanh-Gaussian on the raw (normalised) observation, maximising mean_k Q_k - alpha * log pi
                (networks/actors.py); auto-tuned temperature
  replay        recent-mixture replay (buffers/rmr.py); FastTD3's reward normaliser with g_max = v_max
  exploration   repeated (temporally held) Gaussian noise (utils/noise_repeat.py)

Settings: SACPPConfig (CLI --sacppmh_<name>) and FastTD3's flags (config/hyperparams.py). Two presets:

  sacpp   (default) the current SAC++: the report's settings, then K 5 heads with a shared first layer, wide
          networks, no SALE, repeated noise, gamma 0.97, n-step 8 (config/sacpp.yaml)
  report  the technical report's Table 2 and its IsaacLab reference (config/sacpp_report.yaml)

A flag given on the command line always wins over the preset (one-factor tuning).
"""
from __future__ import annotations

import dataclasses
import math

import torch
from torch import nn, optim
from torch.amp import autocast

from sacpp.algorithms.base import MultiHeadAlgorithm
from sacpp.networks.actors import ReportActor
from sacpp.utils.cli import parse_dims, split_prefixed_argv
from sacpp.utils.distributional import categorical_std, head_value, multihead_ce_loss, uboc_target
from sacpp.utils.noise_repeat import RepeatedNoisePolicy

__all__ = ["LOG_KEYS", "PRESETS", "SACPP", "SACPPConfig", "apply_preset", "apply_report_preset", "apply_sacpp_preset",
           "split_sacpp_argv", "temperature_loss", "warpsac_target_entropy_per_dim"]

# diagnostics added to FastTD3's logs (-> benchlog's agent_stats.jsonl and the wandb relay)
LOG_KEYS = ("alpha", "alpha_loss", "entropy", "head_q_std", "q_next_mean", "target_outside_mass", "edge_low_mass",
            "edge_high_mass", "reward_norm_denominator", "dist_std", "target_dist_std")
_ACTOR_Q_MODES = ("first", "mean", "corrected")
PRESETS = ("sacpp", "report")


def warpsac_target_entropy_per_dim(sigma: float = 0.15) -> float:
    """WarpSAC's per-dimension target entropy, the entropy of N(0, sigma^2): 0.5 * log(2 pi e sigma^2) (~ -0.478)."""
    return 0.5 * math.log(2.0 * math.pi * math.e * sigma ** 2)


@dataclasses.dataclass
class SACPPConfig:
    """SAC++ settings (CLI --sacppmh_<name>). The field defaults are the base the presets start from (FastTD3's widths;
    TD3++ reads the critic and replay fields with these defaults); '# report:' / '# sacpp:' mark what each preset
    sets."""

    # --- critic: K C51 heads on a shared raw projection
    num_critics: int = 10              # K (UBOC needs K >= 2; K = 1 only with uboc_scale 0). sacpp: 5
    uboc_scale: float = 1.0            # multiplies UBOC's beta_K: 1 = the report, 0 = no shift (head-mean target)
    num_atoms: int = 101
    v_max: float = 5.0                 # support [-v_max, v_max]; also the reward normaliser's g_max unless g_max > 0
    g_max: float = 0.0                 # > 0: the reward normaliser's g_max apart from the support; 0 = v_max (report)
    actor_q_mode: str = "mean"         # what the actor maximises: 'first' head, head 'mean', 'corrected' mean - beta*std
    shared_layers: int = 0             # the first N hidden layers of head_dims shared by all heads (computed once);
                                       # 0 = the report's fully separate heads. sacpp: 1
    independent_critics: int = 0       # [ablation, RAL-SACPP A63] 1 = K fully separate critics, each with its own raw
                                       # projection too (nothing computed once); needs --sacppmh_shared_layers 0.
                                       # 0 = the shared raw projection (report and sacpp)
    sale: int = 1                      # 1 = the critic reads the SALE latents (z_s, z_sa; the report); 0 = (s, a) only
                                       # and no representation updates. sacpp: 0
    # --- replay
    rmr: int = 1                       # 1 = recent-mixture replay (buffers/rmr.py), 0 = FastTD3's uniform replay
    rmr_rho: float = 0.125             # recent window = newest rho fraction of the stored slots
    rmr_lambda: float = 0.45           # share of every batch drawn from the recent window
    replay_obs_host: int = 0           # 1 = host replay: the replay's observation arrays live in page-locked host RAM the
                                       # GPU reads directly (buffers/host_obs.py), so the 10M replay fits a 24 GB card;
                                       # same draws, same values, slower per vector step (RAL-SACPP A85-A90). 0 = all on
                                       # the GPU (default)
    # --- temperature (defaults = WarpSAC's IsaacLab values)
    alpha_init: float = 0.01           # report: 1; sacpp: 0.01
    alpha_lr: float = 3e-4
    target_entropy_per_dim: float = dataclasses.field(default_factory=warpsac_target_entropy_per_dim)
                                       # report: -1; sacpp: +0.215 (sigma 0.3)
    # --- actor
    log_std_min: float = -5.0          # report: -20
    log_std_max: float = 2.0
    # --- network shape and init
    preset: str = "sacpp"              # 'sacpp' (the current SAC++) or 'report' (the technical report)
    raw_dim: int = 0                   # critic raw projection width; 0 = FastTD3's critic_hidden_dim. report: 256;
                                       # sacpp: 1024
    head_dims: str = ""                # per-head hidden widths "256x256"; "" = FastTD3's h, h/2, h/4 (TD3++).
                                       # report: 256x256; sacpp: 1024x512x256
    actor_dims: str = "256x256"        # actor hidden widths. report: 256x256; sacpp: 512x256x128
    init: str = "fasttd3"              # 'fasttd3' (nn.Linear init) or 'orthogonal' (zero bias). report: orthogonal
    rep_target_period: int = 0         # 0: target-fixed pair Polyak'd every gradient update with --tau;
                                       # N > 0: every N vector steps. report: 2 (policy_update_delay)
    # --- exploration
    noise_repeat_mu: float = 0.0       # repeated exploration noise (utils/noise_repeat.py): P(n) ~ n^-mu; 0 = off.
                                       # sacpp: 2
    noise_repeat_max: int = 16         #   longest hold n. sacpp: 16
    # --- order and precision (FastTD3-framework choices, Tier C)
    target_fp32: int = 1               # 1 = the target critic's forward in fp32; 0 = under the AMP dtype. sacpp: 0
    actor_first: int = 0               # 1 = a due actor (and temperature) update runs BEFORE the critic update (the
                                       # report's co_gym order); 0 = after it (FastTD3's order)
    actor_critic_wgrad: int = 1        # 1 = the actor step's backward also computes the critic's weight gradients, which
                                       # are discarded; 0 = the actor reads a detached view of the critic. sacpp: 0
    # --- diagnostics, checkpoints and compile (read by core/trainer.py)
    qbias_evals: str = "2x6x10"        # periodic evaluations (1-based, 'x'-separated) after which one stochastic
                                       # rollout measures the critic's bias against the realised soft return; '' = off
    save_ckpt_evals: str = "10"        # periodic evaluations after which the full checkpoint is written to BENCH_OUT as
                                       # checkpoint_eval<k>.pt; '' = off
    profile_steps: int = 0             # > 0: time the loop's phases over that many vector steps (utils/profile.py)
    obsnorm_persistent_reductions: int = 1  # 0 = compile the observation normalisers with inductor's Triton
                                       # persistent reductions off (that compile only): Triton 3.3 (torch 2.7) fails in
                                       # RemoveLayoutConversions on their fused mean/var kernel at obs dim 310 / 256
                                       # (Rough-G1 / Rough-H1). Use 0 on Rough; 1 = default compile
    compile_cache: str = ""            # torch.compile cache file (*.mc), loaded before compiling and written after
                                       # training if absent (utils/compile_cache.py); '' = off

    def validate(self) -> "SACPPConfig":
        if self.num_critics < 1:
            raise ValueError(f"--sacppmh_num_critics must be >= 1, got {self.num_critics}")
        if self.num_critics == 1 and (self.uboc_scale != 0.0 or self.actor_q_mode == "corrected"):
            # one head has no spread, so UBOC's std is undefined: K = 1 only as the plain C51 target
            raise ValueError("--sacppmh_num_critics 1 needs --sacppmh_uboc_scale 0 and an actor_q_mode other than "
                             f"'corrected' (UBOC needs a std over K >= 2 heads); got uboc_scale {self.uboc_scale}, "
                             f"actor_q_mode {self.actor_q_mode!r}")
        if not self.uboc_scale >= 0.0:
            raise ValueError(f"--sacppmh_uboc_scale must be >= 0, got {self.uboc_scale}")
        for name in ("sale", "independent_critics", "target_fp32", "actor_critic_wgrad", "actor_first", "obsnorm_persistent_reductions", "rmr",
                     "replay_obs_host"):
            if getattr(self, name) not in (0, 1):
                raise ValueError(f"--sacppmh_{name} must be 0 or 1, got {getattr(self, name)}")
        if self.profile_steps < 0 or self.shared_layers < 0:
            raise ValueError("--sacppmh_profile_steps and --sacppmh_shared_layers must be >= 0")
        if self.independent_critics and self.shared_layers:
            raise ValueError("--sacppmh_independent_critics 1 needs --sacppmh_shared_layers 0 (preset sacpp sets 1), got "
                             f"shared_layers {self.shared_layers}")
        if self.compile_cache and not self.compile_cache.endswith(".mc"):
            raise ValueError(f"--sacppmh_compile_cache must name a .mc file, got {self.compile_cache!r}")
        if self.num_atoms < 2:
            raise ValueError(f"--sacppmh_num_atoms must be >= 2, got {self.num_atoms}")
        if not self.v_max > 0.0:
            raise ValueError(f"--sacppmh_v_max must be > 0, got {self.v_max}")
        if not self.g_max >= 0.0:
            raise ValueError(f"--sacppmh_g_max must be >= 0 (0 = v_max), got {self.g_max}")
        if self.actor_q_mode not in _ACTOR_Q_MODES:
            raise ValueError(f"--sacppmh_actor_q_mode must be one of {_ACTOR_Q_MODES}, got {self.actor_q_mode!r}")
        if not (0.0 < self.rmr_rho <= 1.0 and 0.0 <= self.rmr_lambda <= 1.0):
            raise ValueError(f"need 0 < rmr_rho <= 1 and 0 <= rmr_lambda <= 1, got {self.rmr_rho}, {self.rmr_lambda}")
        if not self.alpha_init > 0.0:
            raise ValueError(f"--sacppmh_alpha_init must be > 0, got {self.alpha_init}")
        if self.preset not in PRESETS:
            raise ValueError(f"--sacppmh_preset must be one of {PRESETS}, got {self.preset!r}")
        if self.init not in ("fasttd3", "orthogonal"):
            raise ValueError(f"--sacppmh_init must be 'fasttd3' or 'orthogonal', got {self.init!r}")
        for name in ("head_dims", "actor_dims"):
            parse_dims(getattr(self, name))
        if not parse_dims(self.actor_dims):
            raise ValueError("--sacppmh_actor_dims must name at least one hidden width")
        if self.raw_dim < 0 or self.rep_target_period < 0:
            raise ValueError("--sacppmh_raw_dim and --sacppmh_rep_target_period must be >= 0")
        if not self.log_std_min < self.log_std_max:
            raise ValueError(f"need log_std_min < log_std_max, got {self.log_std_min}, {self.log_std_max}")
        if self.noise_repeat_mu < 0 or self.noise_repeat_max < 1:
            raise ValueError("need --sacppmh_noise_repeat_mu >= 0 (0 = off) and --sacppmh_noise_repeat_max >= 1")
        return self

    def reward_g_max(self) -> float:
        """The reward normaliser's g_max: --sacppmh_g_max if set, else the support's v_max (the report)."""
        return self.g_max or self.v_max


def split_sacpp_argv(argv):
    """(SACPPConfig from the --sacppmh_* tokens, argv without them)."""
    return split_prefixed_argv(argv, "--sacppmh_", SACPPConfig)


def _explicit(argv, name: str) -> bool:
    """True if --name (or --name-with-dashes) was given on the command line."""
    flags = {f"--{name}", f"--{name.replace('_', '-')}"}
    return any(tok.partition("=")[0] in flags for tok in argv)


def _putter(argv, applied):
    def put(obj, name, value, flag):
        if not _explicit(argv, flag):
            setattr(obj, name, value)
            applied[flag] = value
    return put


def apply_report_preset(args, mh_args: "SACPPConfig", td3r_args, argv):
    """Preset 'report': the technical report's settings (Table 2, tier A) and its IsaacLab reference block (tier B:
    n-step 3, 10M-transition replay, 100k warm-up), over FastTD3's args / SACPPConfig / RepresentationConfig. A flag
    given explicitly on the command line always wins. The regime (num_envs, batch, updates per vector step) is NOT set
    here: FastTD3's IsaacLab task defaults give 4096 / 32768 / 4; the report's own is 1024 / 2048 / 2. Tier C
    (FastTD3-framework, kept): critic-then-actor order in a step, fp32 target forward, observation normalisation,
    critic weight gradients computed (and discarded) in the actor step. Returns {flag: value} applied."""
    applied = {}
    put = _putter(argv, applied)
    # tier A: networks and optimisation
    for name, value in (("raw_dim", 256), ("head_dims", "256,256"), ("actor_dims", "256,256"), ("init", "orthogonal"),
                        ("log_std_min", -20.0), ("log_std_max", 2.0), ("alpha_init", 1.0),
                        ("target_entropy_per_dim", -1.0), ("alpha_lr", 3e-4), ("rep_target_period", 2)):
        put(mh_args, name, value, f"sacppmh_{name}")
    for name, value in (("tau", 0.005), ("weight_decay", 0.0), ("critic_learning_rate", 3e-4),
                        ("actor_learning_rate", 3e-4), ("critic_learning_rate_end", 3e-4),
                        ("actor_learning_rate_end", 3e-4), ("use_grad_norm_clipping", False), ("policy_frequency", 2)):
        put(args, name, value, name)
    # representation on the interaction (vector-step) clock: one online update per vector step, refresh every 250
    put(td3r_args, "repr_delay", int(args.num_updates), "td3r_repr_delay")
    put(td3r_args, "fixed_encoder_update_freq_base", 250, "td3r_fixed_encoder_update_freq_base")
    # tier B: the report's IsaacLab reference (sacpp_config.yaml comments)
    put(args, "num_steps", 3, "num_steps")
    put(args, "buffer_size", math.ceil(10_000_000 / args.num_envs), "buffer_size")
    put(args, "learning_starts", math.ceil(100_000 / args.num_envs), "learning_starts")
    mh_args.validate()
    td3r_args.validate()
    return applied


# The current SAC++ over the report preset (config/sacpp.yaml): (object, field, value) with the CLI flag name of each.
SACPP_PRESET = (
    ("sacppmh", "num_critics", 5),                  # K 5 heads
    ("sacppmh", "shared_layers", 1),                # the heads share their first hidden layer
    ("sacppmh", "actor_critic_wgrad", 0),           # no critic weight gradients in the actor step
    ("sacppmh", "target_fp32", 0),                  # target critic under bf16 autocast
    ("sacppmh", "sale", 0),                         # no SALE latents, no representation updates
    ("sacppmh", "noise_repeat_mu", 2.0),            # repeated exploration noise, P(n) ~ n^-2
    ("sacppmh", "noise_repeat_max", 16),            #   n <= 16
    ("sacppmh", "head_dims", "1024x512x256"),       # FastTD3's critic widths per head
    ("sacppmh", "raw_dim", 1024),                   # raw projection 1024
    ("sacppmh", "actor_dims", "512x256x128"),       # FastTD3's actor widths
    ("sacppmh", "alpha_init", 0.01),                # WarpSAC's temperature start
    ("sacppmh", "target_entropy_per_dim", warpsac_target_entropy_per_dim(0.3)),   # entropy of N(0, 0.3^2) (RAL-SACPP A81-A84)
    ("sacppmh", "uboc_scale", 0.0),                 # no UBOC shift: head-mean target (RAL-SACPP A82/A84)
    ("fasttd3", "gamma", 0.97),
    ("fasttd3", "num_steps", 8),                    # FastTD3's IsaacLab n-step
    ("fasttd3", "batch_size", 16384),               # replay batch (RAL-SACPP A72: same return as 32768, -19.8% per vector step)
)


def apply_sacpp_preset(args, mh_args: "SACPPConfig", td3r_args, argv):
    """Preset 'sacpp' (the default): the report preset, then the current SAC++'s changes to it (SACPP_PRESET). A flag
    given explicitly on the command line always wins. Returns {flag: value} applied."""
    applied = apply_report_preset(args, mh_args, td3r_args, argv)
    put = _putter(argv, applied)
    for owner, name, value in SACPP_PRESET:
        if owner == "sacppmh":
            put(mh_args, name, value, f"sacppmh_{name}")
        else:
            put(args, name, value, name)
    mh_args.validate()
    return applied


def apply_preset(args, mh_args: "SACPPConfig", td3r_args, argv):
    """Apply --sacppmh_preset ('sacpp' or 'report')."""
    fn = {"sacpp": apply_sacpp_preset, "report": apply_report_preset}[mh_args.preset]
    return fn(args, mh_args, td3r_args, argv)


def temperature_loss(log_alpha, log_probs, target_entropy: float):
    """The report's temperature objective -mean_b[alpha * (log pi(a|s) + target_entropy).detach()]."""
    return -(log_alpha.exp() * (log_probs.detach().float() + target_entropy)).mean()


class SACPP(MultiHeadAlgorithm):
    """SAC++ on FastTD3's loop: update_critic (UBOC target with the entropy term), update_actor (actor, then one
    temperature step), repeated exploration noise."""

    name = "SAC++ multi-head (FastTD3 framework)"
    log_keys = LOG_KEYS

    @staticmethod
    def resolve_settings(args, config, rep_config, argv) -> None:
        print(f"SAC++ preset {config.preset!r}:", apply_preset(args, config, rep_config, argv))

    @property
    def rep_target_period(self) -> int:
        return self.config.rep_target_period

    # ---------------------------------------------------------------------------------------------- networks
    def make_actor(self):
        """The report's tanh-Gaussian MLP actor on the raw (normalised) actor observation (--sacppmh_actor_dims)."""
        cfg = self.config
        return ReportActor, {
            "n_obs": self.n_obs,
            "n_act": self.n_act,
            "dims": parse_dims(cfg.actor_dims),
            "log_std_min": cfg.log_std_min,
            "log_std_max": cfg.log_std_max,
            # FastTD3's IsaacLab wrapper scales actions by action_bounds: log pi gets that Jacobian
            "action_bounds": self.args.action_bounds if self.env_type == "isaaclab" else 1.0,
            "device": self.device,
        }

    @property
    def latent_dim(self) -> int:
        """Width of each SALE latent the critic reads (0 with --sacppmh_sale 0)."""
        return self.rep_config.latent_state_dim if self.config.sale else 0

    @property
    def uses_representation(self) -> bool:
        return bool(self.config.sale)

    @property
    def actor_first(self) -> bool:
        return bool(self.config.actor_first)

    def critic_kwargs(self) -> dict:
        cfg = self.config
        return {
            "n_obs": self.n_critic_obs,
            "n_act": self.n_act,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.args.critic_hidden_dim,
            "num_critics": cfg.num_critics,
            "num_atoms": cfg.num_atoms,
            "v_max": cfg.v_max,
            "device": self.device,
            "raw_dim": cfg.raw_dim,
            "head_dims": parse_dims(cfg.head_dims),
            "init": cfg.init,
            "shared_layers": cfg.shared_layers,
            "independent_critics": bool(cfg.independent_critics),
        }

    def on_representation_built(self) -> None:
        self.target_entropy = self.config.target_entropy_per_dim * self.n_act
        print(f"Using {self.name}: target entropy {self.target_entropy:.3f}")

    def build_extra(self) -> None:
        # temperature: auto-tuned log alpha with its own Adam (the report's), no LR schedule; an nn.Parameter so
        # torch.compile treats it like the networks' parameters
        self.log_alpha = nn.Parameter(torch.full((1,), math.log(self.config.alpha_init), device=self.device))
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=torch.tensor(self.config.alpha_lr, device=self.device))

    def rollout_policy(self, policy):
        """Repeated exploration noise when --sacppmh_noise_repeat_mu > 0. Only the rollout policy changes; evaluation
        and the updates do not."""
        cfg = self.config
        if cfg.noise_repeat_mu <= 0:
            return policy
        dist_params = self.actor_detach.dist_params
        if self.args.compile:
            dist_params = torch.compile(dist_params, mode=None)
        print(f"Exploration: repeated noise, P(n) ~ n^-{cfg.noise_repeat_mu}, n <= {cfg.noise_repeat_max}")
        return RepeatedNoisePolicy(dist_params, cfg.noise_repeat_mu, cfg.noise_repeat_max, seed=self.args.seed)

    @torch.no_grad()
    def q_heads(self, critic_obs, actions):
        """[diagnostic: Q bias] the online critic's expected values [K, B] (fp32) for normalised critic observations and
        actions, as the critic reads them in update_critic (the 'fixed' representation pair)."""
        with autocast(device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled):
            z_s, z_sa = self._features("fixed", critic_obs, actions)
            logits = self.qnet(critic_obs, actions, z_s, z_sa)
        return self.qnet.get_value(logits.float())

    # ---------------------------------------------------------------------------------------------- updates
    def _features(self, pair: str, obs, act):
        """(z_s, z_sa) the critic reads: the representation's 'fixed' or 'target' pair; zero-width with --sacppmh_sale
        0."""
        if not self.config.sale:
            empty = obs.new_zeros((obs.shape[0], 0))
            return empty, empty
        return (self.rep.fixed_features if pair == "fixed" else self.rep.target_features)(obs, act)

    def update_critic(self, data, logs_dict):
        """Cross-entropy of the K heads to the UBOC target with SAC's entropy term."""
        args, cfg = self.args, self.config
        with autocast(
            device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
        ):
            observations = data["observations"]
            next_observations = data["next"]["observations"]
            if self.asymmetric_obs:
                critic_observations = data["critic_observations"]
                next_critic_observations = data["next"]["critic_observations"]
            else:
                critic_observations = observations
                next_critic_observations = next_observations
            actions = data["actions"]
            rewards = data["next"]["rewards"]
            dones = data["next"]["dones"].bool()
            truncations = data["next"]["truncations"].bool()
            if args.disable_bootstrap:
                bootstrap = (~dones).float()
            else:
                bootstrap = (truncations | ~dones).float()

            discount = args.gamma ** data["next"]["effective_n_steps"]

            with torch.no_grad():
                # a' ~ pi(.|s') from the current actor and temperature
                next_state_actions, next_state_log_probs = self.actor.sample(next_observations)
                # the target critic reads the target-fixed latents of (s_{t+n}, a')
                next_z_s, next_z_sa = self._features("target", next_critic_observations, next_state_actions)
                target_inputs = (next_critic_observations, next_state_actions, next_z_s, next_z_sa)
                if cfg.target_fp32:
                    # the target critic in fp32 outside autocast (bf16 rounding of Q can collapse the head std)
                    with autocast(device_type=self.amp_device_type, enabled=False):
                        t_logits = self.qnet_target(*(x.float() for x in target_inputs))
                else:
                    # the target critic under the AMP dtype, its logits back in fp32
                    t_logits = self.qnet_target(*target_inputs).float()
                # UBOC shifted-mixture target over the K target heads, in fp32 outside autocast
                with autocast(device_type=self.amp_device_type, enabled=False):
                    target_dist, target_stats = uboc_target(
                        t_logits,
                        rewards,
                        bootstrap,
                        discount,
                        self.log_alpha.exp().detach() * next_state_log_probs.float(),
                        self.qnet_target.q_support,
                        self.beta,
                    )

            # the online critic reads the fixed latents of (s, a)
            with torch.no_grad():
                z_s, z_sa = self._features("fixed", critic_observations, actions)
            qf = self.qnet(critic_observations, actions, z_s, z_sa)
            qf_loss, (edge_low, edge_high) = multihead_ce_loss(qf, target_dist)
            # dist_std / target_dist_std: the spread within a head (online, and of the target), on the batch's first
            # 1024 samples; a diagnostic only
            support = self.qnet_target.q_support
            dist_std = categorical_std(torch.softmax(qf[:, :1024].detach().float(), dim=-1), support)
            target_dist_std = categorical_std(target_dist[:1024], support)

        self.q_optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(qf_loss).backward()
        self.scaler.unscale_(self.q_optimizer)
        if args.use_grad_norm_clipping:
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.qnet.parameters(),
                max_norm=args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
            )
        else:
            critic_grad_norm = torch.tensor(0.0, device=self.device)
        self.scaler.step(self.q_optimizer)
        self.scaler.update()

        logs_dict["critic_grad_norm"] = critic_grad_norm.detach()
        logs_dict["qf_loss"] = qf_loss.detach()
        logs_dict["qf_max"] = target_stats["q_next_mean"].max().detach()
        logs_dict["qf_min"] = target_stats["q_next_mean"].min().detach()
        logs_dict["head_q_std"] = target_stats["head_q_std"].detach()
        logs_dict["q_next_mean"] = target_stats["q_next_mean"].mean().detach()   # batch mean of the target's value
        logs_dict["target_outside_mass"] = target_stats["target_outside_mass"].detach()
        logs_dict["edge_low_mass"] = edge_low.detach()
        logs_dict["edge_high_mass"] = edge_high.detach()
        logs_dict["dist_std"] = dist_std.detach()
        logs_dict["target_dist_std"] = target_dist_std.detach()
        return logs_dict

    def update_actor(self, data, logs_dict):
        """Actor (maximise the heads' value minus alpha * log pi), then one temperature step."""
        cfg, args = self.config, self.args
        with autocast(
            device_type=self.amp_device_type, dtype=self.amp_dtype, enabled=self.amp_enabled
        ):
            critic_observations = (
                data["critic_observations"]
                if self.asymmetric_obs
                else data["observations"]
            )

            # a ~ pi(.|s) reparameterised; mean_b[alpha * log pi(a|s) - agg_k Q_k(s, a)], Q_k the heads' expected
            # values. The fixed representation pair is frozen, but dQ/da also flows through z_sa
            pi_actions, log_probs = self.actor.sample(data["observations"])
            alpha = self.log_alpha.exp().detach()
            if cfg.sale:
                with torch.no_grad():
                    z_s_pi = self.rep.fixed_encoder(critic_observations)
                z_sa_pi = self.rep.fixed_predictor(z_s_pi, pi_actions)
            else:
                z_s_pi, z_sa_pi = self._features("fixed", critic_observations, pi_actions)
            # actor_critic: the critic, with --sacppmh_actor_critic_wgrad 0 called with detached parameters (base)
            if cfg.actor_q_mode == "corrected":
                # a std across heads needs fp32 heads
                with autocast(device_type=self.amp_device_type, enabled=False):
                    logits_pi = self.actor_critic(critic_observations.float(), pi_actions.float(), z_s_pi.float(),
                                                  z_sa_pi.float())
            else:
                logits_pi = self.actor_critic(critic_observations, pi_actions, z_s_pi, z_sa_pi)
            qf_pi = self.qnet.get_value(logits_pi)
            actor_loss = (
                alpha * log_probs.float() - head_value(qf_pi, cfg.actor_q_mode, self.beta)
            ).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(actor_loss).backward()
        self.scaler.unscale_(self.actor_optimizer)
        if args.use_grad_norm_clipping:
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(),
                max_norm=args.max_grad_norm if args.max_grad_norm > 0 else float("inf"),
            )
        else:
            actor_grad_norm = torch.tensor(0.0, device=self.device)
        self.scaler.step(self.actor_optimizer)
        self.scaler.update()

        # temperature: one step with every actor update, from that update's log pi
        alpha_loss = temperature_loss(self.log_alpha, log_probs, self.target_entropy)
        self.alpha_optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(alpha_loss).backward()
        self.scaler.unscale_(self.alpha_optimizer)
        self.scaler.step(self.alpha_optimizer)
        self.scaler.update()

        logs_dict["actor_grad_norm"] = actor_grad_norm.detach()
        logs_dict["actor_loss"] = actor_loss.detach()
        logs_dict["alpha"] = alpha.mean()
        logs_dict["alpha_loss"] = alpha_loss.detach()
        logs_dict["entropy"] = -log_probs.detach().float().mean()
        return logs_dict

    # ---------------------------------------------------------------------------------------------- logging
    @torch.no_grad()
    def reward_normalizer_denominator(self):
        """The current divisor of the RewardNormalizer, max(std(G) + eps, max|G| / g_max)."""
        rn = self.reward_normalizer
        return torch.maximum(rn.G_rms.std[0] + rn.epsilon, (rn.G_r_max / rn.g_max).reshape(())).float()

    def diagnostics(self, logs_dict) -> dict:
        """Temperature, head std, support saturation, reward scale."""
        out = super().diagnostics(logs_dict)
        out["reward_norm_denominator"] = self.reward_normalizer_denominator()
        return out
