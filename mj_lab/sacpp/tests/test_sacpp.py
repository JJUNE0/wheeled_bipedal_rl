"""SAC++ (sacpp/algorithms/sacpp.py) and its pieces on CPU with fake tensors: settings and the two presets, the
multi-head critic, the distributional maths, the actor, RMR and the one-step sampler (no Isaac Sim, tyro, tensordict or
wandb needed)."""
import math
import sys
import types

import pytest
import torch

from sacpp.algorithms.sacpp import (
    SACPP_PRESET,
    SACPPConfig,
    apply_preset,
    apply_report_preset,
    apply_sacpp_preset,
    split_sacpp_argv,
    temperature_loss,
    warpsac_target_entropy_per_dim,
)
from sacpp.buffers.one_step import sample_one_step
from sacpp.buffers.rmr import make_rmr_buffer_class, rmr_counts, rmr_slot_indices
from sacpp.networks.actors import ReportActor
from sacpp.networks.multihead import MHCritic
from sacpp.networks.representation import RepresentationConfig
from sacpp.utils.cli import parse_dims
from sacpp.utils.distributional import beta_k, categorical_std, head_value, multihead_ce_loss, uboc_target


def test_defaults_follow_the_report_and_warpsac_temperature():
    a = SACPPConfig()
    assert (a.num_critics, a.num_atoms, a.v_max, a.actor_q_mode, a.rmr, a.rmr_rho, a.rmr_lambda) == (
        10, 101, 5.0, "mean", 1, 0.125, 0.45)
    assert a.alpha_init == 0.01 and a.alpha_lr == 3e-4
    assert a.target_entropy_per_dim == pytest.approx(0.5 * math.log(2 * math.pi * math.e * 0.15 ** 2))
    assert warpsac_target_entropy_per_dim() == pytest.approx(-0.4782, abs=1e-4)


def test_split_argv_takes_only_sacppmh_flags():
    args, rest = split_sacpp_argv(["x.py", "--sacppmh_num_critics", "4", "--env_name", "E", "--sacppmh-rmr=0"])
    assert args.num_critics == 4 and args.rmr == 0
    assert rest == ["x.py", "--env_name", "E"]
    with pytest.raises(ValueError):
        split_sacpp_argv(["--sacppmh_num_critics", "1"])              # K1 needs UBOC off
    with pytest.raises(ValueError):
        split_sacpp_argv(["--sacppmh_num_critics", "1", "--sacppmh_uboc_scale", "0", "--sacppmh_actor_q_mode",
                          "corrected"])
    with pytest.raises(ValueError):
        split_sacpp_argv(["--sacppmh_num_critics", "0", "--sacppmh_uboc_scale", "0"])
    k1, _ = split_sacpp_argv(["--sacppmh_num_critics", "1", "--sacppmh_uboc_scale", "0"])
    assert k1.num_critics == 1 and k1.uboc_scale == 0.0
    with pytest.raises(ValueError):
        split_sacpp_argv(["--sacppmh_bogus", "1"])


def test_beta_k_matches_the_report():
    assert beta_k(2) == pytest.approx(1 / math.sqrt(2))
    assert beta_k(3) == pytest.approx(2 / math.pi)
    assert beta_k(10) == pytest.approx(0.58, abs=0.01)


def _critic(k=10, m=101, n_obs=7, n_act=3, h=32):
    torch.manual_seed(0)
    return MHCritic(n_obs, n_act, latent_dim=4, hidden_dim=h, num_critics=k, num_atoms=m, v_max=5.0)


def test_critic_shapes_shared_projection_and_near_uniform_start():
    c = _critic()
    B = 6
    obs, act, zs, zsa = torch.randn(B, 7), torch.randn(B, 3), torch.randn(B, 4), torch.randn(B, 4)
    logits = c(obs, act, zs, zsa)
    assert logits.shape == (10, B, 101)
    assert c.raw_projection.weight.shape == (32, 10)            # one projection for every head
    p = torch.softmax(logits, -1)
    assert (p - 1 / 101).abs().max() < 2e-3                     # gain-0.01 output: near-uniform distributions
    assert torch.all(c.out.bias == 0)
    v = c.get_value(logits)
    assert v.shape == (10, B) and v.abs().max() < 0.2
    # heads are independent: perturbing head 3's first layer changes only head 3
    with torch.no_grad():
        c.hidden[0].weight[3] += 1.0
    v2 = c.get_value(c(obs, act, zs, zsa))
    changed = (v2 - v).abs().amax(1) > 0
    assert changed.tolist() == [i == 3 for i in range(10)]


def _logits_from_values(values, support, temp=0.05):
    """[K, B] target expected values -> sharply peaked logits [K, B, M] whose expectation ~ values (inside support)."""
    return -((support.view(1, 1, -1) - values.unsqueeze(-1)) ** 2) / temp


def test_k1_target_is_the_single_heads_c51_target_and_finite():
    """[variant: K1] one head, uboc_scale 0 (beta 0): no NaN from the K = 1 std; the target is that head's C51 target,
    and K = 1 equals K = 2 with two identical heads at beta 0."""
    support = torch.linspace(-5, 5, 101)
    torch.manual_seed(2)
    B = 32
    t_logits = _logits_from_values(torch.rand(1, B) * 2 - 1, support)
    q = (torch.softmax(t_logits, -1) * support).sum(-1)
    rewards, bootstrap = torch.rand(B) * 0.5, (torch.rand(B) > 0.2).float()
    discount, alpha_logp = torch.full((B,), 0.97 ** 8), torch.rand(B) * 0.1 - 0.05
    target, stats = uboc_target(t_logits, rewards, bootstrap, discount, alpha_logp, support, 0.0)
    assert torch.isfinite(target).all() and stats["head_q_std"].item() == 0.0
    expected = rewards + bootstrap * discount * (q[0] - alpha_logp)
    torch.testing.assert_close((target * support).sum(-1), expected, atol=1e-4, rtol=0)
    twin, _ = uboc_target(t_logits.expand(2, -1, -1), rewards, bootstrap, discount, alpha_logp, support, 0.0)
    torch.testing.assert_close(target, twin)
    assert torch.equal(head_value(q, "mean", 0.0), q[0])
    critic = _critic(k=1)
    out = critic(torch.randn(5, 7), torch.randn(5, 3), torch.randn(5, 4), torch.randn(5, 4))
    assert out.shape == (1, 5, 101) and torch.isfinite(out).all()


def test_within_head_spread_diagnostics():
    """categorical_std: zero for a point mass, the two-point std for two equal atoms."""
    z = torch.linspace(-5.0, 5.0, 101)
    point = torch.zeros(2, 3, 101)
    point[..., 60] = 1.0
    torch.testing.assert_close(categorical_std(point, z), torch.tensor(0.0))
    two = torch.zeros(4, 101)
    two[:, 40], two[:, 60] = 0.5, 0.5                     # atoms -1 and +1
    torch.testing.assert_close(categorical_std(two, z), torch.tensor(1.0))


def test_reward_g_max_defaults_to_the_support_and_can_be_set_apart():
    assert SACPPConfig().reward_g_max() == 5.0
    assert SACPPConfig(v_max=10.0).reward_g_max() == 10.0
    assert SACPPConfig(v_max=10.0, g_max=5.0).validate().reward_g_max() == 5.0
    with pytest.raises(ValueError):
        SACPPConfig(g_max=-1.0).validate()


def test_two_heads_give_the_twin_minimum():
    support = torch.linspace(-5, 5, 101)
    values = torch.tensor([[0.3, -1.0, 2.0], [1.1, -0.2, 1.5]])
    t_logits = _logits_from_values(values, support)
    q = (torch.softmax(t_logits, -1) * support).sum(-1)
    zero = torch.zeros(3)
    target, _ = uboc_target(t_logits, zero, torch.ones(3), torch.ones(3), zero, support, beta_k(2))
    torch.testing.assert_close((target * support).sum(-1), q.min(0).values, atol=1e-4, rtol=0)


def test_outside_mass_counts_clipped_atoms():
    support = torch.linspace(-5, 5, 101)
    t_logits = torch.zeros(3, 2, 101)                 # uniform mixture
    rewards = torch.tensor([0.0, 10.0])                # second sample: every shifted atom >= 5 -> all outside
    target, stats = uboc_target(t_logits, rewards, torch.ones(2), torch.ones(2), torch.zeros(2), support, 0.5)
    torch.testing.assert_close(target.sum(-1), torch.ones(2))
    assert target[1, -1].item() == pytest.approx(1.0)
    # 100 of the 101 equal-mass atoms land above 5 (10 - 5 = 5 sits on the edge), averaged over the batch of 2
    assert stats["target_outside_mass"].item() == pytest.approx(100 / 101 / 2)


def test_critic_loss_is_ce_averaged_over_heads_and_actor_values():
    logits = torch.randn(4, 5, 11)
    target = torch.softmax(torch.randn(5, 11), -1)
    loss, (lo, hi) = multihead_ce_loss(logits, target)
    ref = torch.stack([-(target * torch.log_softmax(logits[k], -1)).sum(-1).mean() for k in range(4)]).mean()
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(lo, torch.softmax(logits, -1)[..., 0].mean())
    torch.testing.assert_close(hi, torch.softmax(logits, -1)[..., -1].mean())
    q = torch.randn(4, 5)
    torch.testing.assert_close(head_value(q, "mean", 0.6), q.mean(0))
    torch.testing.assert_close(head_value(q, "first", 0.6), q[0])
    torch.testing.assert_close(head_value(q, "corrected", 0.6), q.mean(0) - 0.6 * q.std(0))


def test_temperature_loss_raises_alpha_when_entropy_is_below_target():
    log_alpha = torch.zeros(1, requires_grad=True)
    log_probs = torch.full((8,), 2.0)                  # entropy -2 < target -0.5 * n
    temperature_loss(log_alpha, log_probs, target_entropy=-1.0).backward()
    assert log_alpha.grad.item() < 0                   # gradient descent increases log alpha


def test_rmr_counts_match_the_report():
    assert rmr_counts(256, 1_000_000, 0.125, 0.45) == (125_000, 115)


def test_rmr_indices_recent_share_window_and_wraparound():
    torch.manual_seed(0)
    # not full: ptr = 1000 valid slots, window = newest 125 slots [875, 1000)
    idx = rmr_slot_indices(1000, (64, 50), ptr=1000, buffer_size=4000, rho=0.125, lam=0.45)
    assert idx.shape == (64, 50) and idx.min() >= 0 and idx.max() < 1000
    n_recent = ((idx >= 875) & (idx < 1000)).sum().item()
    assert n_recent >= round(0.45 * 3200)              # exact recent draws + uniform ones that land there
    assert n_recent == pytest.approx(round(0.45 * 3200) + 0.125 * (3200 - 1440), abs=60)
    # full and wrapped: ptr = 4100 with 1000 slots -> newest slot 99; window of 125 = [975, 1000) U [0, 100)
    idx = rmr_slot_indices(1000, (64, 50), ptr=4100, buffer_size=1000, rho=0.125, lam=1.0)
    assert set(idx.unique().tolist()) <= set(range(975, 1000)) | set(range(0, 100))
    # n-step guard before full: high = ptr - n + 1 bounds the window
    idx = rmr_slot_indices(98, (8, 8), ptr=100, buffer_size=1000, rho=0.5, lam=1.0)
    assert idx.min() >= 49 and idx.max() <= 97


def _fake_module_buffer():
    mod = types.ModuleType("fake_fast_td3_utils_rmr")
    mod.torch = torch
    src = '''
class SimpleReplayBuffer:
    def __init__(self, n_env, buffer_size):
        self.n_env, self.buffer_size, self.ptr, self.device = n_env, buffer_size, 0, None
    def sample(self, batch_size):
        return torch.randint(0, min(self.buffer_size, self.ptr), (self.n_env, batch_size), device=self.device)
'''
    exec(src, mod.__dict__)
    mod.SimpleReplayBuffer.__module__ = mod.__name__
    sys.modules[mod.__name__] = mod
    return mod


def test_rmr_buffer_class_swaps_randint_for_one_sample_only():
    mod = _fake_module_buffer()
    cls = make_rmr_buffer_class(mod.SimpleReplayBuffer, rho=0.1, lam=1.0)
    rb = cls(4, 1000)
    rb.ptr = 1500                                       # full; newest slot 499, window [400, 500)
    idx = rb.sample(16)
    assert idx.shape == (4, 16) and idx.min() >= 400 and idx.max() < 500
    assert mod.torch is torch


def test_sample_one_step_uses_the_rmr_sampler():
    mod = _fake_module_buffer()
    cls = make_rmr_buffer_class(mod.SimpleReplayBuffer, rho=0.1, lam=1.0)
    rb = cls(2, 100)
    rb.ptr = 100
    rb.observations = torch.arange(100.0).view(1, 100, 1).expand(2, 100, 1).contiguous()
    rb.next_observations = rb.observations + 0.5
    rb.actions = torch.zeros(2, 100, 1)
    obs, act, nxt = sample_one_step(rb, 32)
    assert obs.min() >= 90 and torch.equal(nxt, obs + 0.5)


# ---------------------------------------------------------------- preset 'report' (the paper's settings)


def _fasttd3_args(**kw):
    a = dict(num_envs=1024, num_updates=2, tau=0.1, weight_decay=0.1, critic_learning_rate=3e-4,
             actor_learning_rate=3e-4, critic_learning_rate_end=3e-4, actor_learning_rate_end=3e-4,
             use_grad_norm_clipping=False, policy_frequency=2, num_steps=8, buffer_size=10240, learning_starts=10)
    a.update(kw)
    return types.SimpleNamespace(**a)


def test_report_preset_sets_table2_and_isaaclab_reference():
    args, mh, rp = _fasttd3_args(), SACPPConfig(preset="report"), RepresentationConfig()
    apply_report_preset(args, mh, rp, ["x.py", "--sacppmh_preset", "report"])
    assert (mh.raw_dim, parse_dims(mh.head_dims), parse_dims(mh.actor_dims), mh.init) == (256, (256, 256), (256, 256),
                                                                                         "orthogonal")
    assert (mh.log_std_min, mh.log_std_max, mh.alpha_init, mh.target_entropy_per_dim) == (-20.0, 2.0, 1.0, -1.0)
    assert (args.tau, args.weight_decay, args.num_steps) == (0.005, 0.0, 3)
    assert args.buffer_size == 9766 and args.learning_starts == 98          # 10M / 100k transitions over 1024 envs
    assert rp.repr_delay == 2 and rp.fixed_encoder_update_freq == 500       # once / 250 vector steps at 2 updates
    assert mh.rep_target_period == 2


def test_report_preset_explicit_flags_win():
    args, mh, rp = _fasttd3_args(num_envs=4096, num_updates=4, tau=0.01), SACPPConfig(preset="report", alpha_init=0.01), RepresentationConfig()
    apply_report_preset(args, mh, rp, ["x.py", "--tau", "0.01", "--sacppmh_alpha_init=0.01"])
    assert args.tau == 0.01 and mh.alpha_init == 0.01
    assert rp.repr_delay == 4 and args.buffer_size == 2442


def test_report_widths_param_count_is_flashsac_sized_not_fasttd3_sized():
    n_obs, n_act = 69, 19                                                    # Flat-H1
    rep = MHCritic(n_obs, n_act, 128, 1024, raw_dim=256, head_dims=(256, 256), init="orthogonal")
    big = MHCritic(n_obs, n_act, 128, 1024)
    n_rep, n_big = (sum(p.numel() for p in m.parameters()) for m in (rep, big))
    assert 2.0e6 < n_rep < 2.6e6                                             # ~10 x 0.22M + raw projection
    assert n_big / n_rep > 8
    shapes = [tuple(layer.weight.shape) for layer in rep.hidden] + [tuple(rep.out.weight.shape)]
    assert shapes == [(10, 512, 256), (10, 256, 256), (10, 256, 101)]
    w = rep.hidden[1].weight[3]                                              # orthogonal per head
    assert torch.allclose(w.T @ w, torch.eye(256), atol=1e-4)
    logits = rep(torch.randn(8, n_obs), torch.randn(8, n_act), torch.randn(8, 128), torch.randn(8, 128))
    assert logits.shape == (10, 8, 101)
    p = torch.softmax(logits, -1)
    assert (p.max(-1).values < 0.05).all()                                  # near-uniform start (gain 0.01)


def test_report_actor_shapes_bounds_and_log_prob():
    actor = ReportActor(69, 19, dims=(256, 256))
    assert [tuple(m.weight.shape) for m in actor.modules() if isinstance(m, torch.nn.Linear)] == [
        (256, 69), (256, 256), (19, 256), (19, 256)]
    obs = torch.randn(64, 69)
    a, logp = actor.sample(obs)
    assert a.shape == (64, 19) and logp.shape == (64,) and (a.abs() < 1).all() and torch.isfinite(logp).all()
    assert actor.explore(obs, deterministic=True).shape == (64, 19)
    _, log_std = actor.dist_params(obs * 1e3)
    assert log_std.min() >= -20.0 and log_std.max() <= 2.0
    # log pi matches torch's TransformedDistribution for the tanh-Gaussian
    mean, log_std = actor.dist_params(obs)
    d = torch.distributions.TransformedDistribution(torch.distributions.Normal(mean, log_std.exp()),
                                                    [torch.distributions.TanhTransform(cache_size=1)])
    torch.manual_seed(0)
    a, logp = actor.sample(obs)
    assert torch.allclose(logp, d.log_prob(a.clamp(-1 + 1e-6, 1 - 1e-6)).sum(-1), atol=5e-2)


def test_parse_dims_accepts_x_as_separator_for_job_lines():
    assert parse_dims("256,256") == (256, 256)            # unchanged
    assert parse_dims("1024x512x256") == (1024, 512, 256)  # comma-free form for sbatch --export job lines
    assert parse_dims("1024,512x256") == (1024, 512, 256)
    assert parse_dims("") == ()
    with pytest.raises(ValueError):
        parse_dims("0x256")


# ---------------------------------------------------------------- config/sacpp_report.yaml mirrors the Python preset
def test_report_yaml_snapshot_matches_apply_report_preset():
    yaml = pytest.importorskip("yaml")
    import pathlib

    snap = yaml.safe_load((pathlib.Path(__file__).resolve().parents[1] / "sacpp" / "config" / "sacpp_report.yaml")
                          .read_text())
    for num_envs, num_updates in ((1024, 2), (4096, 4)):
        args = _fasttd3_args(num_envs=num_envs, num_updates=num_updates)
        mh, rp = SACPPConfig(preset="report"), RepresentationConfig()
        applied = apply_report_preset(args, mh, rp, ["x.py", "--sacppmh_preset", "report"])
        env = {"num_envs": num_envs, "num_updates": num_updates, "ceil": math.ceil}
        expect = {}
        for section, prefix in (("sacppmh", "sacppmh_"), ("fasttd3", ""), ("td3r", "td3r_")):
            for name, value in snap[section].items():
                expect[prefix + name] = eval(value, env) if isinstance(value, str) and "(" in value or value == "num_updates" else value
        assert applied == expect


# ---------------------------------------------------------------- preset 'sacpp' (the current SAC++, the default)
def test_sacpp_preset_is_the_default_and_applies_the_current_base_over_the_report():
    assert SACPPConfig().preset == "sacpp"
    args, mh, rp = _fasttd3_args(num_envs=4096, num_updates=4), SACPPConfig(), RepresentationConfig()
    applied = apply_preset(args, mh, rp, ["x.py"])
    report = apply_report_preset(_fasttd3_args(num_envs=4096, num_updates=4), SACPPConfig(preset="report"),
                                 RepresentationConfig(), ["x.py"])
    assert set(report) <= set(applied)
    assert (mh.num_critics, mh.shared_layers, mh.actor_critic_wgrad, mh.target_fp32, mh.sale) == (5, 1, 0, 0, 0)
    assert (mh.noise_repeat_mu, mh.noise_repeat_max) == (2.0, 16)
    assert (mh.raw_dim, mh.head_dims, mh.actor_dims) == (1024, "1024x512x256", "512x256x128")
    assert mh.alpha_init == 0.01 and mh.target_entropy_per_dim == pytest.approx(0.2149657288787366) and mh.uboc_scale == 0.0
    assert (args.gamma, args.num_steps, args.tau, args.policy_frequency) == (0.97, 8, 0.005, 2)
    assert mh.init == "orthogonal" and mh.log_std_min == -20.0          # from the report preset underneath
    assert args.buffer_size == math.ceil(10_000_000 / 4096) and args.learning_starts == math.ceil(100_000 / 4096)


def test_sacpp_preset_explicit_flags_win():
    args, mh, rp = _fasttd3_args(num_envs=4096, num_updates=4, gamma=0.99), SACPPConfig(num_critics=1, uboc_scale=0.0), \
        RepresentationConfig()
    applied = apply_sacpp_preset(args, mh, rp, ["x.py", "--gamma", "0.99", "--sacppmh_num_critics", "1",
                                                "--sacppmh_uboc_scale", "0"])
    assert mh.num_critics == 1 and args.gamma == 0.99
    assert "sacppmh_num_critics" not in applied and "gamma" not in applied and applied["sacppmh_shared_layers"] == 1


def test_sacpp_yaml_snapshot_matches_the_python_preset():
    yaml = pytest.importorskip("yaml")
    import pathlib

    snap = yaml.safe_load((pathlib.Path(__file__).resolve().parents[1] / "sacpp" / "config" / "sacpp.yaml").read_text())
    got = {(owner, name): value for owner, name, value in SACPP_PRESET}
    want = {(owner, name): value for owner in ("sacppmh", "fasttd3") for name, value in snap[owner].items()}
    assert got.keys() == want.keys()
    for key, value in want.items():
        assert got[key] == pytest.approx(value) if isinstance(value, float) else got[key] == value, key


def test_train_entry_pops_algo():
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location("sacpp_train", pathlib.Path(__file__).resolve().parents[1] / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    assert train.pop_algo(["t.py", "--algo", "td3pp", "--seed", "1"]) == ("td3pp", ["t.py", "--seed", "1"])
    assert train.pop_algo(["t.py", "--seed", "1", "--algo=sacpp"]) == ("sacpp", ["t.py", "--seed", "1"])
    with pytest.raises(SystemExit):
        train.pop_algo(["t.py", "--seed", "1"])


def test_compile_cache_resolve_load_and_validate(tmp_path, monkeypatch):
    """--sacppmh_compile_cache: names resolve in $SACPP_COMPILE_CACHE_DIR, and a missing or broken file never stops a run."""
    from sacpp.utils import compile_cache

    monkeypatch.setenv("SACPP_COMPILE_CACHE_DIR", str(tmp_path))
    assert compile_cache.resolve("") == ""
    assert compile_cache.resolve("/abs/x.mc") == "/abs/x.mc"
    assert compile_cache.resolve("x.mc") == str(tmp_path / "x.mc")
    assert compile_cache.load("") is False
    assert compile_cache.load(str(tmp_path / "missing.mc")) is False
    (tmp_path / "broken.mc").write_bytes(b"not a cache")
    assert compile_cache.load(str(tmp_path / "broken.mc")) is False
    compile_cache.save(str(tmp_path / "broken.mc"))   # an existing file is never replaced
    assert (tmp_path / "broken.mc").read_bytes() == b"not a cache"

    def fail():
        raise RuntimeError("no artifacts")
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", fail)
    compile_cache.save(str(tmp_path / "new.mc"))      # a failing save is reported, not raised
    assert list(tmp_path.glob("new.mc*")) == []
    info = types.SimpleNamespace(inductor_artifacts=["g"], autotune_artifacts=[])
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: (b"cache", info))
    compile_cache.save(str(tmp_path / "sub" / "new.mc"))
    assert (tmp_path / "sub" / "new.mc").read_bytes() == b"cache" and list((tmp_path / "sub").iterdir()) == [
        tmp_path / "sub" / "new.mc"]
    assert SACPPConfig(compile_cache="fast_g1.mc").validate().compile_cache == "fast_g1.mc"
    with pytest.raises(ValueError):
        SACPPConfig(compile_cache="fast_g1.bin").validate()
