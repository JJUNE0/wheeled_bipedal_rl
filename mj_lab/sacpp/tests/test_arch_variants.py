"""SAC++'s switches: the shared critic trunk (--sacppmh_shared_layers), TD3++'s refusal of SAC++-only switches, the
representation's target rate (--td3r_target_tau) and the phase profiler (--sacppmh_profile_steps)."""
import pytest
import torch

from sacpp.algorithms.sacpp import SACPPConfig, split_sacpp_argv
from sacpp.utils.profile import PhaseTimer


def _inputs(b=8, n_obs=5, n_act=2, latent=4):
    g = torch.Generator().manual_seed(1)
    return (torch.randn(b, n_obs, generator=g), torch.rand(b, n_act, generator=g) * 2 - 1,
            torch.randn(b, latent, generator=g), torch.randn(b, latent, generator=g))


def test_phase_timer_window(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_OUT", str(tmp_path))
    t = PhaseTimer(steps=3, learning_starts=2, warmup=1, cuda=False)
    seen = []
    for step in range(10):
        t.step(step)
        with t.phase("work"):
            seen.append(t.active)
    assert seen == [False] * 4 + [True] * 3 + [False] * 3     # steps 4, 5, 6
    assert (tmp_path / "profile.json").exists() and not t.enabled
    off = PhaseTimer(steps=0, learning_starts=0)
    off.step(5)
    with off.phase("x"):
        pass
    assert not off.totals


def test_shared_trunk_variant_of_the_mlp_critic():
    from sacpp.networks.multihead import MHCritic

    def make(shared):
        torch.manual_seed(0)
        return MHCritic(5, 2, 4, 16, num_critics=3, num_atoms=11, raw_dim=8, head_dims=(12, 6), init="orthogonal",
                        shared_layers=shared)

    plain, shared = make(0), make(1)
    assert len(plain.shared) == 0 and [k for k in plain.state_dict()] == [k for k in MHCritic(
        5, 2, 4, 16, num_critics=3, num_atoms=11, raw_dim=8, head_dims=(12, 6)).state_dict()]
    assert shared.shared[0].weight.shape == (12, 16) and shared.hidden[0].weight.shape == (3, 12, 6)
    logits = shared(*_inputs())
    assert logits.shape == (3, 8, 11) and not torch.allclose(logits[0], logits[1])
    with pytest.raises(ValueError, match="shared_layers"):
        make(2)
    cfg, _ = split_sacpp_argv(["--sacppmh_shared_layers", "1"])
    assert cfg.shared_layers == 1 and SACPPConfig().shared_layers == 0


def test_td3pp_refuses_sacpp_only_variants():
    from sacpp.algorithms.td3pp import TD3PP

    TD3PP.resolve_settings(None, SACPPConfig(), None, [])          # defaults: fine
    for bad in (dict(sale=0), dict(actor_first=1), dict(target_fp32=0), dict(shared_layers=1), dict(noise_repeat_mu=2.0),
                dict(independent_critics=1)):
        with pytest.raises(ValueError, match="TD3\\+\\+ does not implement"):
            TD3PP.resolve_settings(None, SACPPConfig(**bad), None, [])


def test_representation_target_rate_flag():
    from sacpp.networks.representation import RepresentationConfig, split_representation_argv

    assert RepresentationConfig().target_tau < 0                      # default: follow the critic's --tau
    cfg, rest = split_representation_argv(["--td3r_target_tau", "0.1", "--seed", "1"])
    assert cfg.target_tau == 0.1 and rest == ["--seed", "1"]
    with pytest.raises(ValueError, match="target_tau"):
        RepresentationConfig(target_tau=1.5).validate()


def test_independent_critics_ablation():
    """--sacppmh_independent_critics (RAL-SACPP A63): each critic is a full MLP of its own, raw projection included."""
    from sacpp.networks.multihead import MHCritic
    from sacpp.utils.nn import avg_l1_norm

    torch.manual_seed(0)
    ind = MHCritic(5, 2, 4, 16, num_critics=3, num_atoms=11, raw_dim=8, head_dims=(12, 6), init="orthogonal",
                   independent_critics=True)
    shared = MHCritic(5, 2, 4, 16, num_critics=3, num_atoms=11, raw_dim=8, head_dims=(12, 6), init="orthogonal")
    assert ind.raw_projection.weight.shape == (3, 7, 8) and len(ind.shared) == 0
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(ind) - n(shared) == 2 * (7 * 8 + 8)                  # K-1 extra projections
    obs, act, z_s, z_sa = _inputs()
    logits = ind(obs, act, z_s, z_sa)
    assert logits.shape == (3, 8, 11)
    for k in range(3):                                             # critic k by hand: its own projection and layers
        x = avg_l1_norm(torch.cat((obs, act), -1) @ ind.raw_projection.weight[k] + ind.raw_projection.bias[k])
        x = torch.cat((x, z_s, z_sa), -1)
        for layer in ind.hidden:
            x = torch.relu(x @ layer.weight[k] + layer.bias[k])
        torch.testing.assert_close(logits[k], x @ ind.out.weight[k] + ind.out.bias[k])
    with pytest.raises(ValueError, match="shared_layers"):
        MHCritic(5, 2, 4, 16, num_critics=3, raw_dim=8, head_dims=(12, 6), shared_layers=1, independent_critics=True)
    with pytest.raises(ValueError, match="independent_critics"):
        SACPPConfig(independent_critics=1, shared_layers=1).validate()
    SACPPConfig(independent_critics=1, shared_layers=0).validate()
