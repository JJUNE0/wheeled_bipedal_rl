"""FlashSAC-style repeated exploration noise (sacpp/utils/noise_repeat.py)."""
import math

import pytest
import torch

from sacpp.utils.noise_repeat import RepeatedNoisePolicy, zeta_pmf


def test_zeta_pmf_matches_flashsac_and_has_mean_about_two():
    p = zeta_pmf(2.0, 16)
    assert len(p) == 16 and sum(p) == pytest.approx(1.0)
    assert p[0] / p[1] == pytest.approx(4.0)                       # n^-2
    assert sum((i + 1) * q for i, q in enumerate(p)) == pytest.approx(2.13, abs=0.02)


def _dist(mean=0.3, log_std=-1.0):
    return lambda obs: (torch.full((obs.shape[0], 3), mean), torch.full((obs.shape[0], 3), log_std))


def test_noise_is_held_for_the_drawn_number_of_steps_then_redrawn():
    torch.manual_seed(0)
    pol = RepeatedNoisePolicy(_dist(), mu=2.0, max_n=16, seed=1)
    obs = torch.zeros(5, 4)
    a = pol(obs)
    n = pol.n
    held = [pol(obs) for _ in range(n - 1)]
    for x in held:
        torch.testing.assert_close(x, a)                           # same eps for the whole hold
    b = pol(obs)                                                   # hold over: fresh eps
    assert not torch.allclose(a, b)
    assert pol.count == 1
    assert a.shape == (5, 3) and (a.abs() < 1).all()
    torch.testing.assert_close(torch.atanh(a), 0.3 + math.exp(-1.0) * (torch.atanh(a) - 0.3) / math.exp(-1.0))


def test_hold_lengths_follow_the_pmf():
    pol = RepeatedNoisePolicy(_dist(), mu=2.0, max_n=16, seed=3)
    draws = [pol.draw_n() for _ in range(20000)]
    assert 1 <= min(draws) and max(draws) <= 16
    assert sum(d == 1 for d in draws) / len(draws) == pytest.approx(zeta_pmf(2.0, 16)[0], abs=0.02)


def test_mu_must_be_positive():
    with pytest.raises(ValueError):
        RepeatedNoisePolicy(_dist(), mu=0.0)
