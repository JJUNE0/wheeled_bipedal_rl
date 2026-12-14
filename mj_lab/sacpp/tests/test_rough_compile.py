"""--sacppmh_obsnorm_persistent_reductions: the Rough torch.compile workaround (core/trainer.py, SACPPConfig).

torch 2.7 / Triton 3.3 fail to compile the fused mean/var kernel of FastTD3's EmpiricalNormalization at Rough-G1's /
Rough-H1's observation sizes (310 / 256) in Triton's RemoveLayoutConversions pass. Compiling only the normalisers with
inductor's Triton persistent reductions off avoids it (split_reductions off also does, but is ~10x slower on the
32768-row batch normalisation). The GPU test is skipped without CUDA."""
import pytest

from sacpp.algorithms.sacpp import SACPPConfig


def test_flag_is_zero_or_one():
    assert SACPPConfig().obsnorm_persistent_reductions == 1          # default = today's compile, Flat bit-identical
    SACPPConfig(obsnorm_persistent_reductions=0).validate()
    with pytest.raises(ValueError):
        SACPPConfig(obsnorm_persistent_reductions=2).validate()


@pytest.mark.parametrize("dim", [310, 256, 123])
def test_normaliser_compiles_at_rough_sizes_with_the_workaround(dim):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA (Triton)")
    from sacpp.utils.normalization import EmpiricalNormalization
    import torch._inductor.config as ic
    torch._dynamo.reset()
    n = EmpiricalNormalization(shape=dim, device="cuda")
    ref = EmpiricalNormalization(shape=dim, device="cuda")
    f = torch.compile(n.forward, options={"triton.persistent_reductions": False})
    g = torch.Generator(device="cuda").manual_seed(0)
    for rows in (4096, 32768, 4096):                            # rollout batch and update batch, as in the trainer
        x = torch.randn(rows, dim, device="cuda", generator=g)
        y, yr = f(x), ref(x)
    assert torch.allclose(y, yr, atol=1e-5) and torch.allclose(n._var, ref._var, atol=1e-5)
    assert ic.triton.persistent_reductions                                   # the option did not leak into the global config
