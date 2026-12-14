"""Host replay (--sacppmh_replay_obs_host 1, buffers/host_obs.py).

The host-mapped buffer must draw the same batches as the all-GPU buffer (same kernels on the same values), and the
training loop on the fake env must give the same metrics and checkpoints with the flag on. Both need CUDA."""
import pathlib
import sys

import pytest
import torch

pytest.importorskip("tensordict")

from sacpp.buffers.host_obs import make_host_obs_buffer_class  # noqa: E402
from sacpp.buffers.replay import SimpleReplayBuffer  # noqa: E402
from sacpp.buffers.rmr import make_rmr_buffer_class  # noqa: E402

HARNESS = pathlib.Path(__file__).resolve().parent / "harness"
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (host-mapped memory)")


def _fill(rb, n_env, n_obs, n_act, steps, gen, asym=False):
    from tensordict import TensorDict

    for _ in range(steps):
        o = torch.randn(n_env, n_obs, generator=gen).cuda()
        no = torch.randn(n_env, n_obs, generator=gen).cuda()
        td = TensorDict({"observations": o, "actions": torch.randn(n_env, n_act, generator=gen).cuda(),
                         "next": {"observations": no, "rewards": torch.randn(n_env, generator=gen).cuda(),
                                  "dones": (torch.rand(n_env, generator=gen) < 0.05).long().cuda(),
                                  "truncations": (torch.rand(n_env, generator=gen) < 0.02).long().cuda()}},
                        batch_size=(n_env,), device="cuda")
        if asym:
            td["critic_observations"] = torch.cat([o, o[:, :3]], 1)
            td["next"]["critic_observations"] = torch.cat([no, no[:, :3]], 1)
        rb.extend(td)


@CUDA
@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("rmr", [False, True])
def test_host_buffer_draws_the_same_batches(asym, rmr):
    base = make_rmr_buffer_class(SimpleReplayBuffer, 0.125, 0.45) if rmr else SimpleReplayBuffer
    host = make_host_obs_buffer_class(base)
    n_env, n_obs, n_act, size = 8, 11, 4, 40
    kw = dict(n_env=n_env, buffer_size=size, n_obs=n_obs, n_act=n_act, n_critic_obs=n_obs + 3, asymmetric_obs=asym,
              playground_mode=False, n_steps=3, gamma=0.97, device=torch.device("cuda"))
    a, b = base(**kw), host(**kw)
    assert b.observations.device.type == "cuda" and b.observations._host_storage.is_pinned()
    assert not hasattr(b.actions, "_host_storage") and not hasattr(a.observations, "_host_storage")
    assert b.host_obs_bytes == n_env * size * 4 * (2 * n_obs + (2 * (n_obs + 3) if asym else 0))
    for rb in (a, b):
        _fill(rb, n_env, n_obs, n_act, 57, torch.Generator().manual_seed(1), asym)   # wraps the ring once
    for k in range(5):
        torch.manual_seed(k)
        da = a.sample(6)
        torch.manual_seed(k)
        db = b.sample(6)
        for key in da.keys(include_nested=True, leaves_only=True):
            assert torch.equal(da[key], db[key]), key
    # the host copy holds what the GPU view wrote
    assert torch.equal(b.observations.cpu(), b.observations._host_storage)


@CUDA
def test_training_on_cuda_with_host_replay(tmp_path):
    """The fake-env training loop on CUDA: --sacppmh_replay_obs_host 1 gives the same metrics and final checkpoint."""
    pytest.importorskip("tyro")
    sys.path.insert(0, str(HARNESS))
    sys.path.insert(0, str(HARNESS.parent))
    from compare import compare
    from test_trainer import ALGOS, SMALL, _run

    small = [x for x in SMALL if x != "--no_cuda"]
    a = _run(tmp_path / "a", *ALGOS["sacpp"], *small)
    a2 = _run(tmp_path / "a2", *ALGOS["sacpp"], *small)
    b = _run(tmp_path / "b", *ALGOS["sacpp"], "--sacppmh_replay_obs_host", "1", *small)
    assert (b / "metrics.csv").exists() and list((b / "models").glob("*_final.pt"))
    if compare(str(a), str(a2)):
        # cuBLAS / atomics: two identical CUDA runs already differ, so only completion is checked here; the draws
        # themselves are checked bit for bit by test_host_buffer_draws_the_same_batches
        pytest.xfail("the fake-env run is not deterministic on this GPU; the host run completed")
    assert compare(str(a), str(b)) == []
