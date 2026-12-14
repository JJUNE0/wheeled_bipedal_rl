"""Host replay (--sacppmh_replay_obs_host 1, RAL-SACPP A85-A90): keep the replay's observation arrays in host RAM that
the GPU reads directly.

SimpleReplayBuffer (buffers/replay.py) preallocates every array on the GPU. On G1 parkour (obs 310, act 37)
the observation and next-observation arrays are ~94% of the 2648 B a transition costs, so a 10M replay needs 26.5 GB of
VRAM and does not fit a 24 GB card.

This subclass puts only those arrays (and the stored critic observations of asymmetric envs) into page-locked host
memory allocated by PyTorch's pinned allocator (cudaHostAlloc). Under CUDA's unified virtual addressing a pinned host
allocation is mapped into the device address space at the same address, so a CUDA tensor can alias it (zero copy,
through __cuda_array_interface__). Every kernel the buffer's extend() and sample() launch (index writes, torch.gather)
then reads and writes those bytes over PCIe instead of HBM. The arithmetic and the random draws are the same kernels
on the same values: a run with the flag on draws the same batches as the run without it (tests/test_host_obs.py).
Actions, rewards and the done/truncation flags stay on the GPU, so the n-step logic (including its temporary
truncation write in sample()) and RMR run unchanged.

The swap happens only inside __init__: the buffer allocates its arrays with module-level torch.zeros, and the hook
replaces exactly the observation-shaped float allocations, in the buffer's allocation order, with mapped tensors.
"""
from __future__ import annotations

import sys

import torch

__all__ = ["host_mapped_zeros", "make_host_obs_buffer_class"]


class _CudaArrayView:
    """__cuda_array_interface__ (v3) of a pinned host tensor: the device address equals the host address under UVA."""

    _TYPESTR = {torch.float32: "<f4", torch.float16: "<f2", torch.int64: "<i8", torch.int32: "<i4"}

    def __init__(self, host: torch.Tensor):
        self.__cuda_array_interface__ = {
            "shape": tuple(host.shape), "typestr": self._TYPESTR[host.dtype], "data": (host.data_ptr(), False),
            "version": 3, "strides": None,
        }


def host_mapped_zeros(shape, dtype=torch.float32, device="cuda"):
    """A zero CUDA tensor of `shape` whose storage is page-locked host memory (the pinned host tensor is kept alive as
    the returned tensor's `_host_storage` attribute)."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"host-mapped replay needs a CUDA device, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if not torch.cuda.get_device_properties(device).major >= 2:   # UVA: every 64-bit Linux CUDA device since Fermi
        raise RuntimeError("host-mapped replay needs unified virtual addressing")
    host = torch.zeros(shape, dtype=dtype, pin_memory=True)
    with torch.cuda.device(device):
        dev = torch.as_tensor(_CudaArrayView(host), device=device)
    if dev.data_ptr() != host.data_ptr() or dev.device != device:
        raise RuntimeError("host-mapped replay: the CUDA view does not alias the pinned allocation")
    dev._host_storage = host
    return dev


class _HostObsTorch:
    """`torch` for buffers/replay.py inside SimpleReplayBuffer.__init__: observation-shaped float zeros are host-mapped.

    SimpleReplayBuffer allocates, in order: observations, actions, rewards, dones, truncations, next_observations,
    then (asymmetric) critic / privileged observations and their next. The 3-D float allocations are therefore
    [obs, act, next_obs, (critic, next_critic)]; every one but the second (actions) is mapped, and each must have the
    observation width the buffer was built with (checked, so an upstream change fails loudly)."""

    def __init__(self, obs_dims):
        self._obs_dims = list(obs_dims)   # expected last dims of the mapped arrays, in order
        self._n3 = 0
        self.mapped = []

    def __getattr__(self, name):
        return getattr(torch, name)

    def zeros(self, shape, device=None, dtype=torch.float, **kw):
        if len(shape) == 3 and dtype in (torch.float, torch.float32):
            k = self._n3
            self._n3 += 1
            if k != 1:   # 1 = actions
                want = self._obs_dims.pop(0) if self._obs_dims else None
                if want is None or shape[-1] != want:
                    raise RuntimeError(f"host-mapped replay: unexpected replay allocation {tuple(shape)} (expected "
                                       f"last dim {want}); the buffer's allocation order changed")
                t = host_mapped_zeros(shape, dtype=torch.float32, device=device)
                self.mapped.append(t)
                return t
        return torch.zeros(shape, device=device, dtype=dtype, **kw)


def make_host_obs_buffer_class(base):
    """A subclass of SimpleReplayBuffer class `base` (or its RMR subclass) whose observation
    arrays live in host-mapped memory."""
    mod = sys.modules[[c for c in base.__mro__ if c.__name__ == "SimpleReplayBuffer"][0].__module__]

    class HostObsReplayBuffer(base):
        def __init__(self, *args, **kwargs):
            n_obs = kwargs["n_obs"]
            n_critic_obs = kwargs.get("n_critic_obs", n_obs)
            asym = kwargs.get("asymmetric_obs", False)
            playground = kwargs.get("playground_mode", False) and asym
            dims = [n_obs, n_obs]
            if asym:
                dims += [n_critic_obs - n_obs] * 2 if playground else [n_critic_obs] * 2
            hook = _HostObsTorch(dims)
            real = mod.torch
            mod.torch = hook
            try:
                super().__init__(*args, **kwargs)
            finally:
                mod.torch = real
            if hook._obs_dims:
                raise RuntimeError(f"host-mapped replay: {len(hook._obs_dims)} observation arrays were not allocated")
            self._host_obs = hook.mapped   # keeps the pinned allocations alive with the buffer
            self.host_obs_bytes = sum(t.numel() * t.element_size() for t in hook.mapped)

    HostObsReplayBuffer.__name__ = HostObsReplayBuffer.__qualname__ = f"HostObs{base.__name__}"
    return HostObsReplayBuffer
