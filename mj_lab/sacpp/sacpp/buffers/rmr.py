"""Recent-mixture replay (RMR; SAC++ technical report Sec. 3.5, co_gym/buffers/rmr_buffer.py) for FastTD3's
SimpleReplayBuffer.

RMR draws a fixed share of every batch from the newest rho fraction of replay and the rest uniformly from all stored
transitions:  with N draws, round(lambda * N) come from the newest n_r = max(1, floor(rho * high)) slots, the others
from [0, high), shuffled. p_RMR(i) = (1 - lambda_B) / high + lambda_B / n_r * 1{i recent}.

In FastTD3's buffer every env writes one transition per vector step into slot ptr % buffer_size, so slot ages are
shared by the envs and only the slot index is drawn — the same hook buffers/swd.py uses: during one sample() call
SimpleReplayBuffer's torch.randint(0, high, (n_env, B)) becomes RMR's draw over all n_env * B entries (the exact count is
over the whole vectorised batch; recent draws land on random envs). `high` is FastTD3's own bound (ptr - n + 1 before
the buffer is full in n-step mode, the full buffer after), so the recent window is its newest valid slots, wrapping at
the ring boundary once full. sample_one_step (buffers/one_step.py) uses rmr_slot_indices too, so the representation
minibatch is drawn the same way.
"""
from __future__ import annotations

import math
import sys

import torch

__all__ = ["make_rmr_buffer_class", "rmr_counts", "rmr_draw", "rmr_slot_indices", "rmr_window_start"]


def rmr_counts(n: int, high: int, rho: float, lam: float):
    """(recent window n_r, recent draws b_r) for n draws over `high` valid slots."""
    return max(1, math.floor(rho * high)), round(lam * n)


def rmr_window_start(high: int, n_r: int, ptr: int, buffer_size: int) -> int:
    """First slot of the recent window of n_r slots: the window is (start + j) % buffer_size, j < n_r, the newest valid
    slots (it wraps at the ring boundary once the buffer is full)."""
    end = ptr if ptr >= buffer_size else high       # one past the newest valid slot (mod buffer_size once full)
    return end - n_r


def rmr_draw(high: int, size: tuple, ptr: int, buffer_size: int, rho: float, lam: float, device=None):
    """(slot indices [size] in [0, buffer_size), recent mask [size]): round(lam * N) of the N = prod(size) entries from
    the newest max(1, floor(rho * high)) valid slots, the rest uniform over [0, high), at random positions; the mask
    marks the entries drawn from the window."""
    n = math.prod(size)
    n_r, b_r = rmr_counts(n, high, rho, lam)
    n_r = min(n_r, high)
    start = rmr_window_start(high, n_r, ptr, buffer_size)
    recent = (start + torch.randint(0, n_r, (b_r,), device=device)) % buffer_size
    uniform = torch.randint(0, high, (n - b_r,), device=device)
    perm = torch.randperm(n, device=device)
    return torch.cat((recent, uniform))[perm].reshape(size), (perm < b_r).reshape(size)


def rmr_slot_indices(high: int, size: tuple, ptr: int, buffer_size: int, rho: float, lam: float, device=None):
    """Slot indices [size] in [0, buffer_size): rmr_draw's draw without the mask."""
    return rmr_draw(high, size, ptr, buffer_size, rho, lam, device)[0]


class _RMRTorch:
    """`torch` for the replay module (buffers/replay.py) during one RMR sample() call: randint(0, high, (n_env, B)) is RMR's draw."""

    def __init__(self, rb):
        self._rb = rb

    def __getattr__(self, name):
        return getattr(torch, name)

    def randint(self, low, high, size, device=None, **kw):
        if low != 0 or len(size) != 2:
            return torch.randint(low, high, size, device=device, **kw)
        return self._rb.rmr_slot_indices(int(high), tuple(size))


def make_rmr_buffer_class(base, rho: float = 0.125, lam: float = 0.45):
    """A subclass of FastTD3's SimpleReplayBuffer `base` sampling with RMR."""
    if not (0.0 < rho <= 1.0 and 0.0 <= lam <= 1.0):
        raise ValueError(f"need 0 < rho <= 1 and 0 <= lambda <= 1, got {rho}, {lam}")
    mod = sys.modules[base.__module__]

    class RMRReplayBuffer(base):
        rmr_rho = rho
        rmr_lambda = lam

        def rmr_slot_indices(self, high: int, size: tuple):
            return rmr_slot_indices(high, size, self.ptr, self.buffer_size, self.rmr_rho, self.rmr_lambda, self.device)

        @torch.no_grad()
        def sample(self, batch_size: int):
            real = mod.torch
            mod.torch = _RMRTorch(self)
            try:
                return super().sample(batch_size)
            finally:
                mod.torch = real

    RMRReplayBuffer.__name__ = RMRReplayBuffer.__qualname__ = f"RMR{base.__name__}"
    return RMRReplayBuffer
