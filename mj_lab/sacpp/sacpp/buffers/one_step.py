"""One-step (s, a, s') minibatches from FastTD3's n-step SimpleReplayBuffer, for the representation loss (the n-step
sample's next observation is s_{t+n}, the representation needs s_{t+1}) and the CAPS variant."""
from __future__ import annotations

import torch

__all__ = ["sample_one_step"]


@torch.no_grad()
def sample_one_step(rb, batch_size: int, critic: bool = False):
    """(obs, actions, next_obs) of n_env * batch_size drawn ONE-STEP transitions of FastTD3's SimpleReplayBuffer
    (stored next obs = the true next obs, terminal obs included), drawn with the buffer's own slot sampler (RMR or
    SWD when the buffer has one, else uniform). critic=True reads the stored critic observations (asymmetric envs,
    not playground mode)."""
    if critic and getattr(rb, "playground_mode", False):
        raise ValueError("sample_one_step: playground-mode critic observations are not supported")
    o, no = (rb.critic_observations, rb.next_critic_observations) if critic else (rb.observations, rb.next_observations)
    n_env, n_obs = o.shape[0], o.shape[-1]
    high = min(rb.buffer_size, rb.ptr)
    if hasattr(rb, "swd_slot_indices"):   # Sample Weight Decay replay (buffers/swd.py): the same age bias
        idx = rb.swd_slot_indices(high, (n_env, batch_size))
    elif hasattr(rb, "rmr_slot_indices"):   # recent-mixture replay (buffers/rmr.py): the same recent share
        idx = rb.rmr_slot_indices(high, (n_env, batch_size))
    else:
        idx = torch.randint(0, high, (n_env, batch_size), device=o.device)
    oi = idx.unsqueeze(-1).expand(-1, -1, n_obs)
    ai = idx.unsqueeze(-1).expand(-1, -1, rb.actions.shape[-1])
    obs = torch.gather(o, 1, oi).reshape(n_env * batch_size, n_obs)
    nxt = torch.gather(no, 1, oi).reshape(n_env * batch_size, n_obs)
    act = torch.gather(rb.actions, 1, ai).reshape(n_env * batch_size, -1)
    return obs, act, nxt
