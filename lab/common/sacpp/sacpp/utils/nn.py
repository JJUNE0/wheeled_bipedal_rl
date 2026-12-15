"""Small network helpers shared by the critic and the representation."""
from __future__ import annotations

import torch

__all__ = ["avg_l1_norm", "soft_update"]


def avg_l1_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """TD7's AvgL1Norm: x / mean(|x|) over the last dimension."""
    return x / (x.abs().mean(dim=-1, keepdim=True) + eps)


@torch.no_grad()
def soft_update(src, tgt, tau: float):
    """Polyak update tgt <- (1 - tau) * tgt + tau * src, in place (parameter storage stays put for CUDA graphs)."""
    src_ps = [p.data for p in src.parameters()]
    tgt_ps = [p.data for p in tgt.parameters()]

    torch._foreach_mul_(tgt_ps, 1.0 - tau)
    torch._foreach_add_(tgt_ps, src_ps, alpha=tau)
