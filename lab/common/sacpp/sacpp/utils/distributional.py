"""Distributional (C51) maths of the multi-head critic, shared by SAC++ and TD3++ (co_gym utils/distributional.py and
utils/uboc.py).

  c51_projection     the categorical TD target: a next distribution's atoms moved to r + bootstrap * discount *
                     (z - shift), projected back onto the fixed support
  beta_k             UBOC's beta_K = 1 / (sqrt(pi) c4(K)) (~0.58 at K = 10)
  uboc_target        UBOC's shifted mixture: the mixture of the K target heads, every atom shifted by beta_K * S
                     (S = std of the heads' expected next values) plus the entropy term, projected
  multihead_ce_loss  cross-entropy of every head to that one target, averaged over batch and heads
  head_value         the value the actor maximises from the heads' expected values (head 0, mean, or mean - beta*std)
  categorical_std    diagnostic: the mean std of categorical distributions on the support (the spread WITHIN a head;
                     head_q_std is the spread ACROSS heads)

Probabilities, the head std and the projection are fp32 (bf16 rounding of Q would collapse the head std).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

__all__ = ["beta_k", "c51_projection", "categorical_std", "head_value", "multihead_ce_loss", "uboc_target"]


def beta_k(k: int) -> float:
    """UBOC's beta_K = 1 / (sqrt(pi) * c4(K)), c4(K) = sqrt(2 / (K - 1)) * Gamma(K / 2) / Gamma((K - 1) / 2)
    (co_gym/utils/uboc.py compute_uboc_alpha)."""
    if k < 2:
        raise ValueError("K must be >= 2")
    log_c4 = 0.5 * math.log(2.0 / (k - 1.0)) + math.lgamma(k / 2.0) - math.lgamma((k - 1.0) / 2.0)
    return 1.0 / (math.sqrt(math.pi) * math.exp(log_c4))


def head_std(values):
    """std over the head axis 0 (correction 1), [B]; zeros at K = 1, where there is no spread (K = 1 runs only
    with uboc_scale 0, so beta * S is 0 either way; without this the K = 1 std is NaN and 0 * NaN poisons the target)."""
    if values.shape[0] < 2:
        return torch.zeros_like(values[0])
    return values.std(dim=0, correction=1)


def c51_projection(next_logits, rewards, bootstrap, discount, alpha_logp, q_support, v_min: float, v_max: float,
                   next_dist=None):
    """Categorical TD target for one critic: the distribution softmax(next_logits [B, bins]) projected from atoms
    r + bootstrap * discount * (z - alpha_logp) onto the support (FastTD3's projection maths with a per-sample atom
    shift; clamp to [v_min, v_max]). next_dist [B, bins] (probabilities) replaces softmax(next_logits)."""
    num_atoms = next_logits.shape[1]
    delta_z = (v_max - v_min) / (num_atoms - 1)
    batch_size = rewards.shape[0]
    atoms = q_support.unsqueeze(0) - alpha_logp.unsqueeze(1)
    target_z = (rewards.unsqueeze(1) + bootstrap.unsqueeze(1) * discount.unsqueeze(1) * atoms).clamp(v_min, v_max)
    b = (target_z - v_min) / delta_z
    l = torch.floor(b).long()
    u = torch.ceil(b).long()
    is_int = l == u
    l_mask = is_int & (l > 0)
    u_mask = is_int & (l == 0)
    l = torch.where(l_mask, l - 1, l)
    u = torch.where(u_mask, u + 1, u)
    next_dist = F.softmax(next_logits.float(), dim=1) if next_dist is None else next_dist.float()
    proj = torch.zeros_like(next_dist)
    offset = (torch.arange(batch_size, device=next_logits.device) * num_atoms).unsqueeze(1).expand(batch_size, num_atoms)
    proj.view(-1).index_add_(0, (l + offset).view(-1), (next_dist * (u.float() - b)).view(-1))
    proj.view(-1).index_add_(0, (u + offset).view(-1), (next_dist * (b - l.float())).view(-1))
    return proj


@torch.no_grad()
def uboc_target(t_logits, rewards, bootstrap, discount, alpha_logp, q_support, beta: float):
    """UBOC shifted-mixture C51 target [B, M] from the target heads' next logits t_logits [K, B, M]: the mixture
    mean_k softmax(t_logits_k) with every atom moved to r + bootstrap * discount * (z - beta * S - alpha log pi'),
    S = std_k(E_k[z]) (correction 1), projected onto the support. alpha_logp is zero for TD3++. Returns
    (target, stats): head_q_std (batch mean of S), q_next_mean (mixture mean), target_outside_mass (mixture mass whose
    shifted atom falls outside the support before the clip), all fp32."""
    probs = torch.softmax(t_logits.float(), dim=-1)
    q_support = q_support.float()
    values = (probs * q_support).sum(-1)                                        # [K, B]
    sigma = head_std(values)                                     # [B]
    mixture = probs.mean(0)                                                     # [B, M]
    shift = alpha_logp.float() + beta * sigma
    v_min, v_max = float(q_support[0]), float(q_support[-1])
    atoms = (rewards.float().unsqueeze(1) + bootstrap.float().unsqueeze(1) * discount.float().unsqueeze(1)
             * (q_support.unsqueeze(0) - shift.unsqueeze(1)))
    outside = (mixture * ((atoms < v_min) | (atoms > v_max)).float()).sum(-1).mean()
    proj = c51_projection(t_logits[0], rewards.float(), bootstrap.float(), discount.float(), shift, q_support,
                          v_min, v_max, next_dist=mixture)
    stats = {"head_q_std": sigma.mean(), "q_next_mean": (mixture * q_support).sum(-1), "target_outside_mass": outside}
    return proj, stats


def multihead_ce_loss(logits, target):
    """Cross-entropy of every head to the shared target, averaged over batch and heads: logits [K, B, M], target [B, M].
    Also returns the batch-and-head mean probability of the lowest / highest atom (support saturation)."""
    logp = F.log_softmax(logits.float(), dim=-1)
    loss = -(target.float().unsqueeze(0) * logp).sum(-1).mean()
    with torch.no_grad():
        p = logp.exp()
        edges = (p[..., 0].mean(), p[..., -1].mean())
    return loss, edges


@torch.no_grad()
def categorical_std(probs, q_support):
    """Diagnostic: the std of every categorical distribution probs [..., M] on the support, averaged (fp32)."""
    p, z = probs.float(), q_support.float()
    mean = (p * z).sum(-1)
    return ((p * z * z).sum(-1) - mean * mean).clamp_min(0.0).sqrt().mean()


def head_value(q_pi, mode: str, beta: float):
    """[B] value the actor maximises from the heads' expected values q_pi [K, B]: head 0 ('first'), the head mean
    ('mean'), or mean - beta * std ('corrected')."""
    if mode == "first":
        return q_pi[0]
    if mode == "mean":
        return q_pi.mean(0)
    return q_pi.mean(0) - beta * head_std(q_pi)
