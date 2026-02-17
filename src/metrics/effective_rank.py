"""Effective rank (entropy) and spectral tail for singular values."""

from __future__ import annotations

import torch


def effective_rank(svals: torch.Tensor, eps: float = 1e-10) -> float:
    """Effective rank = exp(-sum p_i log p_i), p_i = s_i / sum(s).

    svals: 1D tensor of singular values (e.g. from SVD of Delta W).
    """
    if svals.numel() == 0:
        return 0.0
    s = svals.float().clamp(min=eps)
    total = s.sum()
    if total <= 0:
        return 0.0
    p = s / total
    # p log p; 0*log(0) = 0
    log_p = torch.log(p.clamp(min=eps))
    entropy = -(p * log_p).sum().item()
    return float(torch.exp(torch.tensor(entropy, device=svals.device)).item())


def spectral_tail(svals: torch.Tensor, k: int, eps: float = 1e-10) -> float:
    """Spectral tail: sum_{i>k} s_i^2 / sum_i s_i^2."""
    if svals.numel() == 0:
        return 0.0
    s = svals.float().clamp(min=0)
    s2 = s * s
    total = s2.sum()
    if total <= eps:
        return 0.0
    if k >= svals.numel():
        return 0.0
    tail = s2[k:].sum() / total
    return float(tail.item())
