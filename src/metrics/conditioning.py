"""Gram condition number and orthogonality error for LoRA B matrix."""

from __future__ import annotations

import torch


def ortho_error(B: torch.Tensor, eps: float = 1e-8) -> float:
    """Orthogonality error: ||B^T B - I||_F.

    B should have shape (d, r) with columns as basis vectors (B^T B is r x r).
    If B is (r, d), we use B^T so that Gram is r x r.
    """
    if B.ndim != 2:
        return float("nan")
    if B.shape[0] >= B.shape[1]:
        # B is (d, r), Gram = B^T B (r, r)
        G = B.T @ B
    else:
        # B is (r, d), Gram = B B^T (r, r)
        G = B @ B.T
    r = G.shape[0]
    I = torch.eye(r, device=B.device, dtype=B.dtype)
    err = torch.norm(G - I, p="fro").item()
    return float(err)


def gram_condition_number(B: torch.Tensor, eps: float = 1e-8) -> float:
    """Condition number of B^T B: lambda_max / lambda_min.

    B shape (d, r) or (r, d). We form the r x r Gram and compute eigvals.
    Returns inf if singular (min eig ~ 0).
    """
    if B.ndim != 2:
        return float("inf")
    if B.shape[0] >= B.shape[1]:
        G = B.T @ B
    else:
        G = B @ B.T
    try:
        evals = torch.linalg.eigvalsh(G)
        evals = evals[evals > eps]
        if evals.numel() == 0:
            return float("inf")
        lam_min = evals.min().item()
        lam_max = evals.max().item()
        if lam_min <= eps:
            return float("inf")
        return lam_max / lam_min
    except Exception:
        return float("inf")
