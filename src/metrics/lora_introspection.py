"""Extract LoRA factors from PEFT model and collect all metrics."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.metrics.conditioning import gram_condition_number, ortho_error
from src.metrics.effective_rank import effective_rank, spectral_tail


def _get_lora_weight(module: nn.Module, name: str) -> torch.Tensor | None:
    """Get weight from lora_A or lora_B (PEFT uses .weight)."""
    if not hasattr(module, name):
        return None
    sub = getattr(module, name)
    if hasattr(sub, "weight"):
        return sub.weight.data
    if hasattr(sub, "default"):
        return sub.default
    return None


def extract_lora_factors(model: nn.Module) -> dict[str, dict[str, Any]]:
    """Extract per-layer LoRA factors. PEFT: lora_A (r, in), lora_B (out, r); DeltaW = scaling * B @ A.

    Return dict[layer_name] = {
        "A": (out, r), "B": (in, r), "scaling": float,
        "alpha": float (from config if available),
    }
    Convention: DeltaW = scaling * A @ B.T so that A is (out, r), B is (in, r); then kappa(B^T B) uses B.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, mod in model.named_modules():
        lora_A = _get_lora_weight(mod, "lora_A")
        lora_B = _get_lora_weight(mod, "lora_B")
        if lora_A is None or lora_B is None:
            continue
        if lora_A.ndim != 2 or lora_B.ndim != 2:
            continue
        # PEFT: A (r, in), B (out, r) => DeltaW = (alpha/r) * B @ A
        r, in_f = lora_A.shape
        out_f, r2 = lora_B.shape
        if r != r2:
            continue
        scaling = 1.0
        if hasattr(mod, "scaling") and hasattr(mod.scaling, "get"):
            scaling = mod.scaling.get("default", scaling)
        elif hasattr(mod, "scaling"):
            scaling = getattr(mod, "scaling", scaling)
        # Our convention: A (out, r), B (in, r), DeltaW = scaling * A @ B.T
        # So A = lora_B (out, r), B = lora_A.T (in, r)
        A = lora_B.detach()  # (out, r)
        B = lora_A.T.detach()  # (in, r)
        alpha = getattr(mod, "scaling", {})
        if isinstance(alpha, dict):
            alpha = alpha.get("default", 1.0)
        if not isinstance(alpha, (int, float)):
            alpha = 1.0
        out[name] = {
            "A": A,
            "B": B,
            "scaling": scaling,
            "alpha": float(alpha),
        }
    return out


def _delta_w_norms_and_svals(A: torch.Tensor, B: torch.Tensor, scaling: float) -> tuple[float, float, torch.Tensor]:
    """DeltaW = scaling * A @ B.T; return ||DeltaW||_F, ||DeltaW||_2, singular values."""
    # (out, r) @ (r, in) = (out, in). For large matrices, use thin SVD on A,B to get r singular values.
    out_dim, r = A.shape
    in_dim = B.shape[0]
    if out_dim * in_dim <= 4096 * 4096:  # small enough for full SVD
        delta_w = scaling * (A @ B.T)
        svals = torch.linalg.svdvals(delta_w)
        fro = torch.norm(svals, p=2).item()
        spec = svals[0].item() if svals.numel() > 0 else 0.0
        return fro, spec, svals
    # Thin SVD: svals of A@B.T from eig(A.T@A * B.T@B) or SVD of A@B.T with full_matrices=False
    # SVD of (out, in) with full_matrices=False gives up to min(out,in,r) values. We have rank <= r.
    if out_dim <= in_dim:
        M = A @ B.T  # (out, in)
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        svals = S[:r]
    else:
        M = B @ A.T  # (in, out)
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        svals = S[:r]
    svals = scaling * svals.clamp(min=0)
    fro = torch.norm(svals, p=2).item()
    spec = svals[0].item() if svals.numel() > 0 else 0.0
    return fro, spec, svals


def collect(model: nn.Module, eps: float = 1e-8) -> dict[str, Any]:
    """Collect all metrics over LoRA layers; return scalar dict for logging.

    Aggregates: median/mean over layers, max kappa.
    """
    factors = extract_lora_factors(model)
    if not factors:
        return {
            "erank_median": 0.0,
            "erank_mean": 0.0,
            "kappa_median": 1.0,
            "kappa_mean": 1.0,
            "kappa_max": 1.0,
            "rho_AB_median": 1.0,
            "rho_AB_mean": 1.0,
            "ortho_err_median": 0.0,
            "ortho_err_mean": 0.0,
            "deltaW_fro_median": 0.0,
            "deltaW_spec_median": 0.0,
            "tail_1_median": 0.0,
            "tail_2_median": 0.0,
            "tail_4_median": 0.0,
            "norm_A_fro_median": 0.0,
            "norm_B_fro_median": 0.0,
        }

    eranks: list[float] = []
    kappas: list[float] = []
    rho_ABs: list[float] = []
    ortho_errs: list[float] = []
    deltaW_fros: list[float] = []
    deltaW_specs: list[float] = []
    tail_1: list[float] = []
    tail_2: list[float] = []
    tail_4: list[float] = []
    norm_A_fros: list[float] = []
    norm_B_fros: list[float] = []

    for _name, data in factors.items():
        A = data["A"]
        B = data["B"]
        scaling = data["scaling"]

        ortho_errs.append(ortho_error(B, eps))
        kappas.append(gram_condition_number(B, eps))

        nA = torch.norm(A, p="fro").item()
        nB = torch.norm(B, p="fro").item() + eps
        norm_A_fros.append(nA)
        norm_B_fros.append(nB)
        rho_ABs.append(nA / nB)

        fro, spec, svals = _delta_w_norms_and_svals(A, B, scaling)
        deltaW_fros.append(fro)
        deltaW_specs.append(spec)
        eranks.append(effective_rank(svals, eps))
        tail_1.append(spectral_tail(svals, 1, eps))
        tail_2.append(spectral_tail(svals, 2, eps))
        tail_4.append(spectral_tail(svals, 4, eps))

    def _median(x: list[float]) -> float:
        if not x:
            return 0.0
        t = torch.tensor(x)
        return float(torch.median(t).item())

    def _mean(x: list[float]) -> float:
        if not x:
            return 0.0
        return sum(x) / len(x)

    return {
        "erank_median": _median(eranks),
        "erank_mean": _mean(eranks),
        "kappa_median": _median(kappas),
        "kappa_mean": _mean(kappas),
        "kappa_max": max(kappas) if kappas else 1.0,
        "rho_AB_median": _median(rho_ABs),
        "rho_AB_mean": _mean(rho_ABs),
        "ortho_err_median": _median(ortho_errs),
        "ortho_err_mean": _mean(ortho_errs),
        "deltaW_fro_median": _median(deltaW_fros),
        "deltaW_spec_median": _median(deltaW_specs),
        "tail_1_median": _median(tail_1),
        "tail_2_median": _median(tail_2),
        "tail_4_median": _median(tail_4),
        "norm_A_fro_median": _median(norm_A_fros),
        "norm_B_fro_median": _median(norm_B_fros),
    }
