"""SVD gauge: every N steps canonicalize DeltaW = U S V^T, set A = U sqrt(S), B = V sqrt(S)."""

from __future__ import annotations

from typing import Any, Dict, Iterable

import torch
import torch.nn as nn

from src.metrics.lora_introspection import extract_lora_factors
from src.methods.build_peft import VanillaLoraMethod


def _get_lora_weight(module: nn.Module, name: str) -> torch.Tensor | None:
    if not hasattr(module, name):
        return None
    sub = getattr(module, name)
    if hasattr(sub, "weight"):
        return sub.weight
    return getattr(sub, "default", None)


def apply_svd_gauge_to_layer(mod: nn.Module, scaling: float, eps: float = 1e-8) -> None:
    """Replace A, B so that DeltaW = scaling * A @ B^T has SVD form U S V^T with A = U sqrt(S), B = V sqrt(S).

    PEFT stores lora_A (r, in), lora_B (out, r); DeltaW = scaling * lora_B @ lora_A.
    We compute SVD of (lora_B @ lora_A), then set lora_B = U @ sqrt(S), lora_A = sqrt(S) @ V^T so
    lora_B @ lora_A = U S V^T. Shapes: U (out, r), S (r,), V (in, r); lora_B (out, r), lora_A (r, in).
    """
    lora_A = _get_lora_weight(mod, "lora_A")
    lora_B = _get_lora_weight(mod, "lora_B")
    if lora_A is None or lora_B is None or lora_A.ndim != 2 or lora_B.ndim != 2:
        return
    # M = B @ A: (out, r) @ (r, in) = (out, in)
    M = lora_B.data @ lora_A.data
    out_dim, in_dim = M.shape
    r = min(lora_A.shape[0], lora_B.shape[1], out_dim, in_dim)
    if r == 0:
        return
    try:
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        # U (out, min(out,in)), S (min), Vh (min, in). Take first r.
        U, S, Vh = U[:, :r], S[:r].clamp(min=eps), Vh[:r, :]
        sqrt_S = torch.sqrt(S)
        # New: lora_B = U @ diag(sqrt_S) -> (out, r); lora_A = diag(sqrt_S) @ Vh -> (r, in)
        new_B = (U * sqrt_S.unsqueeze(0)) * scaling
        new_A = (sqrt_S.unsqueeze(1) * Vh) / scaling if scaling != 0 else (sqrt_S.unsqueeze(1) * Vh)
        lora_B.data.copy_(new_B)
        lora_A.data.copy_(new_A)
    except Exception:
        pass


def apply_svd_gauge(model: nn.Module, every: int, step: int) -> None:
    """Apply SVD gauge to all LoRA layers every N steps."""
    if every <= 0 or step % every != 0:
        return
    scaling = 1.0
    with torch.no_grad():
        for _name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                s = getattr(mod, "scaling", scaling)
                if isinstance(s, dict):
                    s = s.get("default", scaling)
                apply_svd_gauge_to_layer(mod, float(s) if isinstance(s, (int, float)) else scaling)


class SVDGaugeMethod:
    """LoRA with SVD canonicalization every N steps."""

    def __init__(self, cfg: Any):
        self.cfg = cfg
        m = getattr(cfg, "method", None)
        self.every = (m.get("svd_gauge_every", 50) if isinstance(m, dict) else getattr(m, "svd_gauge_every", 50)) if m else getattr(cfg, "svd_gauge_every", 50)

    def build(
        self,
        base_model: nn.Module,
        tokenizer: Any,
        cfg: Any,
    ) -> nn.Module:
        base = VanillaLoraMethod(cfg)
        return base.build(base_model, tokenizer, cfg)

    def trainable_params(self, model: nn.Module) -> Iterable[nn.Parameter]:
        return [p for p in model.parameters() if p.requires_grad]

    def post_step(self, model: nn.Module, step: int) -> None:
        apply_svd_gauge(model, self.every, step)

    def extract_lora_factors(self, model: nn.Module) -> Dict[str, dict]:
        return extract_lora_factors(model)
