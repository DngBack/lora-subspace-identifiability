"""Stiefel projection: orthonormalize B every N steps via QR."""

from __future__ import annotations

from typing import Any, Dict, Iterable

import torch
import torch.nn as nn

from src.metrics.lora_introspection import extract_lora_factors
from src.methods.build_peft import VanillaLoraMethod


def orthonormalize_columns(mat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Orthonormalize columns of mat (d >= r): Q, R = qr(mat); return Q with sign fix."""
    Q, R = torch.linalg.qr(mat, mode="reduced")
    diag = torch.diagonal(R)
    signs = torch.sign(diag + eps * (diag == 0))
    Q = Q * signs.unsqueeze(0)
    return Q


def project_lora_B_to_stiefel(model: nn.Module, every: int, step: int, eps: float = 1e-8) -> None:
    """Replace each lora_B weight with orthonormalized version (columns or rows)."""
    if every <= 0 or step % every != 0:
        return
    with torch.no_grad():
        for _name, mod in model.named_modules():
            if not hasattr(mod, "lora_B"):
                continue
            sub = getattr(mod, "lora_B")
            w = sub.weight if hasattr(sub, "weight") else getattr(sub, "default", None)
            if w is None or w.ndim != 2:
                continue
            B = w.data
            d, r = B.shape[0], B.shape[1]
            if d >= r:
                # Orthonormalize columns: (d, r) -> Q (d, r), Q^T Q = I
                Q = orthonormalize_columns(B, eps)
                w.data.copy_(Q)
            else:
                # Orthonormalize rows: (r, d) -> (r, d) with Q Q^T = I via QR on B^T
                Q = orthonormalize_columns(B.T, eps).T  # (r, d)
                w.data.copy_(Q)


class StiefelProjMethod:
    """LoRA with Stiefel projection on B every `every` steps (every=1 = each step)."""

    def __init__(self, cfg: Any):
        self.cfg = cfg
        m = getattr(cfg, "method", None)
        self.every = (m.get("stiefel_every", 1) if isinstance(m, dict) else getattr(m, "stiefel_every", 1)) if m else getattr(cfg, "stiefel_every", 1)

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
        project_lora_B_to_stiefel(model, self.every, step)

    def extract_lora_factors(self, model: nn.Module) -> Dict[str, dict]:
        return extract_lora_factors(model)
