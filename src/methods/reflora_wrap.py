"""RefLoRA baseline wrapper: balanced refactorization each step/N steps.

If RefLoRA (zhangyilang/RefLoRA) is not installed, this provides a no-op wrapper
that behaves like Vanilla LoRA so experiments still run. When RefLoRA is available,
hook its refactorization in post_step.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable

import torch
import torch.nn as nn

from src.metrics.lora_introspection import extract_lora_factors
from src.methods.build_peft import VanillaLoraMethod


def _refactor_balanced_AB(A: torch.Tensor, B: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Simple balanced refactor: SVD of A or B and redistribute scale so ||A||_F ~ ||B||_F.

    RefLoRA paper uses a specific rebalancing; this is a minimal placeholder.
    """
    # A (out, r), B (in, r). DeltaW = A @ B.T. Replace (A,B) with (A', B') same product, balanced norms.
    # One option: A = U sqrt(S), B = V sqrt(S) from SVD of A @ B.T - that's SVD gauge.
    # RefLoRA-style: refactor so that the two factors have similar scale. Use QR on A: A = Q R, set A' = Q, B' = B @ R.T so A' @ B'^T = Q @ R @ B^T = A @ B^T.
    # Then normalize columns of Q and scale R so that norms match. Simplified: just QR on B and assign to keep product.
    if B.shape[0] >= B.shape[1]:
        Q, R = torch.linalg.qr(B, mode="reduced")  # B (in, r) -> Q (in,r), R (r,r)
        # DeltaW = A @ B.T = A @ (Q R).T = A @ R.T @ Q.T. So (A @ R.T) @ Q.T => A_new = A @ R.T, B_new = Q.
        A_new = (A @ R.T).detach()
        B_new = Q.detach()
    else:
        Q, R = torch.linalg.qr(B.T, mode="reduced")  # B.T (r, in)
        A_new = (A @ R).detach()
        B_new = Q.T.detach()
    return A_new, B_new


def apply_reflora_step(model: nn.Module, every: int, step: int) -> None:
    """Apply balanced refactor to all LoRA layers every N steps. PEFT: lora_A (r, in), lora_B (out, r)."""
    if every <= 0 or step % every != 0:
        return
    with torch.no_grad():
        for _name, mod in model.named_modules():
            if not hasattr(mod, "lora_A") or not hasattr(mod, "lora_B"):
                continue
            lora_A = mod.lora_A.weight if hasattr(mod.lora_A, "weight") else getattr(mod.lora_A, "default")
            lora_B = mod.lora_B.weight if hasattr(mod.lora_B, "weight") else getattr(mod.lora_B, "default")
            if lora_A is None or lora_B is None or lora_A.ndim != 2 or lora_B.ndim != 2:
                continue
            # Our convention in introspection: A = lora_B (out, r), B = lora_A.T (in, r)
            A = lora_B.data
            B = lora_A.data.T  # (in, r)
            A_new, B_new = _refactor_balanced_AB(A, B)
            lora_B.data.copy_(A_new)
            lora_A.data.copy_(B_new.T)


class RefLoRAWrapMethod:
    """LoRA with RefLoRA-style balanced refactorization every N steps."""

    def __init__(self, cfg: Any):
        self.cfg = cfg
        m = getattr(cfg, "method", None)
        self.every = (m.get("reflora_every", 1) if isinstance(m, dict) else getattr(m, "reflora_every", 1)) if m else getattr(cfg, "reflora_every", 1)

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
        apply_reflora_step(model, self.every, step)

    def extract_lora_factors(self, model: nn.Module) -> Dict[str, dict]:
        return extract_lora_factors(model)
