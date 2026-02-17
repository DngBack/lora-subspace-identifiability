"""Base interface for LoRA methods (Vanilla, DoRA, Stiefel, SVD gauge, RefLoRA)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Protocol

import torch.nn as nn


class BaseMethod(Protocol):
    """Protocol for adapter methods: build, post_step, extract_lora_factors."""

    def build(
        self,
        base_model: nn.Module,
        tokenizer: Any,
        cfg: Any,
    ) -> nn.Module:
        """Return model with adapter attached."""
        ...

    def trainable_params(self, model: nn.Module) -> Iterable[nn.Parameter]:
        """Return trainable parameters."""
        ...

    def post_step(self, model: nn.Module, step: int) -> None:
        """Called after optimizer.step(); e.g. projection or refactor."""
        ...

    def extract_lora_factors(self, model: nn.Module) -> Dict[str, dict]:
        """Return dict[layer_name] = {A, B, scaling, alpha} for introspection."""
        ...
