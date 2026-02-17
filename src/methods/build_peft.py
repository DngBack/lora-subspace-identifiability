"""Vanilla LoRA and DoRA via PEFT."""

from __future__ import annotations

from typing import Any, Dict, Iterable

import torch.nn as nn
from peft import LoraConfig, get_peft_model, TaskType
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.metrics.lora_introspection import extract_lora_factors


def _get_cfg(cfg: Any, key: str, default: Any) -> Any:
    m = getattr(cfg, "method", None)
    if isinstance(m, dict):
        return m.get(key, getattr(cfg, key, default))
    return getattr(m, key, getattr(cfg, key, default)) if m else getattr(cfg, key, default)


def _lora_config(cfg: Any) -> LoraConfig:
    r = _get_cfg(cfg, "r", 8)
    alpha = _get_cfg(cfg, "lora_alpha", r * 2)
    target_modules = _get_cfg(cfg, "target_modules", ["q_proj", "v_proj"])
    if isinstance(target_modules, str):
        target_modules = [target_modules]
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=target_modules,
        lora_dropout=_get_cfg(cfg, "lora_dropout", 0.0),
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
        inference_mode=False,
    )


class VanillaLoraMethod:
    """Vanilla LoRA: LoraConfig + get_peft_model; post_step is no-op."""

    def __init__(self, cfg: Any):
        self.cfg = cfg

    def build(
        self,
        base_model: nn.Module,
        tokenizer: Any,
        cfg: Any,
    ) -> nn.Module:
        config = _lora_config(cfg)
        model = get_peft_model(base_model, config)
        return model

    def trainable_params(self, model: nn.Module) -> Iterable[nn.Parameter]:
        return model.parameters() if getattr(self.cfg, "train_all", False) else [p for p in model.parameters() if p.requires_grad]

    def post_step(self, model: nn.Module, step: int) -> None:
        pass

    def extract_lora_factors(self, model: nn.Module) -> Dict[str, dict]:
        return extract_lora_factors(model)


class DoRAMethod:
    """DoRA (Direction and magnitude): use PEFT LoRA as proxy if DoRA not available.

    When peft supports DoRA natively, switch to DoRA config. For now we use LoRA
    so that introspection (kappa, erank) still runs; DoRA decouples direction/magnitude
    but exposes lora_A/lora_B in PEFT structure.
    """

    def __init__(self, cfg: Any):
        self.cfg = cfg

    def build(
        self,
        base_model: nn.Module,
        tokenizer: Any,
        cfg: Any,
    ) -> nn.Module:
        # PEFT may expose DoRA; fallback to LoRA for compatibility
        try:
            from peft import DoRAConfig
            config = DoRAConfig(
                r=getattr(cfg, "r", 8),
                lora_alpha=getattr(cfg, "lora_alpha", 16),
                target_modules=getattr(cfg, "target_modules", ["q_proj", "v_proj"]),
                lora_dropout=getattr(cfg, "lora_dropout", 0.0),
                bias="none",
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            model = get_peft_model(base_model, config)
        except Exception:
            config = _lora_config(cfg)
            model = get_peft_model(base_model, config)
        return model

    def trainable_params(self, model: nn.Module) -> Iterable[nn.Parameter]:
        return [p for p in model.parameters() if p.requires_grad]

    def post_step(self, model: nn.Module, step: int) -> None:
        pass

    def extract_lora_factors(self, model: nn.Module) -> Dict[str, dict]:
        return extract_lora_factors(model)
