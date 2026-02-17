"""Trainer: build model, optimizer, dataloader; run loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.train.loop import run_loop


def create_optimizer(model: Any, cfg: Any) -> Any:
    """Create AdamW or SGD optimizer from config."""
    import torch
    lr = getattr(cfg, "lr", 1e-4)
    wd = getattr(cfg, "weight_decay", 0.01)
    optim_name = getattr(cfg, "optimizer", "adamw")
    params = [p for p in model.parameters() if p.requires_grad]
    if optim_name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=wd)
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def train(
    model: Any,
    train_dataloader: Any,
    method: Any,
    cfg: Any,
    run_dir: Path,
    compute_loss_fn: Callable[[Any, Any], Any],
    accelerator: Any | None = None,
) -> dict[str, Any]:
    """Build optimizer, run training loop, return summary."""
    optimizer = create_optimizer(model, cfg)
    return run_loop(
        model=model,
        train_dataloader=train_dataloader,
        optimizer=optimizer,
        method=method,
        cfg=cfg,
        run_dir=run_dir,
        compute_loss_fn=compute_loss_fn,
        accelerator=accelerator,
    )
