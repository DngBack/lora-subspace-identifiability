"""Wandb logger: log scalars to wandb if enabled."""

from __future__ import annotations

from typing import Any


def log_to_wandb(step: int, loss: float, **scalars: float | bool) -> None:
    """Log step, loss, and scalars to wandb if accelerator has wandb tracker."""
    try:
        from accelerate import Accelerator
        accel = Accelerator()
        if accel.is_main_process and hasattr(accel, "log") and accel.log_with == "wandb":
            log_dict = {"train/loss": loss, "step": step, **{f"train/{k}": v for k, v in scalars.items()}}
            accel.log(log_dict, step=step)
    except Exception:
        pass


def init_wandb(project: str, config: dict[str, Any], name: str | None = None) -> None:
    """Initialize wandb run if using Accelerator with log_with='wandb'."""
    try:
        from accelerate import Accelerator
        accel = Accelerator()
        if accel.is_main_process and getattr(accel, "log_with", None) == "wandb":
            accel.init_trackers(project, config=config)
            if name:
                if hasattr(accel, "trackers") and accel.trackers:
                    for t in accel.trackers:
                        if hasattr(t, "run") and t.run is not None:
                            t.run.name = name
    except Exception:
        pass
