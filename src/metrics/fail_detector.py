"""Fail detector: NaN/Inf, loss explosion, grad inf."""

from __future__ import annotations

from collections import deque
from typing import Any

import torch
import torch.nn as nn


class FailDetector:
    """Detect training failure: NaN/Inf loss, loss > 10x median (over window), grad inf."""

    def __init__(
        self,
        window_size: int = 200,
        loss_explode_mult: float = 10.0,
        loss_absolute_cap: float | None = 1e6,
    ):
        self.window_size = window_size
        self.loss_explode_mult = loss_explode_mult
        self.loss_absolute_cap = loss_absolute_cap
        self._loss_window: deque[float] = deque(maxlen=window_size)
        self._triggered = False
        self._reason = ""

    def triggered(self, loss: float | torch.Tensor, model: nn.Module | None = None) -> tuple[bool, str]:
        """Return (triggered, reason)."""
        if self._triggered:
            return True, self._reason
        loss_val = loss.item() if isinstance(loss, torch.Tensor) else loss

        # NaN / Inf
        if not torch.isfinite(torch.tensor(loss_val)):
            self._triggered = True
            self._reason = "non_finite_loss"
            return True, self._reason

        # Absolute cap
        if self.loss_absolute_cap is not None and loss_val >= self.loss_absolute_cap:
            self._triggered = True
            self._reason = "loss_absolute_cap"
            return True, self._reason

        self._loss_window.append(loss_val)
        if len(self._loss_window) >= self.window_size:
            median = float(torch.median(torch.tensor(list(self._loss_window))).item())
            if median > 0 and loss_val >= median * self.loss_explode_mult:
                self._triggered = True
                self._reason = "loss_explode"
                return True, self._reason

        # Grad inf (optional)
        if model is not None:
            for p in model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    self._triggered = True
                    self._reason = "grad_inf"
                    return True, self._reason

        return False, ""

    def mark_fail(self, reason: str) -> None:
        """Manually mark as failed (e.g. after break)."""
        self._triggered = True
        self._reason = reason

    def reset(self) -> None:
        """Reset for a new run."""
        self._loss_window.clear()
        self._triggered = False
        self._reason = ""
