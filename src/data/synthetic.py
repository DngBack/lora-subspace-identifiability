"""Synthetic regression: y = (W0 + DeltaW*) x + eta; train LoRA to fit DeltaW*."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class SyntheticLoRAModel(nn.Module):
    """Single layer: out = (W0 + scaling * B @ A) @ x. W0 frozen; lora_A (r, in), lora_B (out, r) trainable."""

    def __init__(self, in_dim: int, out_dim: int, r: int, scaling: float = 1.0, init_b_collinear: bool = False):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.r = r
        self.scaling = scaling
        W0 = torch.randn(out_dim, in_dim) * 0.02
        self.base = nn.Linear(in_dim, out_dim, bias=False)
        self.base.weight.data = W0
        self.base.requires_grad_(False)
        self.lora_A = nn.Linear(in_dim, r, bias=False)
        self.lora_B = nn.Linear(r, out_dim, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
        self.lora_B.weight.data.zero_()
        if init_b_collinear:
            b1 = torch.randn(out_dim, 1)
            self.lora_B.weight.data = b1 @ torch.ones(1, r) + torch.randn(out_dim, r) * 0.01

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * (self.lora_B(self.lora_A(x)))


def _make_synthetic_data(
    m: int, n: int, r: int, num_samples: int, device: torch.device, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate W0, DeltaW* (with spectral tail), X, y = (W0 + DeltaW*) X + eta."""
    g = torch.Generator(device=device).manual_seed(seed)
    W0 = torch.randn(m, n, device=device, generator=g) * 0.02
    U, _ = torch.linalg.qr(torch.randn(m, r, device=device, generator=g))
    V, _ = torch.linalg.qr(torch.randn(n, r, device=device, generator=g))
    s = torch.linspace(1.0, 0.1, r, device=device)
    DeltaW_star = (U * s) @ V.T
    X = torch.randn(num_samples, n, device=device, generator=g) * 0.5
    y = (W0 + DeltaW_star) @ X.T
    y = y.T + torch.randn(num_samples, m, device=device, generator=g) * 0.01
    return W0, DeltaW_star, X, y


def get_synthetic_setup(cfg):
    """Return (model, tokenizer, train_dataloader, compute_loss_fn) for synthetic task."""
    m = getattr(cfg, "m", 256)
    n = getattr(cfg, "n", 256)
    r = getattr(cfg, "r", 8)
    batch_size = getattr(cfg, "batch_size", 32)
    num_samples = getattr(cfg, "num_samples", 2000)
    init_b_collinear = getattr(cfg, "init_b_collinear", False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = getattr(cfg, "seed", 0)

    W0, _DeltaW_star, X, y = _make_synthetic_data(m, n, r, num_samples, device, seed)
    dataset = TensorDataset(X, y)
    train_dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = SyntheticLoRAModel(n, m, r, scaling=1.0, init_b_collinear=init_b_collinear)
    model = model.to(device)

    def compute_loss(mod, batch):
        xi, yi = batch
        xi, yi = xi.to(device), yi.to(device)
        pred = mod(xi)
        return nn.functional.mse_loss(pred, yi)

    return model, None, train_dataloader, compute_loss
