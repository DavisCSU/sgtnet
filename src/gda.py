
"""Gated Decomposition Attention (GDA) for the user branch.

The block decomposes a user embedding into a retained and an attenuated
component and fuses them with a spatial gate.  Three design choices matter for
stability and are exposed as variants:

  v1          : batch-norm + hard threshold + multiplicative fusion (the
                formulation of the first submission)
  ln_soft     : layer-norm + soft gate, no residual
  residual    : batch-norm + soft gate + residual connection
  residual_ln : layer-norm + soft gate + residual connection  (default)

Batch normalization on a learned embedding is the main source of instability:
its statistics are estimated from the mini-batch, so the module behaves
differently at training and at inference time and can collapse the user
representation.  Layer normalization is per example, has no running statistics,
and therefore keeps the module deterministic across the train/test boundary.
The residual connection guarantees that GDA can only refine the user
representation, never replace it by a scaled copy.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ChannelPool(nn.Module):
    """Concatenate the max and the mean over the feature dimension."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.max(dim=1, keepdim=True).values,
                          x.mean(dim=1, keepdim=True)], dim=1)


class GDA(nn.Module):
    def __init__(self, dim: int, gate_threshold: float = 0.5, alpha: float = 0.1,
                 momentum: float = 0.01, variant: str = "residual_ln"):
        super().__init__()
        self.dim = dim
        self.gate_threshold = float(gate_threshold)
        self.alpha = float(alpha)
        self.variant = variant
        if variant in ("v1", "residual"):
            self.norm = nn.BatchNorm1d(dim, momentum=momentum)
            self.norm_kind = "batch"
        else:
            self.norm = nn.LayerNorm(dim)
            self.norm_kind = "layer"
        self.gate = nn.Linear(dim, 1)
        self.pool = ChannelPool()
        self.fuse = nn.Linear(2, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.gate.bias)
        nn.init.normal_(self.gate.weight, std=0.02)
        nn.init.zeros_(self.fuse.bias)
        nn.init.normal_(self.fuse.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(self.norm(x)))
        hard = self.variant in ("v1", "ln_soft")
        if hard and self.training:
            mask = (g >= self.gate_threshold).to(x.dtype)
        else:
            mask = g
        x1 = x * mask
        x2 = self.alpha * x * (1.0 - mask)
        s = torch.sigmoid(self.fuse(self.pool(x1 + x2)))
        fused = s * x1 + (1.0 - s) * x2
        if self.variant in ("residual", "residual_ln"):
            return x + fused
        return fused

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, tau={self.gate_threshold}, alpha={self.alpha}, "
                f"variant={self.variant}, norm={self.norm_kind}")


class IdentityGate(nn.Module):
    """Ablation: no user-side attention."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
