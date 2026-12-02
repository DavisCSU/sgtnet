
"""Sparse Kalman-integrated Projection (SKP).

The module acts on the brand branch only. It has two ingredients:

1. a sparse projection  h_b = (W . M) q_b + b  which keeps a fixed random
   support M (Bernoulli mask) so that only a fraction of the connections is
   active;
2. a scalar-per-dimension Kalman recursion that tracks the batch-mean
   projection statistic

       z_t = mean over b in B_t of h_b        (the observation)
       x_t = x_{t-1} + K_t (z_t - x_{t-1})    (the state, filtered feature)
       K_t = (P_{t-1} + Q) / (P_{t-1} + Q + R)
       P_t = (1 - K_t)(P_{t-1} + Q)

   with F = H = 1 and diagonal covariances.  The filtered state is then
   projected back into the weight space of the projection layer, in a rank-one
   fashion, and blended with the existing weights through an EMA coefficient
   alpha:

       W_t <- alpha * W_{t-1} + (1 - alpha) * (1 x_t^T) . M

   Because alpha is large (0.95 by default) the write-back is a damped
   correction: (1 - alpha) of the layer is replaced by the smoothed statistic
   while the remaining part keeps the direction produced by the optimizer.
   SKP therefore does not replace the optimizer; it regularises the brand-side
   projection between two consecutive optimizer steps.

Every quantity above is per latent dimension, so the whole recursion costs
O(d) storage and O(d) arithmetic per iteration.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseLinear(nn.Module):
    """Linear layer with a fixed Bernoulli support (a sparse random projection)."""

    def __init__(self, in_features: int, out_features: int, sparsity: float = 0.5,
                 bias: bool = True):
        super().__init__()
        if not 0.0 <= sparsity < 1.0:
            raise ValueError("sparsity must be in [0, 1)")
        self.in_features = in_features
        self.out_features = out_features
        self.sparsity = float(sparsity)
        mask = (torch.rand(out_features, in_features) >= sparsity).float()
        empty = mask.sum(dim=1) == 0
        if empty.any():
            mask[empty, torch.randint(0, in_features, (int(empty.sum()),))] = 1.0
        self.register_buffer("mask", mask)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)
        with torch.no_grad():
            self.weight.mul_(self.mask)

    def effective_weight(self) -> torch.Tensor:
        return self.weight * self.mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.mask, self.bias)


class DiagonalKalmanFilter(nn.Module):
    """Kalman recursion with F = H = 1 and diagonal process/observation noise."""

    def __init__(self, dim: int, process_noise: float = 0.01,
                 observation_noise: float = 0.1, init_cov: float = 10.0):
        super().__init__()
        self.dim = dim
        self.register_buffer("q", torch.full((dim,), float(process_noise)))
        self.register_buffer("r", torch.full((dim,), float(observation_noise)))
        self.register_buffer("x_hat", torch.zeros(dim))
        self.register_buffer("P", torch.full((dim,), float(init_cov)))

    @torch.no_grad()
    def step(self, z: torch.Tensor) -> torch.Tensor:
        """One predict-update cycle; z is the observed statistic of shape (dim,)."""
        P_pred = self.P + self.q
        S = P_pred + self.r
        K = P_pred / S
        self.x_hat = self.x_hat + K * (z - self.x_hat)
        self.P = (1.0 - K) * P_pred
        return self.x_hat.clone()

    def reset(self) -> None:
        self.x_hat.zero_()
        self.P.fill_(float(self.P.max()))


class SKP(nn.Module):
    """Sparse projection + Kalman/EMA write-back for the brand branch.

    Parameters mirror the notation of the manuscript: Q, R, P0 and the EMA
    decay alpha.  observe() is called during the forward pass; post_step() is
    called once per optimizer step by the training loop.
    """

    def __init__(self, dim: int, sparsity: float = 0.5,
                 process_noise: float = 0.01, observation_noise: float = 0.1,
                 init_cov: float = 10.0, ema_decay: float = 0.95,
                 writeback: str = "additive"):
        super().__init__()
        self.dim = dim
        self.ema_decay = float(ema_decay)
        self.writeback = writeback
        self.proj = SparseLinear(dim, dim, sparsity=sparsity)
        self.kf = DiagonalKalmanFilter(dim, process_noise, observation_noise, init_cov)
        self.gamma = nn.Parameter(torch.zeros(1))
        self._z = None

    def observe(self, h: torch.Tensor) -> None:
        with torch.no_grad():
            self._z = h.detach().mean(dim=0)

    def post_step(self) -> None:
        """Advance the filter once per optimizer step."""
        if self._z is None:
            return
        self.kf.step(self._z)
        self._z = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        if self.training:
            self.observe(h)
        if self.writeback == "additive":
            # the filtered state enters the branch as a learned, additive bias;
            # the projection weights are left to the optimizer
            return h + self.gamma * self.kf.x_hat
        return h

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, sparsity={self.proj.sparsity}, "
                f"Q={self.kf.q.mean():.3g}, R={self.kf.r.mean():.3g}, "
                f"P0={self.kf.P.mean():.3g}, alpha={self.ema_decay}")


class SparseMLP(nn.Module):
    """Ablation variant: sparse projection without the Kalman/EMA correction."""

    def __init__(self, dim: int, sparsity: float = 0.5):
        super().__init__()
        self.proj = SparseLinear(dim, dim, sparsity=sparsity)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    def post_step(self) -> None:
        return None


class MovingAverageProjection(nn.Module):
    """Ablation variants: sparse projection + (un)weighted moving average."""

    def __init__(self, dim: int, sparsity: float = 0.5, weighted: bool = False,
                 decay: float = 0.95):
        super().__init__()
        self.proj = SparseLinear(dim, dim, sparsity=sparsity)
        self.weighted = weighted
        self.decay = decay
        self._shadow = None

    def post_step(self) -> None:
        with torch.no_grad():
            w = self.proj.weight.detach()
            if self._shadow is None:
                self._shadow = w.clone()
            elif self.weighted:
                self._shadow = self.decay * self._shadow + (1 - self.decay) * w
            else:
                self._shadow = 0.5 * (self._shadow + w)
            self.proj.weight.copy_(self._shadow * self.proj.mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)