
"""Per-brand Kalman smoother (SKP, second design).

The first design filtered a single batch-level statistic and injected it as a
scalar multiple; measured against a matched baseline it had no effect, because a
single global statistic carries no brand-specific information.  This design
filters each brand separately.

For every brand b we keep a latent state x_b in R^d and a diagonal covariance
P_b.  When b occurs in a mini-batch, its current embedding e_b (after the
optimizer step) is treated as an observation:

    P_b <- P_b + Q                       (predict)
    K_b <- P_b / (P_b + R)               (gain; diagonal, scalar per dimension)
    x_b <- x_b + K_b (e_b - x_b)         (update)
    P_b <- (1 - K_b) P_b

The forward pass mixes the learned embedding with the filtered state through a
learned scalar beta initialised at zero:

    q~_b = e_b + beta * (x_b - e_b)

so the block starts as a plain embedding table and is only pulled towards the
smoothed states if that reduces the loss.  Brands observed in many batches have
a small steady-state P_b and therefore a small gain: their state changes slowly
and the smoothing is strong.  A brand seen for the first time has P_b = P_0 and
K_b close to one, so its state adopts the observation immediately and the filter
does not distort a brand for which there is no history yet.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class KalmanBrandSmoother(nn.Module):
    def __init__(self, n_brands: int, dim: int, process_noise: float = 0.01,
                 observation_noise: float = 0.1, init_cov: float = 1.0,
                 beta_init: float = 0.0, freeze_beta: bool = False):
        super().__init__()
        self.n_brands = int(n_brands)
        self.dim = int(dim)
        self.register_buffer("q", torch.full((dim,), float(process_noise)))
        self.register_buffer("r", torch.full((dim,), float(observation_noise)))
        self.register_buffer("x", torch.zeros(self.n_brands, dim))
        self.register_buffer("P", torch.full((self.n_brands, dim), float(init_cov)))
        self.beta = nn.Parameter(torch.tensor(float(beta_init)), requires_grad=not freeze_beta)
        self._last_bid = None

    @torch.no_grad()
    def observe(self, bid: torch.Tensor, emb: torch.Tensor) -> None:
        """Update the filtered state of the brands that occur in this batch."""
        uniq, inverse = torch.unique(bid, return_inverse=True)
        if uniq.numel() == 0:
            return
        z = torch.zeros(uniq.numel(), self.dim, dtype=emb.dtype, device=emb.device)
        counts = torch.zeros(uniq.numel(), dtype=emb.dtype, device=emb.device)
        z.index_add_(0, inverse, emb.detach())
        counts.index_add_(0, inverse, torch.ones_like(inverse, dtype=emb.dtype))
        z = z / counts.clamp_min(1.0).unsqueeze(-1)

        P = self.P.index_select(0, uniq) + self.q
        K = P / (P + self.r)
        x = self.x.index_select(0, uniq)
        x = x + K * (z - x)
        P = (1.0 - K) * P
        self.x.index_copy_(0, uniq, x)
        self.P.index_copy_(0, uniq, P)

    def forward(self, emb: torch.Tensor, bid: torch.Tensor) -> torch.Tensor:
        if self._last_bid is None or self._last_bid.shape != bid.shape:
            self._last_bid = bid.detach().clone()
        else:
            self._last_bid = bid.detach().clone()
        if not self.training:
            return emb
        return emb + self.beta * (self.x.index_select(0, bid) - emb)

    def post_step(self, emb_table: torch.Tensor) -> None:
        """emb_table is the brand embedding matrix (n_brands x dim)."""
        if self._last_bid is None:
            return
        self.observe(self._last_bid, emb_table.index_select(0, self._last_bid))

    def extra_repr(self) -> str:
        return (f"n_brands={self.n_brands}, dim={self.dim}, "
                f"Q={float(self.q.mean()):.3g}, R={float(self.r.mean()):.3g}, "
                f"P0={float(self.P.max()):.3g}, beta={float(self.beta):.4f}")