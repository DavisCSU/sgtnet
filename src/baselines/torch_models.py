"""PyTorch rating-prediction baselines with one unified interface.

Every model in this module implements::

    forward(uid: torch.LongTensor[B], bid: torch.LongTensor[B]) -> torch.Tensor[B]

so train.py can drive the proposed SGTNet and every neural baseline through
exactly the same optimisation loop (same split, same MSE objective, same early
stopping protocol on the validation split).

Rating heads
------------
DNNRegressor, DeepFM and xDeepFM emit a real-valued logit z and map it with the
bounded squash 1 + 4 * sigmoid(z); the prediction is then guaranteed to lie in
[1, 5] and gradients stay finite (torch.sigmoid is log-space stable, nothing is
hand-written).  BiasedMF is a pure bias/dot-product model and clamps its output
to [1, 5] instead, as required by the baseline protocol.

Index conventions
-----------------
uid / bid follow src.dataio.SplitData: index 0 is the shared out-of-vocabulary
bucket and real ids start at 1.  The embeddings are plain nn.Embedding tables
(no padding_idx) so that the OOV bucket keeps a learned vector instead of being
frozen at zero.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..dataio import SplitData

__all__ = [
    "DNNRegressor",
    "DeepFM",
    "xDeepFM",
    "BiasedMF",
    "squash_rating",
    "predict",
    "predict_split",
]

RATING_MIN = 1.0
RATING_MAX = 5.0
RATING_SPAN = RATING_MAX - RATING_MIN          # 4.0 star span
EMB_INIT_STD = 0.05                            # keeps FM / dot-product terms O(1)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def squash_rating(logit: torch.Tensor) -> torch.Tensor:
    """Map an unbounded logit to the [1, 5] star scale.

    y = 1 + 4 * sigmoid(z) is monotone, saturating and numerically stable, and
    it needs no post-hoc clipping: the head can never leave the rating range,
    which keeps the MSE objective bounded for every baseline.
    """
    return RATING_MIN + RATING_SPAN * torch.sigmoid(logit)


def _hidden_dims(hidden: Sequence[int] | int) -> tuple[int, ...]:
    """Normalise hidden (int or sequence) to a non-empty tuple of widths."""
    if isinstance(hidden, int):
        return (int(hidden),)
    dims = tuple(int(h) for h in hidden)
    if not dims:
        raise ValueError("hidden must contain at least one layer width")
    return dims


def _build_mlp(
    in_dim: int,
    hidden: Sequence[int] | int,
    dropout: float,
    out_dim: int | None = 1,
) -> nn.Sequential:
    """Stack Linear -> ReLU -> Dropout blocks, optionally followed by a head.

    out_dim=None stops after the last hidden block, which is what the xDeepFM
    tower needs before it is concatenated with the CIN output.
    """
    layers: list[nn.Module] = []
    prev = int(in_dim)
    for width in _hidden_dims(hidden):
        layers += [nn.Linear(prev, width), nn.ReLU(inplace=True), nn.Dropout(float(dropout))]
        prev = width
    if out_dim is not None:
        layers.append(nn.Linear(prev, int(out_dim)))
    return nn.Sequential(*layers)


def _init_embedding(emb: nn.Embedding, std: float = EMB_INIT_STD) -> nn.Embedding:
    """Small normal initialisation; the default N(0, 1) is far too wide for FM."""
    nn.init.normal_(emb.weight, mean=0.0, std=float(std))
    return emb


# --------------------------------------------------------------------------- #
# DNN
# --------------------------------------------------------------------------- #
class DNNRegressor(nn.Module):
    """Embedding + MLP: the deep tower of NeuMF without the factorisation part.

    [e_u ; e_i] -> hidden[0] -> ... -> 1.  Serves as the "deep but no
    interaction term" control that isolates the value of the FM/CIN blocks.
    """

    name = "DNN"

    def __init__(
        self,
        n_users: int,
        n_brands: int,
        dim: int = 16,
        hidden: Sequence[int] | int = (64, 32),
        dropout: float = 0.3,
        n_cov: int = 0,
    ) -> None:
        super().__init__()
        self.n_users = int(n_users)
        self.n_brands = int(n_brands)
        self.dim = int(dim)
        self.n_cov = int(n_cov)
        self.dropout = float(dropout)
        self.user_emb = _init_embedding(nn.Embedding(self.n_users, self.dim))
        self.brand_emb = _init_embedding(nn.Embedding(self.n_brands, self.dim))
        self.mlp = _build_mlp(2 * self.dim + self.n_cov, hidden, self.dropout, out_dim=1)

    def forward(self, uid: torch.LongTensor, bid: torch.LongTensor,
                cov: torch.Tensor | None = None) -> torch.Tensor:
        """Return (B,) ratings in [1, 5]."""
        x = torch.cat([self.user_emb(uid), self.brand_emb(bid)], dim=-1)
        if self.n_cov > 0 and cov is not None:
            x = torch.cat([x, cov], dim=-1)
        return squash_rating(self.mlp(x).squeeze(-1))


# --------------------------------------------------------------------------- #
# DeepFM
# --------------------------------------------------------------------------- #
class DeepFM(nn.Module):
    """DeepFM (Guo et al., IJCAI 2017) adapted to explicit rating prediction.

    logit = bias + w_u + w_i + FM_2([e_u, e_i]) + MLP([e_u, e_i])

    with the second-order FM term written in its O(dim) form
    0.5 * ((sum_j e_j)^2 - sum_j e_j^2).  The FM and the deep tower share the
    same embedding tables, as in the original model.
    """

    name = "DeepFM"

    def __init__(
        self,
        n_users: int,
        n_brands: int,
        dim: int = 16,
        hidden: Sequence[int] | int = (64, 32),
        dropout: float = 0.3,
        n_cov: int = 0,
    ) -> None:
        super().__init__()
        self.n_users = int(n_users)
        self.n_brands = int(n_brands)
        self.dim = int(dim)
        self.n_cov = int(n_cov)
        self.dropout = float(dropout)
        self.user_emb = _init_embedding(nn.Embedding(self.n_users, self.dim))
        self.brand_emb = _init_embedding(nn.Embedding(self.n_brands, self.dim))
        # first-order (linear) part: one scalar per id
        self.user_linear = nn.Embedding(self.n_users, 1)
        self.brand_linear = nn.Embedding(self.n_brands, 1)
        nn.init.zeros_(self.user_linear.weight)
        nn.init.zeros_(self.brand_linear.weight)
        self.bias = nn.Parameter(torch.zeros(1))
        self.mlp = _build_mlp(2 * self.dim + self.n_cov, hidden, self.dropout, out_dim=1)

    @staticmethod
    def _fm_second_order(emb: torch.Tensor) -> torch.Tensor:
        """emb is [B, n_fields, dim] -> [B] second-order interaction."""
        summed = emb.sum(dim=1)
        return 0.5 * (summed.pow(2) - emb.pow(2).sum(dim=1)).sum(dim=-1)

    def forward(self, uid: torch.LongTensor, bid: torch.LongTensor,
                cov: torch.Tensor | None = None) -> torch.Tensor:
        """Return (B,) ratings in [1, 5]."""
        e_u, e_i = self.user_emb(uid), self.brand_emb(bid)
        emb = torch.stack([e_u, e_i], dim=1)                       # [B, 2, dim]
        linear = (self.user_linear(uid) + self.brand_linear(bid)).squeeze(-1)
        deep_in = torch.cat([e_u, e_i], dim=-1)
        if self.n_cov > 0 and cov is not None:
            deep_in = torch.cat([deep_in, cov], dim=-1)
        logit = (
            self.bias
            + linear
            + self._fm_second_order(emb)
            + self.mlp(deep_in).squeeze(-1)
        )
        return squash_rating(logit)


# --------------------------------------------------------------------------- #
# xDeepFM (compact CIN)
# --------------------------------------------------------------------------- #
class _CIN(nn.Module):
    """Compact Compressed Interaction Network (Lian et al., KDD 2018).

    X^0 in R^(m x dim) holds the m field embeddings.  Layer k maps
    X^(k-1) in R^(m x H_(k-1)) to X^k in R^(m x H_k) through

        Z^k[i] = sum_j W_(i,j) @ vec( X^(k-1)[i] (outer) X^0[j] )

    i.e. a field-wise outer product between the layer input and the raw
    embedding table, compressed to H_k channels by a per-(i, j) linear map,
    followed by ReLU and dropout.  Each layer is sum-pooled over the field axis
    and the per-layer pools are concatenated into the CIN representation.

    Memory note
    -----------
    The outer product is contracted one (i, j) pair at a time, so the peak
    activation is O(B * H * dim) per pair (for m=2, H=32, dim=16 that is 512
    floats per row) instead of the naive O(B * m^2 * H * H) tensor.  This is what
    keeps the block affordable on the long CPU comparison.
    """

    def __init__(
        self,
        n_fields: int = 2,
        field_dim: int = 16,
        n_layers: int = 2,
        hidden: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_fields < 1 or n_layers < 1 or hidden < 1:
            raise ValueError("n_fields, n_layers and hidden must all be >= 1")
        self.n_fields = int(n_fields)
        self.field_dim = int(field_dim)
        self.n_layers = int(n_layers)
        self.hidden = int(hidden)
        self.dropout = float(dropout)
        self.proj = nn.ModuleList()
        prev = self.field_dim
        for _ in range(self.n_layers):
            layer = nn.ModuleList(
                nn.Linear(prev * self.field_dim, self.hidden, bias=False)
                for _ in range(self.n_fields * self.n_fields)
            )
            self.proj.append(layer)
            prev = self.hidden
        self.output_dim = self.n_layers * self.hidden

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        """x0: [B, m, dim] -> [B, n_layers * hidden]."""
        pooled: list[torch.Tensor] = []
        x = x0
        for layer in self.proj:
            fields: list[torch.Tensor] = []
            for i in range(self.n_fields):
                # j = 0 is unconditional, so acc is always defined below
                prod = x[:, i].unsqueeze(-1) * x0[:, 0].unsqueeze(1)        # [B, H_prev, dim]
                acc = layer[i * self.n_fields](prod.flatten(1))             # [B, H]
                for j in range(1, self.n_fields):
                    prod = x[:, i].unsqueeze(-1) * x0[:, j].unsqueeze(1)
                    acc = acc + layer[i * self.n_fields + j](prod.flatten(1))
                fields.append(acc)
            x = F.dropout(F.relu(torch.stack(fields, dim=1)), p=self.dropout, training=self.training)
            pooled.append(x.sum(dim=1))                                    # [B, H]
        return torch.cat(pooled, dim=-1)                                   # [B, L * H]


class xDeepFM(nn.Module):
    """xDeepFM (Lian et al., KDD 2018) with a compact 2-layer CIN.

    logit = bias + linear + FM_2 + head([tower([e_u, e_i]) ; CIN([e_u, e_i])])

    The CIN has cin_layers layers of cin_hidden channels each, which is the
    explicit high-order interaction block the paper credits for its gain over
    DeepFM.
    """

    name = "xDeepFM"

    def __init__(
        self,
        n_users: int,
        n_brands: int,
        dim: int = 16,
        hidden: Sequence[int] | int = (64, 32),
        dropout: float = 0.3,
        cin_layers: int = 2,
        cin_hidden: int = 32,
        n_cov: int = 0,
    ) -> None:
        super().__init__()
        self.n_users = int(n_users)
        self.n_brands = int(n_brands)
        self.dim = int(dim)
        self.n_cov = int(n_cov)
        self.dropout = float(dropout)
        self.user_emb = _init_embedding(nn.Embedding(self.n_users, self.dim))
        self.brand_emb = _init_embedding(nn.Embedding(self.n_brands, self.dim))
        self.user_linear = nn.Embedding(self.n_users, 1)
        self.brand_linear = nn.Embedding(self.n_brands, 1)
        nn.init.zeros_(self.user_linear.weight)
        nn.init.zeros_(self.brand_linear.weight)
        self.bias = nn.Parameter(torch.zeros(1))
        self.cin = _CIN(
            n_fields=2,
            field_dim=self.dim,
            n_layers=cin_layers,
            hidden=cin_hidden,
            dropout=self.dropout,
        )
        hidden_dims = _hidden_dims(hidden)
        self.tower = _build_mlp(2 * self.dim + self.n_cov, hidden_dims, self.dropout, out_dim=None)
        self.head = nn.Linear(hidden_dims[-1] + self.cin.output_dim, 1)

    def forward(self, uid: torch.LongTensor, bid: torch.LongTensor,
                cov: torch.Tensor | None = None) -> torch.Tensor:
        """Return (B,) ratings in [1, 5]."""
        e_u, e_i = self.user_emb(uid), self.brand_emb(bid)
        emb = torch.stack([e_u, e_i], dim=1)                        # [B, 2, dim]
        summed = emb.sum(dim=1)
        fm2 = 0.5 * (summed.pow(2) - emb.pow(2).sum(dim=1)).sum(dim=-1)
        linear = (self.user_linear(uid) + self.brand_linear(bid)).squeeze(-1)
        deep_in = torch.cat([e_u, e_i], dim=-1)
        if self.n_cov > 0 and cov is not None:
            deep_in = torch.cat([deep_in, cov], dim=-1)
        deep = self.tower(deep_in)                                  # [B, hidden[-1]]
        wide = self.cin(emb)                                        # [B, L * H]
        logit = self.bias + linear + fm2 + self.head(torch.cat([deep, wide], dim=-1)).squeeze(-1)
        return squash_rating(logit)


# --------------------------------------------------------------------------- #
# BiasedMF
# --------------------------------------------------------------------------- #
class BiasedMF(nn.Module):
    """Biased matrix factorisation: mu + b_u + b_i + <e_u, e_i>.

    This is the classic explicit-feedback MF baseline (Koren et al., 2009).  Its
    output is clamped to [1, 5] instead of being squashed, so the unbounded dot
    product keeps its linear gradient inside the rating range.

    hidden is accepted for interface uniformity but is unused: the model has no
    MLP.  dropout is applied to the two embedding lookups, which is the standard
    regulariser for this baseline.  global_bias is initialised to the middle of
    the rating scale; train.py may overwrite it with the training-split mean via
    model.global_bias.data.fill_(split.rating_mean).
    """

    name = "MF"

    def __init__(
        self,
        n_users: int,
        n_brands: int,
        dim: int = 16,
        hidden: Sequence[int] | int = (64, 32),
        dropout: float = 0.3,
        n_cov: int = 0,
    ) -> None:
        super().__init__()
        self.n_users = int(n_users)
        self.n_brands = int(n_brands)
        self.dim = int(dim)
        self.n_cov = int(n_cov)
        self.dropout = float(dropout)
        self.user_emb = _init_embedding(nn.Embedding(self.n_users, self.dim))
        self.brand_emb = _init_embedding(nn.Embedding(self.n_brands, self.dim))
        self.user_bias = nn.Embedding(self.n_users, 1)
        self.brand_bias = nn.Embedding(self.n_brands, 1)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.brand_bias.weight)
        self.global_bias = nn.Parameter(torch.full((1,), 0.5 * (RATING_MIN + RATING_MAX)))

    def forward(self, uid: torch.LongTensor, bid: torch.LongTensor) -> torch.Tensor:
        """Return (B,) ratings clamped to [1, 5]."""
        e_u = F.dropout(self.user_emb(uid), p=self.dropout, training=self.training)
        e_i = F.dropout(self.brand_emb(bid), p=self.dropout, training=self.training)
        pred = (
            self.global_bias
            + self.user_bias(uid).squeeze(-1)
            + self.brand_bias(bid).squeeze(-1)
            + (e_u * e_i).sum(dim=-1)
        )
        return torch.clamp(pred, RATING_MIN, RATING_MAX)


# --------------------------------------------------------------------------- #
# shared batched inference (used for every torch baseline)
# --------------------------------------------------------------------------- #
def _as_long(x) -> torch.Tensor:
    """Convert array-like / tensor ids to a flat torch.long CPU tensor."""
    if isinstance(x, torch.Tensor):
        return x.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    return torch.as_tensor(np.asarray(x), dtype=torch.long).reshape(-1)


@torch.no_grad()
def predict(
    model: nn.Module,
    uid,
    bid,
    batch_size: int = 8192,
    device=None,
    clip: bool = True,
) -> np.ndarray:
    """Batched, side-effect-free inference for any model of this package.

    The model is temporarily switched to eval() (dropout off) and restored to
    its previous mode afterwards, so predict can be called between training
    epochs without disturbing the loop.  Predictions are returned as float64
    numpy arrays of shape (N,); clip only guards against numerical overshoot
    since every head is already bounded.
    """
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    uid_t, bid_t = _as_long(uid), _as_long(bid)
    if uid_t.numel() != bid_t.numel():
        raise ValueError(f"uid and bid must have the same length ({uid_t.numel()} != {bid_t.numel()})")

    try:
        model_device = next(model.parameters()).device
    except StopIteration:  # parameter-free module
        model_device = torch.device("cpu")
    target_device = torch.device(device) if device is not None else model_device

    was_training = model.training
    model.eval()
    chunks: list[torch.Tensor] = []
    try:
        for start in range(0, uid_t.numel(), batch_size):
            stop = start + batch_size
            out = model(uid_t[start:stop].to(target_device), bid_t[start:stop].to(target_device))
            chunks.append(out.detach().to(device="cpu", dtype=torch.float64).reshape(-1))
    finally:
        model.train(was_training)

    if not chunks:
        return np.zeros(0, dtype=np.float64)
    preds = torch.cat(chunks).numpy()
    if clip:
        np.clip(preds, RATING_MIN, RATING_MAX, out=preds)
    return preds


def predict_split(
    model: nn.Module,
    split: "SplitData",
    which: str = "test",
    **kwargs,
) -> np.ndarray:
    """Predict the which split (train/valid/test) of a src.dataio.SplitData."""
    frame = getattr(split, which, None)
    if frame is None or not hasattr(frame, "columns"):
        raise AttributeError(f"split has no dataframe attribute {which!r}")
    return predict(model, frame["uid"].to_numpy(), frame["bid"].to_numpy(), **kwargs)